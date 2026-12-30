"""ATB Qwen3 decoder backend for MOSS-Transcribe-Diarize on Ascend 300I Pro (310P).

Hybrid route: the audio frontend (Whisper encoder + VQ adaptor) keeps running on
torch-npu eager ops; the Qwen3 text decoder runs inside the ATB graph engine via
atb_llm's FlashQwen2ForCausalLM with skip_word_embedding=True, so prefill
consumes precomputed embeddings and decode embeds token ids internally.

The KV cache is a fixed, fully preallocated block pool: memory usage is decided
once at startup and never grows with request traffic.
"""

import json
import logging
import math
import os
import sys

import torch
import torch_npu  # noqa: F401  must be imported before atb_llm

logger = logging.getLogger(__name__)

DEFAULT_BLOCK_SIZE = 128
MAX_BLOCK_SIZE = 576  # ATB operator bound (see MindIE examples/server run_pa.py)


class CapacityError(RuntimeError):
    pass


def _import_atb():
    try:
        import atb_llm  # noqa: F401
    except ImportError:
        atb_models = os.environ.get('ATB_MODELS_PATH', '/usr/local/Ascend/atb-models')
        if not os.path.isdir(atb_models):
            raise RuntimeError(
                'atb_llm is not importable; run inside the MindIE 310P image '
                'or set ATB_MODELS_PATH to the atb-models directory'
            )
        sys.path.insert(0, atb_models)
    from atb_llm.models.qwen2.flash_causal_qwen2 import FlashQwen2ForCausalLM
    from atb_llm.models.qwen3.config_qwen3 import Qwen3Config
    from atb_llm.utils.dist import FakeGroup
    from atb_llm.utils.mapping import Mapping
    from atb_llm.utils.weights import Weights
    return FlashQwen2ForCausalLM, Qwen3Config, FakeGroup, Mapping, Weights


def needed_blocks(prompt_tokens, max_new_tokens, block_size):
    return math.ceil((prompt_tokens + max_new_tokens) / block_size)


class _Session:
    __slots__ = ('blocks', 'written', 'block_size', 'prompt_embeds', 'generated',
                 'total_len', 'slots_tensor')

    def __init__(self, blocks, block_size, total_len=None):
        self.blocks = blocks
        self.block_size = block_size
        self.written = 0
        self.prompt_embeds = None
        self.generated = []
        self.total_len = total_len
        self.slots_tensor = None

    def slot_of(self, token_index):
        block = self.blocks[token_index // self.block_size]
        return block * self.block_size + token_index % self.block_size


class AtbQwen3Decoder:
    """Batch-1 prefill/decode driver over a fixed paged-KV pool."""

    def __init__(self, model_path, *, device, dtype=torch.float16, block_size=DEFAULT_BLOCK_SIZE,
                 num_blocks=None, max_sequence_tokens=16384, max_new_tokens=2048):
        FlashQwen2ForCausalLM, Qwen3Config, FakeGroup, Mapping, Weights = _import_atb()

        if not 1 <= block_size <= MAX_BLOCK_SIZE:
            raise ValueError(f'block_size must be in [1, {MAX_BLOCK_SIZE}]')
        self.block_size = block_size
        self.dtype = dtype
        self.device = torch.device(device)
        torch.npu.set_device(self.device)

        text_config = self._load_text_config(model_path)
        # ATB forward does torch.set_default_dtype(config.torch_dtype) on the raw value.
        # The stock flow converts the JSON string via PretrainedConfig; from_dict does
        # not, so force the runtime dtype here (Weights already casts to the same).
        text_config['torch_dtype'] = dtype
        self.vocab_size = int(text_config['vocab_size'])
        self.hidden_size = int(text_config['hidden_size'])
        self.num_layers = int(text_config['num_hidden_layers'])
        self.num_kv_heads = int(text_config['num_key_value_heads'])
        self.head_size = int(text_config['head_dim'])

        needed = needed_blocks(max_sequence_tokens, max_new_tokens, block_size) + 1
        if num_blocks is None:
            num_blocks = needed
        if num_blocks < needed:
            raise ValueError(
                f'KV pool of {num_blocks} blocks cannot serve the configured '
                f'{max_sequence_tokens} context + {max_new_tokens} output tokens '
                f'({needed} blocks required)'
            )
        self.num_blocks = num_blocks
        self.kv_pool_bytes = (self.num_layers * 2 * num_blocks * block_size
                              * self.num_kv_heads * self.head_size * torch.finfo(dtype).bits // 8)
        logger.info('ATB decoder: fixed KV pool blocks=%d block_size=%d bytes=%d (%.2f GiB)',
                    num_blocks, block_size, self.kv_pool_bytes, self.kv_pool_bytes / 2**30)

        config = Qwen3Config.from_dict(text_config)
        weights = Weights(
            str(model_path),
            self.device,
            dtype,
            process_group=FakeGroup(0, 1),
            mapping=Mapping(world_size=1, rank=0),
        )
        self.model = FlashQwen2ForCausalLM(
            config,
            weights,
            model_prefix='model.language_model',
            skip_word_embedding=True,
            transformer_wte_parallel=False,
            block_size=block_size,
        )
        del weights
        # The 310P ATB decode attention path builds a QKVLinearSplitPack op in
        # C++ that rejects our shapes (splitSizes mismatch). The acl_param
        # "attnBackend" knob selects the ACLNN decode path instead, whose
        # kernel family (npu_incre_flash_attention) is the one already
        # validated on this SoC by the eager backend. init_ascend_weight reads
        # this attribute lazily on first forward, so overriding pre-warmup is
        # enough. Normally ACLNN is only auto-selected for KV-quantized models.
        if os.environ.get('ATB_DECODE_ATTN_BACKEND', '').lower() == 'aclnn':
            from atb_llm.utils.op_backend import OpBackend
            self.model.attn_decode_backend = OpBackend.ACLNN
            logger.info('ATB decoder: decode attn backend forced to ACLNN')
        # Weights loads every tensor to host memory (safe_open has no device arg). The
        # ATB graph engine would copy host weights itself, but init_ascend_weight runs
        # npu_format_cast_ (NZ format) on the 310P and the eager wte op both require
        # NPU-resident module weights, so move the whole tree up front.
        self.model.to(self.device)

        # The 310P PA operator reads blockSize from cache dim 2, so the tensors must be
        # allocated directly in NZ fractal shape (num_blocks, kv*head//16, block_size, 16)
        # like MindIE's CacheManager does — an ND tensor post-cast with npu_format_cast_
        # keeps the logical descriptor shape and trips the 16-alignment check.
        if (self.num_kv_heads * self.head_size) % 16:
            raise ValueError('num_kv_heads * head_size must be 16-aligned for the NZ cache layout')
        fractal = (num_blocks, self.num_kv_heads * self.head_size // 16, block_size, 16)
        self.kv_cache = [
            (torch_npu.empty_with_format(fractal, dtype=dtype, device=self.device, acl_format=29),
             torch_npu.empty_with_format(fractal, dtype=dtype, device=self.device, acl_format=29))
            for _ in range(self.num_layers)
        ]
        self.free_blocks = list(range(num_blocks - 1, -1, -1))
        self.session = None
        self.decode_mode = {
            '1': 'chunked',
            '2': 'recompute',
        }.get(os.environ.get('ATB_DECODE_VIA_PREFILL', ''), 'graph')
        self._warmup_done = False

    @staticmethod
    def _load_text_config(model_path):
        with open(os.path.join(model_path, 'config.json'), encoding='utf-8') as handle:
            raw = json.load(handle)
        text = dict(raw.get('text_config') or {})
        if not text:
            raise ValueError(f'{model_path}/config.json has no text_config; not a MOSS checkpoint?')
        text.setdefault('model_type', 'qwen3')
        # The HF shim moves the top-level tie flag into text_config; mirror that
        # in case the checkpoint only declares it at the top level.
        text.setdefault('tie_word_embeddings', bool(raw.get('tie_word_embeddings', False)))
        # Never let a transformers-version default trip ATB's Qwen2.5-7B QScale
        # workaround: MOSS is 28 layers on a need_nz SoC, exactly its trigger.
        text.setdefault('transformers_version', '0.0.0')
        return text

    def embed(self, input_ids):
        """[T] token ids -> [T, hidden] fp16 embeddings on device."""
        if input_ids.device != self.device:
            input_ids = input_ids.to(self.device)
        return self.model.transformer.wte(input_ids).to(self.dtype)

    def _block_table(self):
        return torch.tensor([self.session.blocks], dtype=torch.int64, device=self.device)

    def _forward_chunk(self, inputs, start_index, lm_head_index=None):
        """Run one prefill-graph step: inputs [L, hidden] embeddings written at
        token index start_index. Works for both full prefill (start=0) and
        1-token chunked prefill decode steps."""
        length = inputs.shape[0]
        end = start_index + length
        if lm_head_index is None:
            lm_head_index = length - 1
        logits = self.model.forward(
            inputs,
            torch.arange(start_index, end, dtype=torch.int64, device=self.device),
            is_prefill=True,
            kv_cache=self.kv_cache,
            block_tables=self._block_table(),
            slots=torch.tensor(
                [self.session.slot_of(i) for i in range(start_index, end)],
                dtype=torch.int64, device=self.device,
            ),
            input_lengths=torch.tensor([end], dtype=torch.int64, device=self.device),
            max_seq_len=end,
            lm_head_indices=torch.tensor([lm_head_index], dtype=torch.int64, device=self.device),
        )
        self.session.written = end
        return logits

    def _forward_padded(self, inputs):
        """Fixed-shape recompute step: right-pad inputs with zeros to the
        session's block-aligned total_len so every step shares one graph
        shape — seqLen changing per step would otherwise recompile the GE
        graph each decode step (NPU idle, host-bound). Pad tokens sit after
        the real ones, so causality hides them from real queries; only the
        last real position's logit is read."""
        total = self.session.total_len
        length = inputs.shape[0]
        if length < total:
            pad = torch.zeros(total - length, inputs.shape[1],
                              dtype=inputs.dtype, device=self.device)
            inputs = torch.cat([inputs, pad], dim=0)
        if self.session.slots_tensor is None:
            self.session.slots_tensor = torch.tensor(
                [self.session.slot_of(i) for i in range(total)],
                dtype=torch.int64, device=self.device,
            )
        logits = self.model.forward(
            inputs,
            torch.arange(total, dtype=torch.int64, device=self.device),
            is_prefill=True,
            kv_cache=self.kv_cache,
            block_tables=self._block_table(),
            slots=self.session.slots_tensor,
            input_lengths=torch.tensor([total], dtype=torch.int64, device=self.device),
            max_seq_len=total,
            lm_head_indices=torch.tensor([length - 1], dtype=torch.int64, device=self.device),
        )
        self.session.written = length
        return logits

    def prefill(self, embeddings):
        """embeddings: [T, hidden] on device. Returns logits [1, vocab]."""
        if self.session is None:
            raise RuntimeError('begin() must be called before prefill()')
        if self.decode_mode == 'recompute':
            self.session.prompt_embeds = embeddings
            self.session.generated = []
            return self._forward_padded(embeddings)
        # 310P PFA tiling miscomputes (silently, no error) on unaligned
        # Qs==Kvs lengths — the same 16-alignment rule the eager backend hit.
        # Right-pad the prompt with zeros; pad keys sit after real tokens so
        # causality hides them, and the logit is read at the last real slot.
        pad = (-embeddings.shape[0]) % 16
        if pad:
            real = embeddings.shape[0]
            zeros = torch.zeros(pad, embeddings.shape[1],
                                dtype=embeddings.dtype, device=embeddings.device)
            logits = self._forward_chunk(
                torch.cat([embeddings, zeros], dim=0), 0,
                lm_head_index=real - 1,
            )
            # KV now holds zero-pad keys at slots real..padded-1. The next
            # real token goes at slot `real` and overwrites them one by one,
            # and kv length never advances past a real token, so the pads are
            # never attended by any query.
            self.session.written = real
            return logits
        return self._forward_chunk(embeddings, 0)

    def decode(self, token_id):
        """Feed one generated token id; returns logits [1, vocab] for the next."""
        if self.session is None:
            raise RuntimeError('begin() must be called before decode()')
        index = self.session.written
        if self.decode_mode == 'chunked':
            # The 310P decode graph's QKVLinearSplitPack op rejects our params
            # (splitSizes vs split dim mismatch inside the closed-source C++
            # runner); the prefill graph is the only ATB route on this SoC.
            # The PA tiling also mishandles qlen=1 prefill calls (qlen !=
            # kvLen), so pad the query to 16 rows: dummy rows write throwaway
            # KV slots past the sequence end (kv length stays index+1 via
            # input_lengths), their outputs are ignored, and only row 0's
            # logit is read. Next step overwrites those slots with real
            # tokens, so nothing leaks into the visible sequence.
            inputs = self.embed(torch.tensor([token_id], dtype=torch.int64, device=self.device))
            dummy = torch.zeros(15, inputs.shape[1],
                                dtype=inputs.dtype, device=self.device)
            inputs = torch.cat([inputs, dummy], dim=0)
            end = index + 1
            logits = self.model.forward(
                inputs,
                torch.arange(index, index + 16, dtype=torch.int64, device=self.device),
                is_prefill=True,
                kv_cache=self.kv_cache,
                block_tables=self._block_table(),
                slots=torch.tensor(
                    [self.session.slot_of(index + i) for i in range(16)],
                    dtype=torch.int64, device=self.device,
                ),
                input_lengths=torch.tensor([end], dtype=torch.int64, device=self.device),
                max_seq_len=end,
                lm_head_indices=torch.tensor([0], dtype=torch.int64, device=self.device),
            )
            self.session.written = end
            return logits
        if self.decode_mode == 'recompute':
            # Chunked prefill (qlen=1) produced garbage on the 310P; re-run the
            # whole sequence as one full prefill per step instead — the
            # semantics are exactly the validated single-shot prefill path.
            # Every step is padded to the same total_len so the graph compiles
            # once and each step is pure execution.
            self.session.generated.append(token_id)
            ids = torch.tensor(self.session.generated, dtype=torch.int64, device=self.device)
            inputs = torch.cat([self.session.prompt_embeds, self.embed(ids)], dim=0)
            return self._forward_padded(inputs)
        logits = self.model.forward(
            torch.tensor([[token_id]], dtype=torch.int64, device=self.device),
            torch.tensor([index], dtype=torch.int64, device=self.device),
            is_prefill=False,
            kv_cache=self.kv_cache,
            block_tables=self._block_table(),
            slots=torch.tensor([self.session.slot_of(index)], dtype=torch.int64, device=self.device),
            input_lengths=torch.tensor([index + 1], dtype=torch.int64, device=self.device),
            max_seq_len=index + 1,
        )
        self.session.written = index + 1
        return logits

    def begin(self, prompt_tokens, max_new_tokens):
        """Reserve blocks for one request: ceil((prompt + max_new)/block_size)."""
        if self.session is not None:
            raise CapacityError('An ATB decode session is already active')
        # +16 margin: chunked decode pads each step's query to 16 rows whose
        # dummy KV slots (index+1 .. index+15) must stay inside the reservation.
        need = needed_blocks(prompt_tokens + 16, max_new_tokens, self.block_size)
        if need > len(self.free_blocks):
            raise CapacityError(
                f'Request needs {need} KV blocks but only {len(self.free_blocks)} are free'
            )
        blocks = [self.free_blocks.pop() for _ in range(need)]
        # Recompute mode pads every step to one fixed block-aligned length so
        # the whole request runs a single compiled graph shape.
        total_len = need * self.block_size if self.decode_mode == 'recompute' else None
        self.session = _Session(blocks, self.block_size, total_len)
        return len(blocks)

    def end(self):
        if self.session is not None:
            self.free_blocks.extend(self.session.blocks)
            self.session = None

    def warmup(self, token_ids=None):
        """Compile the ATB graph(s) used at runtime once at startup."""
        if self._warmup_done:
            return
        if self.decode_mode == 'graph':
            logger.info('ATB decoder warmup: compiling prefill/decode graphs (first startup takes a while)')
        else:
            logger.info('ATB decoder warmup: compiling prefill graph only '
                        '(ATB_DECODE_VIA_PREFILL=%s, decode mode=%s)',
                        os.environ.get('ATB_DECODE_VIA_PREFILL', ''), self.decode_mode)
        token_ids = torch.arange(2, dtype=torch.int64) if token_ids is None else token_ids
        self.begin(token_ids.numel(), max_new_tokens=1)
        try:
            logits = self.prefill(self.embed(token_ids))
            next_id = int(logits[0].argmax(dim=-1).item())
            self.decode(next_id)
        finally:
            self.end()
        torch.npu.synchronize(self.device)
        self._warmup_done = True
        logger.info('ATB decoder warmup complete')

    def status(self):
        return {
            'backend': 'atb',
            'block_size': self.block_size,
            'num_blocks': self.num_blocks,
            'free_blocks': len(self.free_blocks),
            'active_session': self.session is not None,
            'kv_pool_bytes': self.kv_pool_bytes,
            'num_layers': self.num_layers,
            'dtype': str(self.dtype).replace('torch.', ''),
            'decode_mode': self.decode_mode,
        }

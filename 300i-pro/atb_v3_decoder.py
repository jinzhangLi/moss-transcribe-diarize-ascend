"""MindIE V3 (GraphType.PYTHON) ATB decoder backend for MOSS-Transcribe-Diarize
on Ascend 300I Pro (310P).

This is MindIE's own Qwen3 inference route on this SoC (atb_llm
models/base/flash_causal_lm_v3.py — what the service router picks for
engine.graph=python, model_type qwen3): a prefill and a decode graph engine
built once in Python on the first forward, then a pure engine execute per
step. Decode runs the PagedAttention op — the healthy path — and never
touches the C++ Decoder_layer builder whose QKVLinearSplitPack op rejects
our shapes on the 310P.

Deltas vs stock FlashQwen2ForCausalLMV3, all forced by the MOSS checkpoint:
- weight prefix "model.language_model" (the audio frontend owns the rest)
- prefill consumes precomputed audio embeddings: Qwen2Model.forward is
  subclassed with an inputs_embeds bypass, registered as an engine input
- tie_word_embeddings: no lm_head weight exists, the head reuses embed_tokens
- both engines are fed inputs_embeds; decode embeds the token id on the host
  from a non-NZ copy of the embedding matrix stashed before the NZ weight cast
"""

import glob
import json
import logging
import os
import sys
import tempfile

import torch
import torch_npu  # noqa: F401  must be imported before atb_llm

from atb_decoder import CapacityError, DEFAULT_BLOCK_SIZE, MAX_BLOCK_SIZE, needed_blocks

logger = logging.getLogger(__name__)

_model_classes = None


def _ensure_atb_speed():
    """The V3 nn stack imports _libatb_torch from ATB_SPEED_HOME_PATH at module
    import time; the standalone service does not run MindIE's env setup, so
    locate the library ourselves when the env is unset."""
    if os.environ.get('ATB_SPEED_HOME_PATH'):
        return
    for root in ('/usr/local/Ascend/mindie', '/usr/local/Ascend'):
        hits = glob.glob(os.path.join(root, '**', 'lib', 'libatb_speed_torch.so'),
                         recursive=True)
        if hits:
            home = os.path.dirname(os.path.dirname(hits[0]))
            os.environ['ATB_SPEED_HOME_PATH'] = home
            logger.info('ATB v3 decoder: ATB_SPEED_HOME_PATH=%s (auto-detected)', home)
            return
    raise RuntimeError(
        'ATB_SPEED_HOME_PATH is not set and libatb_speed_torch.so was not found '
        'under /usr/local/Ascend; export ATB_SPEED_HOME_PATH to the atb-speed '
        'install root (the directory containing lib/libatb_speed_torch.so)'
    )


def _import_v3():
    _ensure_atb_speed()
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
    from atb_llm.models.base.flash_causal_lm_v3 import FlashCausalLMV3, torch_to_mindie_graph
    from atb_llm.models.base.mindie_llm_config import MindIELLMConfig
    from atb_llm.models.base.config import BaseConfig  # noqa: F401
    from atb_llm.models.qwen2.modeling_qwen2_python import Qwen2Model
    from atb_llm.models.qwen3.config_qwen3 import Qwen3Config
    from atb_llm.nn.functional import gather
    from atb_llm.layers.linear.linear import ColumnParallelLinear
    from atb_llm.utils.configuration_utils import LLMConfig
    from atb_llm.utils.mapping import Mapping
    from atb_llm.utils.loader.safetensor_file_loader import SafetensorFileLoader
    return (FlashCausalLMV3, torch_to_mindie_graph, Qwen2Model, Qwen3Config,
            gather, ColumnParallelLinear, LLMConfig, Mapping, SafetensorFileLoader,
            MindIELLMConfig)


def _get_model_classes():
    """Build the V3 model classes once; imports are deferred until atb_llm and
    atb-speed are reachable (this module also imports on non-NPU hosts)."""
    global _model_classes
    if _model_classes is not None:
        return _model_classes
    (FlashCausalLMV3, torch_to_mindie_graph, Qwen2Model, Qwen3Config,
     gather, ColumnParallelLinear, LLMConfig, Mapping, SafetensorFileLoader,
     MindIELLMConfig) = _import_v3()

    class MossQwen2Model(Qwen2Model):
        """Qwen2Model with the embedding lookup replaced by an inputs_embeds
        engine input: prefill feeds audio embeddings, decode feeds the host-side
        embedding of the last generated token."""

        def __call__(self, inputs_embeds, position_ids, cosine_table, sine_table,
                     k_caches, v_caches, slots_mapping=None, attention_mask=None,
                     seq_len=None, block_table=None, token_offset=None,
                     kv_cache_idx=None, is_prefill: bool = True, **kwargs):
            return self.forward(inputs_embeds, position_ids, cosine_table, sine_table,
                                k_caches, v_caches, slots_mapping, attention_mask,
                                seq_len, block_table, token_offset, kv_cache_idx,
                                is_prefill, **kwargs)

        def forward(self, inputs_embeds, position_ids, cosine_table, sine_table,
                    k_caches, v_caches, slots_mapping=None, attention_mask=None,
                    seq_len=None, block_table=None, token_offset=None,
                    kv_cache_idx=None, is_prefill: bool = True, **kwargs):
            hidden_states = inputs_embeds
            cos_emb = gather(cosine_table, 0, position_ids)
            sin_emb = gather(sine_table, 0, position_ids)
            for i in range(self.config.num_hidden_layers):
                hidden_states = self.layers[i](
                    hidden_states, cos_emb, sin_emb, k_caches[i], v_caches[i], slots_mapping,
                    attention_mask, seq_len, block_table, token_offset, kv_cache_idx,
                    is_prefill, **kwargs
                )
            hidden_states = self.norm(hidden_states)
            return hidden_states

    @torch_to_mindie_graph()
    class MossQwen3V3(FlashCausalLMV3):

        def __init__(self, mindie_llm_config, weight_loader,
                     model_prefix='model.language_model', **kwargs):
            super().__init__(mindie_llm_config, weight_loader, **kwargs)
            hf_config = mindie_llm_config.hf_config
            self.model = MossQwen2Model(
                config=hf_config,
                file_loader=weight_loader,
                mapping=mindie_llm_config.mapping,
                prefix=model_prefix,
                config_metadata=self.model_status,
                **kwargs
            )
            # tie_word_embeddings: the checkpoint has no lm_head weight, the
            # output projection reuses the embedding matrix (same key, and the
            # engine weights dict maps both graph consumers onto one tensor).
            self.lm_head = ColumnParallelLinear(
                hf_config, weight_loader, [f"{model_prefix}.embed_tokens"],
                llm_config=mindie_llm_config.llm_config
            )

        def forward(self, **kwargs):
            is_prefill = kwargs.get("is_prefill", True)
            hidden_states = self.model(**kwargs)
            if is_prefill:
                hidden_states = gather(hidden_states, 0, kwargs.get("lm_head_indices"))
            lm_head_out = self.lm_head(hidden_states)
            return {"model_out": lm_head_out}

        def _prepare_default_inputs(self, input_ids, position_ids, is_prefill,
                                    block_tables, slots, input_lengths,
                                    max_seq_len, embeddings, lm_head_indices=None, **kwargs):
            prepared = super()._prepare_default_inputs(
                input_ids, position_ids, is_prefill, block_tables, slots,
                input_lengths, max_seq_len, lm_head_indices, **kwargs)
            # The embedding bypass means the built graphs never consume
            # input_ids; the engine rejects any input name the graph does not
            # declare, so it must not travel in engine_inputs (input_ids stays
            # in the Python kwargs only, e.g. for the decode batch size below).
            prepared[0].pop('input_ids', None)
            prepared[0]['inputs_embeds'] = embeddings
            return prepared

        def _update_model_inputs(self, input_metadata):
            # _get_input_keys probes this method with broken metadata (the
            # vendored dict.update chain yields None); only the key set
            # matters there. inputs_embeds is injected by
            # _prepare_default_inputs for both engines.
            if input_metadata is None:
                return ({'inputs_embeds': None}, {}, {})
            return ({}, {}, {})

    _model_classes = (MossQwen3V3, Qwen3Config, LLMConfig, Mapping,
                      SafetensorFileLoader, MindIELLMConfig)
    return _model_classes


class _Session:
    __slots__ = ('blocks', 'written', 'block_size', 'block_table', 'positions_buf',
                 'slots_buf', 'lengths_buf')

    def __init__(self, blocks, block_size):
        self.blocks = blocks
        self.block_size = block_size
        self.written = 0
        self.block_table = None
        self.positions_buf = None
        self.slots_buf = None
        self.lengths_buf = None

    def slot_of(self, token_index):
        block = self.blocks[token_index // self.block_size]
        return block * self.block_size + token_index % self.block_size


class AtbQwen3V3Decoder:
    """Batch-1 prefill/decode driver over a fixed paged-KV pool, using the
    MindIE V3 Python graph engines."""

    def __init__(self, model_path, *, device, dtype=torch.float16, block_size=DEFAULT_BLOCK_SIZE,
                 num_blocks=None, max_sequence_tokens=16384, max_new_tokens=2048):
        MossQwen3V3, Qwen3Config, LLMConfig, Mapping, SafetensorFileLoader, \
            MindIELLMConfig = _get_model_classes()

        if not 1 <= block_size <= MAX_BLOCK_SIZE:
            raise ValueError(f'block_size must be in [1, {MAX_BLOCK_SIZE}]')
        self.block_size = block_size
        self.dtype = dtype
        self.device = torch.device(device)
        torch.npu.set_device(self.device)
        # Same runtime knobs ModelRunner sets for the python-graph route.
        torch.npu.config.allow_internal_format = True
        torch.npu.set_compile_mode(jit_compile=False)

        text_config = self._load_text_config(model_path)
        # The V3 generators use config.torch_dtype as a real torch dtype
        # (AttentionMask.static, torch.empty); from_dict does not convert the
        # JSON string, so hand it the runtime dtype object.
        text_config['torch_dtype'] = dtype
        self.vocab_size = int(text_config['vocab_size'])
        self.hidden_size = int(text_config['hidden_size'])
        self.num_layers = int(text_config['num_hidden_layers'])
        self.num_kv_heads = int(text_config['num_key_value_heads'])
        self.head_size = int(text_config.get('head_dim') or
                             self.hidden_size // int(text_config['num_attention_heads']))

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
        logger.info('ATB v3 decoder: fixed KV pool blocks=%d block_size=%d bytes=%d (%.2f GiB)',
                    num_blocks, block_size, self.kv_pool_bytes, self.kv_pool_bytes / 2**30)

        config = Qwen3Config.from_dict(text_config)
        mapping = Mapping(world_size=1, rank=0)
        # LLMConfig only parses a JSON file; the engine.graph value is unused
        # here because the V3 class is constructed directly.
        fd, cfg_path = tempfile.mkstemp(suffix='.json')
        try:
            with os.fdopen(fd, 'w', encoding='utf-8') as handle:
                json.dump({'llm': {'engine': {'graph': 'python'}}}, handle)
            llm_config = LLMConfig(cfg_path)
        finally:
            os.unlink(cfg_path)
        mindie_config = MindIELLMConfig(config, llm_config, mapping)
        loader = SafetensorFileLoader(str(model_path), self.device, mapping=mapping)
        self.model = MossQwen3V3(mindie_config, loader)
        del loader
        self.model.to(self.device)
        # Keep an ND copy of the embedding matrix for host-side decode
        # embedding: the first forward NZ-casts the module weights in place
        # (weight_format_cast), and the eager gather should not touch them.
        self._embed_nd = self.model.model.embed_tokens.weight.data.clone()
        self._zero_ids = torch.zeros(1, dtype=torch.int64, device=self.device)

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
        self._warmup_done = False

    @staticmethod
    def _load_text_config(model_path):
        with open(os.path.join(model_path, 'config.json'), encoding='utf-8') as handle:
            raw = json.load(handle)
        text = dict(raw.get('text_config') or {})
        if not text:
            raise ValueError(f'{model_path}/config.json has no text_config; not a MOSS checkpoint?')
        text.setdefault('model_type', 'qwen3')
        text.setdefault('tie_word_embeddings', bool(raw.get('tie_word_embeddings', False)))
        # Never let a transformers-version default trip ATB's Qwen2.5-7B QScale
        # workaround: MOSS is 28 layers on a need_nz SoC, exactly its trigger.
        text.setdefault('transformers_version', '0.0.0')
        return text

    def _forward(self, embeddings, positions, slots, lengths, max_seq_len,
                 lm_head_indices, is_prefill):
        return self.model.forward(
            input_ids=self._zero_ids,
            embeddings=embeddings,
            position_ids=positions,
            is_prefill=is_prefill,
            kv_cache=self.kv_cache,
            block_tables=self.session.block_table,
            slots=slots,
            input_lengths=lengths,
            max_seq_len=max_seq_len,
            lm_head_indices=lm_head_indices,
        )

    def prefill(self, embeddings):
        """embeddings: [T, hidden] on device. Returns logits [1, vocab]."""
        if self.session is None:
            raise RuntimeError('begin() must be called before prefill()')
        session = self.session
        real = embeddings.shape[0]
        # 310P PFA tiling miscomputes (silently) on unaligned Qs==Kvs lengths;
        # right-pad to a multiple of 16. Pad keys sit after the real tokens so
        # causality hides them, and the logit is read at the last real slot.
        pad = (-real) % 16
        if pad:
            zeros = torch.zeros(pad, embeddings.shape[1],
                                dtype=embeddings.dtype, device=embeddings.device)
            embeddings = torch.cat([embeddings, zeros], dim=0)
        total = embeddings.shape[0]
        logits = self._forward(
            embeddings,
            session.positions_buf[:total],
            session.slots_buf[:total],
            session.lengths_buf[total - 1:total],
            total,
            lm_head_indices=torch.tensor([real - 1], dtype=torch.int64, device=self.device),
            is_prefill=True,
        )
        session.written = real
        return logits

    def decode(self, token_id):
        """Feed one generated token id; returns logits [1, vocab] for the next."""
        if self.session is None:
            raise RuntimeError('begin() must be called before decode()')
        session = self.session
        index = session.written
        emb = self._embed_nd[token_id].unsqueeze(0)
        logits = self._forward(
            emb,
            session.positions_buf[index:index + 1],
            session.slots_buf[index:index + 1],
            session.lengths_buf[index:index + 1],
            index + 1,
            lm_head_indices=None,
            is_prefill=False,
        )
        session.written = index + 1
        return logits

    def begin(self, prompt_tokens, max_new_tokens):
        """Reserve blocks for one request: ceil(max(prompt+pad16, prompt+max_new)/block_size)."""
        if self.session is not None:
            raise CapacityError('An ATB decode session is already active')
        # +16 margin: prefill right-pads the prompt to a 16 boundary and those
        # pad slots must stay inside the reservation.
        span = max(prompt_tokens + 16, prompt_tokens + max_new_tokens)
        need = needed_blocks(span, 0, self.block_size)
        if need > len(self.free_blocks):
            raise CapacityError(
                f'Request needs {need} KV blocks but only {len(self.free_blocks)} are free'
            )
        blocks = [self.free_blocks.pop() for _ in range(need)]
        session = _Session(blocks, self.block_size)
        total = need * self.block_size
        session.block_table = torch.tensor([blocks], dtype=torch.int64, device=self.device)
        session.positions_buf = torch.arange(total, dtype=torch.int64, device=self.device)
        session.slots_buf = torch.tensor(
            [session.slot_of(i) for i in range(total)],
            dtype=torch.int32, device=self.device,
        )
        session.lengths_buf = torch.arange(1, total + 1, dtype=torch.int32, device=self.device)
        self.session = session
        return len(blocks)

    def end(self):
        if self.session is not None:
            self.free_blocks.extend(self.session.blocks)
            self.session = None

    def warmup(self, token_ids=None):
        """Build the prefill and decode graph engines once at startup; every
        later request is a pure engine execute."""
        if self._warmup_done:
            return
        logger.info('ATB v3 decoder warmup: building prefill/decode graph engines '
                    '(first startup takes a while)')
        token_ids = torch.arange(2, dtype=torch.int64) if token_ids is None else token_ids
        self.begin(token_ids.numel(), max_new_tokens=1)
        try:
            embeddings = self._embed_nd[token_ids.to(self.device)].to(self.dtype)
            logits = self.prefill(embeddings)
            next_id = int(logits[0].argmax(dim=-1).item())
            self.decode(next_id)
        finally:
            self.end()
        torch.npu.synchronize(self.device)
        self._warmup_done = True
        logger.info('ATB v3 decoder warmup complete')

    def status(self):
        return {
            'backend': 'atbv3',
            'block_size': self.block_size,
            'num_blocks': self.num_blocks,
            'free_blocks': len(self.free_blocks),
            'active_session': self.session is not None,
            'kv_pool_bytes': self.kv_pool_bytes,
            'num_layers': self.num_layers,
            'dtype': str(self.dtype).replace('torch.', ''),
        }

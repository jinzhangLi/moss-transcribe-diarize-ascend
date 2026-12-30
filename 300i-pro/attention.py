import math

import torch

BACKEND_NAME = 'ascend310p'
MAX_SEQUENCE_LENGTH = 65535


class Ascend310PAttention:
    def __init__(self, query_chunk_size=512, ops=None):
        if not 1 <= query_chunk_size <= MAX_SEQUENCE_LENGTH:
            raise ValueError('query_chunk_size must be between 1 and 65535')
        if ops is None:
            import torch_npu

            ops = torch_npu
        self.ops = ops
        self.query_chunk_size = query_chunk_size

    def __call__(
        self, module, query, key, value, attention_mask,
        dropout=0.0, scaling=None, **kwargs,
    ):
        if module.training or dropout or kwargs.get('output_attentions', False):
            raise ValueError('ascend310p supports inference without attention-weight output only')
        if any(t.dtype != torch.float16 for t in (query, key, value)):
            raise ValueError('ascend310p attention requires float16 Q/K/V')
        batch, heads, q_length, head_dim = query.shape
        kv_length = key.shape[-2]
        kv_heads = key.shape[1]
        if not 1 <= kv_length <= MAX_SEQUENCE_LENGTH or not 1 <= q_length <= MAX_SEQUENCE_LENGTH:
            raise ValueError('ascend310p attention sequence length must be between 1 and 65535')
        if heads % kv_heads or head_dim % 16 or head_dim > 512:
            raise ValueError('Unsupported attention head shape for Ascend 310P')
        padding_mask = None
        additive_mask = None
        if attention_mask is not None:
            if attention_mask.ndim == 2:
                if attention_mask.shape != (batch, kv_length):
                    raise ValueError('ascend310p requires a 2D token-validity mask matching the KV length')
                padding_mask = ~attention_mask.to(device=query.device, dtype=torch.bool)[:, None, None, :]
            elif attention_mask.ndim == 4:
                # transformers 4.51 passes its framework-built additive mask (0 attend,
                # dtype-min blocked) to custom backends; it already encodes causality and
                # cache offsets, so consume it instead of rebuilding the mask locally.
                if (not attention_mask.is_floating_point() or attention_mask.shape[0] != batch
                        or attention_mask.shape[2] != q_length or attention_mask.shape[3] < kv_length):
                    raise ValueError(
                        'ascend310p requires a 4D additive float mask of shape (batch, 1, q_length, >=kv_length)'
                    )
                additive_mask = attention_mask[:, :, :, :kv_length]
            else:
                raise ValueError('ascend310p accepts only 2D or 4D attention masks')
        causal = bool(module.is_causal)
        if causal and q_length > kv_length:
            raise ValueError('Causal query length cannot exceed KV length')
        scale = float(scaling) if scaling is not None else 1.0 / math.sqrt(head_dim)
        query = query.contiguous()
        key = key.contiguous()
        value = value.contiguous()

        if causal and q_length == 1:
            padding = padding_mask
            if additive_mask is not None:
                padding = (additive_mask != 0).contiguous()
            output = self.ops.npu_incre_flash_attention(
                query, key, value,
                num_heads=heads,
                num_key_value_heads=kv_heads,
                input_layout='BNSD',
                scale_value=scale,
                atten_mask=padding.contiguous() if padding is not None else None,
                inner_precise=0,
            )
            return output.transpose(1, 2).contiguous(), None

        # The 310P PFA implementation only accepts equal Q/K/V head counts.
        groups = heads // kv_heads
        if groups != 1:
            key = key.repeat_interleave(groups, dim=1)
            value = value.repeat_interleave(groups, dim=1)
        output = torch.empty_like(query)
        # 310P PFA tiling rules (verified on device): an explicit mask requires
        # Qs == Kvs, and sparse_mode=3 requires a non-NULL mask — so a causal
        # offset call can carry neither. Any mask-carrying call therefore must
        # cover the whole query in one invocation (Qs == Kvs); only NULL-mask
        # calls may be query-chunked.
        mask = padding_mask
        if additive_mask is not None:
            mask = (additive_mask[:, :, :, :kv_length] != 0).contiguous()
        elif causal:
            query_positions = torch.arange(kv_length - q_length, kv_length, device=query.device)
            mask = (torch.arange(kv_length, device=query.device)[None, :] > query_positions[:, None])[
                None, None, :, :]
            if padding_mask is not None:
                mask = mask | padding_mask
        if mask is not None and not bool(mask.any()):
            mask = None
        if mask is not None and q_length != kv_length:
            raise ValueError('ascend310p PFA requires Qs == Kvs when carrying an explicit mask')
        if mask is not None:
            mask = mask.expand(batch, 1, q_length, kv_length).contiguous()
        step = self.query_chunk_size if mask is None else q_length
        for start in range(0, q_length, step):
            end = min(start + step, q_length)
            output[:, :, start:end, :] = self.ops.npu_prompt_flash_attention(
                query[:, :, start:end, :].contiguous(), key, value,
                num_heads=heads,
                num_key_value_heads=0,
                input_layout='BNSD',
                scale_value=scale,
                atten_mask=mask,
                pre_tokens=2147483647,
                next_tokens=0 if causal else 2147483647,
                sparse_mode=0,
            )
        return output.transpose(1, 2).contiguous(), None


def register_attention(query_chunk_size=512):
    from transformers import AttentionInterface
    from transformers.models.whisper.modeling_whisper import WHISPER_ATTENTION_CLASSES, WhisperAttention

    kernel_instance = Ascend310PAttention(query_chunk_size)

    class Ascend310PWhisperAttention(WhisperAttention):
        # transformers 4.51's WhisperEncoderLayer dispatches attention through the static
        # WHISPER_ATTENTION_CLASSES dict instead of ALL_ATTENTION_FUNCTIONS, so the shared
        # kernel is adapted to the Whisper module interface. Unlike Whisper's eager forward,
        # the query is not pre-scaled here; the kernel applies self.scaling itself.
        kernel = kernel_instance

        def forward(self, hidden_states, key_value_states=None, past_key_value=None,
                    attention_mask=None, layer_head_mask=None, output_attentions=False,
                    cache_position=None):
            if key_value_states is not None or past_key_value is not None \
                    or layer_head_mask is not None or output_attentions:
                raise ValueError('ascend310p Whisper attention supports encoder self-attention only')
            bsz, tgt_len, _ = hidden_states.size()
            query = self._shape(self.q_proj(hidden_states), tgt_len, bsz)
            key = self._shape(self.k_proj(hidden_states), -1, bsz)
            value = self._shape(self.v_proj(hidden_states), -1, bsz)
            attn_output, _ = self.kernel(
                self, query, key, value, attention_mask, scaling=self.scaling,
            )
            # The kernel already returns (batch, seq, heads, head_dim).
            attn_output = attn_output.reshape(bsz, tgt_len, self.embed_dim)
            return self.out_proj(attn_output), None, None

    AttentionInterface.register(BACKEND_NAME, kernel_instance)
    WHISPER_ATTENTION_CLASSES[BACKEND_NAME] = Ascend310PWhisperAttention

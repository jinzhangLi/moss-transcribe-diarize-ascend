"""Mask-flow integration tests against the real transformers 4.51 Qwen3 path.

Unit tests hand-build masks; these exercise what transformers 4.51 actually hands a
custom attention backend: the framework-constructed 4D additive causal mask with its
cache offsets, target-length +1 column, and the sliding-window fold. The NPU ops are
replaced by an exact reference so this runs on any machine with torch; results are
compared against sdpa on identical weights.
"""

import sys
from pathlib import Path

import pytest

torch = pytest.importorskip('torch')
transformers = pytest.importorskip('transformers')

pytestmark = pytest.mark.skipif(
    transformers.__version__.split('.')[:2] != ['4', '51'],
    reason='the 4D additive mask flow is version-specific; the runtime pins transformers 4.51',
)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from attention import BACKEND_NAME, Ascend310PAttention  # noqa: E402

from transformers import AttentionInterface  # noqa: E402
from transformers.models.qwen3 import Qwen3Config, Qwen3Model  # noqa: E402


class ReferenceOps:
    def _attend(self, q, k, v, kwargs):
        groups = q.shape[1] // k.shape[1]
        k = k.repeat_interleave(groups, dim=1)
        v = v.repeat_interleave(groups, dim=1)
        scores = q.float() @ k.float().transpose(-1, -2) * kwargs['scale_value']
        mask = kwargs.get('atten_mask')
        if mask is not None:
            scores = scores.masked_fill(mask, float('-inf'))
        return (scores.softmax(dim=-1) @ v.float()).to(q.dtype)

    def npu_prompt_flash_attention(self, q, k, v, **kwargs):
        assert kwargs['num_key_value_heads'] == 0
        return self._attend(q, k, v, kwargs)

    def npu_incre_flash_attention(self, q, k, v, **kwargs):
        assert kwargs['num_key_value_heads'] != 0
        return self._attend(q, k, v, kwargs)


def tiny_config():
    return Qwen3Config(
        hidden_size=64, intermediate_size=128, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16,
        max_position_embeddings=256, attention_dropout=0.0,
    )


@pytest.fixture(scope='module')
def models():
    AttentionInterface.register(BACKEND_NAME, Ascend310PAttention(512, ops=ReferenceOps()))
    torch.manual_seed(7)
    config = tiny_config()
    ours = Qwen3Model._from_config(config, attn_implementation=BACKEND_NAME).to(torch.float16).eval()
    ref = Qwen3Model._from_config(tiny_config(), attn_implementation='sdpa').to(torch.float16).eval()
    ref.load_state_dict(ours.state_dict())
    return ours, ref


def test_chunked_prefill_and_decode_match_single_shot(models):
    ours, _ = models
    torch.manual_seed(3)
    length, chunk, decodes = 50, 8, 5
    seen = length - decodes
    embeds = torch.randn(1, length, 64, dtype=torch.float16)

    cache, final = None, None
    for start in range(0, seen, chunk):
        end = min(start + chunk, seen)
        out = ours(inputs_embeds=embeds[:, start:end, :],
                   past_key_values=cache, use_cache=True, return_dict=True)
        cache, final = out.past_key_values, out.last_hidden_state
    for step in range(decodes):
        out = ours(inputs_embeds=embeds[:, seen + step:seen + step + 1, :],
                   past_key_values=cache, use_cache=True, return_dict=True)
        cache, final = out.past_key_values, out.last_hidden_state

    single = ours(inputs_embeds=embeds, use_cache=False, return_dict=True).last_hidden_state
    torch.testing.assert_close(final, single[:, -final.shape[1]:, :], rtol=1e-3, atol=1e-3)


def test_chunked_prefill_and_decode_match_sdpa(models):
    ours, ref = models
    torch.manual_seed(3)
    length, chunk, decodes = 50, 8, 5
    seen = length - decodes
    embeds = torch.randn(1, length, 64, dtype=torch.float16)

    cache, final = None, None
    for start in range(0, seen, chunk):
        end = min(start + chunk, seen)
        out = ours(inputs_embeds=embeds[:, start:end, :],
                   past_key_values=cache, use_cache=True, return_dict=True)
        cache, final = out.past_key_values, out.last_hidden_state
    for step in range(decodes):
        out = ours(inputs_embeds=embeds[:, seen + step:seen + step + 1, :],
                   past_key_values=cache, use_cache=True, return_dict=True)
        cache, final = out.past_key_values, out.last_hidden_state

    expected = ref(inputs_embeds=embeds, use_cache=False, return_dict=True).last_hidden_state
    torch.testing.assert_close(final, expected[:, -final.shape[1]:, :], rtol=5e-2, atol=2e-2)


def test_default_sliding_window_truncates_and_none_restores_full_attention():
    # Qwen3Config defaults sliding_window=4096 and transformers 4.51 folds it into the
    # causal mask without consulting use_sliding_window/layer_types. The MOSS checkpoint
    # does not set the key, so runtime.py must clear it; this pins the landmine.
    config = tiny_config()
    assert config.sliding_window == 4096 and config.use_sliding_window is False
    kwargs = dict(
        sequence_length=100, target_length=5100, dtype=torch.float32,
        device=torch.device('cpu'), cache_position=torch.arange(5000, 5100),
        batch_size=1, config=config, past_key_values=None,
    )
    blocked = Qwen3Model._prepare_4d_causal_attention_mask_with_cache_position(None, **kwargs) != 0
    assert int((~blocked[0, 0, 0, :5001]).sum()) == 4096

    config.sliding_window = None
    blocked = Qwen3Model._prepare_4d_causal_attention_mask_with_cache_position(None, **kwargs) != 0
    assert int((~blocked[0, 0, 0, :5001]).sum()) == 5001

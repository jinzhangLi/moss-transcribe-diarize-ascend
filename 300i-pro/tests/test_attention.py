import unittest
from types import SimpleNamespace

import torch

from attention import Ascend310PAttention

ADDITIVE_MIN = torch.finfo(torch.float16).min


def additive_causal_mask(kv_length, q_length, past_seen, batch=1):
    """transformers 4.51 additive mask: 0 attend, dtype-min blocked, causal via cache offset."""
    key_positions = torch.arange(kv_length)
    query_positions = torch.arange(q_length) + past_seen
    blocked = key_positions[None, :] > query_positions[:, None]
    mask = torch.zeros(batch, 1, q_length, kv_length, dtype=torch.float16)
    return mask.masked_fill(blocked[None, None, :, :], ADDITIVE_MIN)


class ReferenceOps:
    def __init__(self):
        self.calls = []

    def compute(self, q, k, v, kwargs):
        groups = q.shape[1] // k.shape[1]
        k = k.repeat_interleave(groups, dim=1)
        v = v.repeat_interleave(groups, dim=1)
        scores = q.float() @ k.float().transpose(-1, -2) * kwargs['scale_value']
        mask = kwargs.get('atten_mask')
        if mask is not None:
            scores = scores.masked_fill(mask, float('-inf'))
        return (scores.softmax(dim=-1) @ v.float()).to(q.dtype)

    def npu_prompt_flash_attention(self, q, k, v, **kwargs):
        self.calls.append(('prefill', q.shape, k.shape, kwargs))
        if kwargs.get('num_key_value_heads', 0) != 0:
            raise AssertionError('310P PFA cannot take nonzero num_key_value_heads')
        return self.compute(q, k, v, kwargs)

    def npu_incre_flash_attention(self, q, k, v, **kwargs):
        self.calls.append(('decode', q.shape, k.shape, kwargs))
        return self.compute(q, k, v, kwargs)


class AttentionTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.ops = ReferenceOps()
        self.adapter = Ascend310PAttention(query_chunk_size=2, ops=self.ops)
        self.causal = SimpleNamespace(is_causal=True, training=False)
        self.encoder = SimpleNamespace(is_causal=False, training=False)

    def tensors(self, q_length, kv_length, q_heads=4, kv_heads=2):
        return (
            torch.randn(1, q_heads, q_length, 16, dtype=torch.float16),
            torch.randn(1, kv_heads, kv_length, 16, dtype=torch.float16),
            torch.randn(1, kv_heads, kv_length, 16, dtype=torch.float16),
        )

    def test_gqa_prefill_uses_offset_causal_mask_and_transposed_output(self):
        q, k, v = self.tensors(4, 7)
        actual, weights = self.adapter(self.causal, q, k, v, None, scaling=0.25)
        blocked = torch.arange(7)[None, :] > (torch.arange(4)[:, None] + 3)
        expected = self.ops.compute(q, k, v, {'scale_value': 0.25, 'atten_mask': blocked})
        torch.testing.assert_close(actual, expected.transpose(1, 2), rtol=1e-3, atol=1e-3)
        self.assertIsNone(weights)
        self.assertEqual(k.shape[1], 2)
        for _, q_shape, k_shape, kwargs in self.ops.calls:
            self.assertLessEqual(q_shape[2], 2)
            self.assertEqual(k_shape[1], 4)
            self.assertEqual(kwargs['sparse_mode'], 0)

    def test_encoder_is_bidirectional_and_does_not_rescale_query(self):
        q, k, v = self.tensors(4, 4, 4, 4)
        actual, _ = self.adapter(self.encoder, q, k, v, None, scaling=1.0)
        expected = self.ops.compute(q, k, v, {'scale_value': 1.0})
        torch.testing.assert_close(actual, expected.transpose(1, 2), rtol=1e-3, atol=1e-3)
        self.assertTrue(all(call[3]['atten_mask'] is None for call in self.ops.calls))

    def test_decode_preserves_gqa_cache_heads(self):
        q, k, v = self.tensors(1, 8)
        actual, _ = self.adapter(self.causal, q, k, v, None, scaling=0.25)
        expected = self.ops.compute(q, k, v, {'scale_value': 0.25})
        torch.testing.assert_close(actual, expected.transpose(1, 2), rtol=1e-3, atol=1e-3)
        name, _, shape, kwargs = self.ops.calls[0]
        self.assertEqual(name, 'decode')
        self.assertEqual(shape[1], 2)
        self.assertEqual(kwargs['num_key_value_heads'], 2)
        self.assertEqual(kwargs['inner_precise'], 0)

    def test_padding_is_blocked_using_npu_mask_polarity(self):
        q, k, v = self.tensors(1, 4)
        valid = torch.tensor([[1, 1, 1, 0]], dtype=torch.bool)
        actual, _ = self.adapter(self.causal, q, k, v, valid, scaling=0.25)
        expected = self.ops.compute(q, k, v, {'scale_value': 0.25, 'atten_mask': ~valid})
        torch.testing.assert_close(actual, expected.transpose(1, 2), rtol=1e-3, atol=1e-3)
        self.assertTrue(self.ops.calls[0][3]['atten_mask'][0, 0, 0, -1])

    def test_additive_4d_mask_drives_prefill_chunks(self):
        q, k, v = self.tensors(4, 7)
        mask = additive_causal_mask(kv_length=7, q_length=4, past_seen=3)
        blocked = mask != 0
        actual, _ = self.adapter(self.causal, q, k, v, mask, scaling=0.25)
        expected = self.ops.compute(q, k, v, {'scale_value': 0.25, 'atten_mask': blocked[0]})
        torch.testing.assert_close(actual, expected.transpose(1, 2), rtol=1e-3, atol=1e-3)
        for index, (_, _, _, kwargs) in enumerate(self.ops.calls):
            torch.testing.assert_close(kwargs['atten_mask'], blocked[:, :, index * 2:(index + 1) * 2, :])

    def test_additive_4d_mask_decode_row_keeps_npu_polarity(self):
        q, k, v = self.tensors(1, 8)
        row = torch.zeros(1, 1, 1, 8, dtype=torch.float16)
        row[..., 3] = ADDITIVE_MIN
        actual, _ = self.adapter(self.causal, q, k, v, row, scaling=0.25)
        expected = self.ops.compute(q, k, v, {'scale_value': 0.25, 'atten_mask': row != 0})
        torch.testing.assert_close(actual, expected.transpose(1, 2), rtol=1e-3, atol=1e-3)
        self.assertTrue(self.ops.calls[0][3]['atten_mask'][0, 0, 0, 3])
        self.assertFalse(self.ops.calls[0][3]['atten_mask'][0, 0, 0, 2])

    def test_bool_4d_mask_is_rejected(self):
        q, k, v = self.tensors(2, 4)
        mask = torch.ones(1, 1, 2, 4, dtype=torch.bool)
        with self.assertRaisesRegex(ValueError, '4D additive float mask'):
            self.adapter(self.causal, q, k, v, mask)
        self.assertEqual(self.ops.calls, [])

    def test_3d_mask_is_rejected(self):
        q, k, v = self.tensors(2, 4)
        with self.assertRaisesRegex(ValueError, '2D or 4D'):
            self.adapter(self.causal, q, k, v, torch.ones(1, 2, 4))
        self.assertEqual(self.ops.calls, [])

    def test_bfloat16_is_rejected(self):
        q, k, v = self.tensors(1, 4)
        with self.assertRaisesRegex(ValueError, 'float16'):
            self.adapter(self.causal, q.bfloat16(), k.bfloat16(), v.bfloat16(), None)

    def test_context_over_limit_is_rejected_before_npu_call(self):
        q, _, _ = self.tensors(1, 1)
        k = torch.empty(1, 2, 65536, 16, dtype=torch.float16)
        with self.assertRaisesRegex(ValueError, '65535'):
            self.adapter(self.causal, q, k, k, None)
        self.assertEqual(self.ops.calls, [])


if __name__ == '__main__':
    unittest.main()

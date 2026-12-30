"""Logic tests for the ATB decoder driver.

Slot/block arithmetic and config pinning are pure logic; the heavy model path
needs an Ascend 310P device and is covered by on-device acceptance runs.
"""

import json
import sys
from pathlib import Path

import pytest

torch_npu = pytest.importorskip('torch_npu')
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from atb_decoder import _Session, needed_blocks  # noqa: E402


def test_needed_blocks_rounds_up():
    assert needed_blocks(100, 28, 128) == 1
    assert needed_blocks(128, 1, 128) == 2
    assert needed_blocks(129, 127, 128) == 3
    assert needed_blocks(16384, 2048, 128) == 145


def test_session_slot_math_crosses_block_boundaries():
    session = _Session([5, 0, 7], block_size=4)
    # token 0..3 live in block 5, 4..7 in block 0, 8..11 in block 7
    assert [session.slot_of(i) for i in range(12)] == [
        20, 21, 22, 23,
        0, 1, 2, 3,
        28, 29, 30, 31,
    ]


def test_session_slot_single_block():
    session = _Session([9], block_size=128)
    assert session.slot_of(0) == 9 * 128
    assert session.slot_of(127) == 9 * 128 + 127


def test_text_config_pins_qscale_trap(tmp_path):
    from atb_decoder import AtbQwen3Decoder

    model_dir = tmp_path / 'model'
    model_dir.mkdir()
    (model_dir / 'config.json').write_text(json.dumps({
        'model_type': 'moss_transcribe_diarize',
        'text_config': {
            'vocab_size': 151936, 'hidden_size': 1024, 'num_hidden_layers': 28,
            'num_attention_heads': 16, 'num_key_value_heads': 8, 'head_dim': 128,
        },
    }), encoding='utf-8')
    text = AtbQwen3Decoder._load_text_config(model_dir)
    # MOSS is 28 layers on a need_nz SoC: a 4.43.1/4.44.0 transformers_version
    # default would wrongly enable ATB's Qwen2.5 QScale workaround.
    assert text['transformers_version'] not in ('4.43.1', '4.44.0')
    assert text['model_type'] == 'qwen3'


def test_text_config_requires_text_config(tmp_path):
    from atb_decoder import AtbQwen3Decoder

    model_dir = tmp_path / 'model'
    model_dir.mkdir()
    (model_dir / 'config.json').write_text(json.dumps({'model_type': 'other'}),
                                           encoding='utf-8')
    with pytest.raises(ValueError):
        AtbQwen3Decoder._load_text_config(model_dir)

"""The checkpoint's tokenizer_config.json stores extra_special_tokens as a list
(transformers 5.x format); the image pins 4.51, whose tokenizer init crashes on a
list with `.keys()`. _ensure_checkpoint_compat must coerce it so the tokens still
register as special tokens.
"""

import sys
from pathlib import Path

import pytest

torch_npu = pytest.importorskip('torch_npu')
transformers = pytest.importorskip('transformers')
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import runtime  # noqa: E402


def _tiny_tokenizer(**kwargs):
    from tokenizers import models, Tokenizer
    from transformers import PreTrainedTokenizerFast

    backend = Tokenizer(models.WordLevel(vocab={'a': 0, 'b': 1}, unk_token='a'))
    return PreTrainedTokenizerFast(tokenizer_object=backend, **kwargs)


def test_extra_special_tokens_list_loads_and_registers():
    runtime._ensure_checkpoint_compat()
    tok = _tiny_tokenizer(extra_special_tokens=['<|audio_start|>', '<|audio_end|>'])
    assert '<|audio_start|>' in tok.all_special_tokens
    assert '<|audio_end|>' in tok.all_special_tokens


def test_dict_form_unchanged():
    runtime._ensure_checkpoint_compat()
    tok = _tiny_tokenizer(extra_special_tokens={'audio': '<|audio_start|>'})
    assert tok.extra_special_tokens == {'audio': '<|audio_start|>'}


def test_shim_is_idempotent():
    runtime._ensure_checkpoint_compat()
    runtime._ensure_checkpoint_compat()
    tok = _tiny_tokenizer(extra_special_tokens=['<|audio_start|>'])
    assert tok.all_special_tokens.count('<|audio_start|>') == 1

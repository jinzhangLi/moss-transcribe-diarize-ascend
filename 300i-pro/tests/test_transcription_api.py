import asyncio
import sys
import threading
from unittest.mock import Mock, patch

import pytest
from starlette.requests import ClientDisconnect

from transcript import format_result

with patch.dict(sys.modules, torch=Mock(), torch_npu=Mock(), transformers=Mock(), attention=Mock()):
    import runtime
    import app as api


@pytest.mark.parametrize('failure', ['http.response.start', 'http.response.body', None])
def test_stream_cleanup(tmp_path, monkeypatch, failure):
    lock = threading.Lock()
    monkeypatch.setattr(api.app.state, 'request_lock', lock, raising=False)
    path = tmp_path / 'audio'
    path.touch()
    lock.acquire()
    sent = []

    def transcribe(path, *, on_delta, cancel_event, **kwargs):
        on_delta('hello')
        if failure:
            cancel_event.wait(2)
        return {'text': 'hello', 'duration': 1}

    async def send(message):
        if message['type'] == failure:
            raise OSError('disconnect')
        sent.append(message.get('body', b''))

    async def receive():
        await asyncio.Event().wait()

    async def run():
        response = await api.streaming_transcription(
            Mock(transcribe=transcribe), Mock(), path, prompt='', language=None,
            max_new_tokens=None, temperature=0, repetition_penalty=None)
        scope = {'type': 'http', 'asgi': {'spec_version': '2.4'}}
        if failure:
            with pytest.raises((OSError, ExceptionGroup, ClientDisconnect)):
                await response(scope, receive, send)
        else:
            await response(scope, receive, send)
            assert b''.join(sent).endswith(b'data: [DONE]\n\n')
        assert not lock.locked()
        assert not path.exists()

    asyncio.run(run())


@pytest.mark.parametrize('fmt', ['srt', 'vtt'])
def test_subtitle_media_type(fmt):
    assert format_result({'text': '[0][S01]a[1]', 'duration': 1}, fmt)[1] == 'text/plain'


@pytest.mark.parametrize('prompt,expected', [('custom', 'custom'), ('  ', runtime.DEFAULT_PROMPT)])
def test_prompt_override(prompt, expected):
    engine = runtime.Transcriber.__new__(runtime.Transcriber)
    engine.default_new_tokens = 2048
    engine.fixed_new_tokens = None
    engine.load_audio = Mock(return_value=([], 5))
    engine.processor = Mock()
    engine.processor.apply_chat_template.side_effect = StopIteration
    with pytest.raises(StopIteration):
        engine._transcribe('audio', prompt, 'zh', None, 0, None, None, None)
    messages = engine.processor.apply_chat_template.call_args.args[0]
    assert messages[0]['content'][1]['text'] == expected


def test_token_budget():
    assert runtime.token_budget(None, 2048, 5) == 2048
    assert runtime.token_budget(None, 2048, 600) == 2048
    assert runtime.token_budget(65536, 2048, 5) == 65536
    assert runtime.token_budget(None, None, 5) == 512
    assert runtime.token_budget(None, None, 60.01) == 601


def test_sampling_filters():
    torch = pytest.importorskip('torch')
    with patch.object(runtime, 'torch', torch):
        logits = torch.zeros(1, 100)
        logits[0, 0] = 10
        assert runtime.sample_token(logits, 1.0).item() == 0
        with patch.object(torch, 'multinomial', return_value=torch.tensor([[0]])) as draw:
            runtime.sample_token(torch.zeros(1, 100), 1.0)
            weights = draw.call_args.args[0]
            assert weights.shape == (1, 50)
            assert weights.count_nonzero() == 48

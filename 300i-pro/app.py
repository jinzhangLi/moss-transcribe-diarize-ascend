import asyncio
import json
import logging
import math
import tempfile
import threading
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

import anyio
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response, StreamingResponse
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.formparsers import MultiPartException

from runtime import BusyError, InputError, Transcriber, positive_int
from transcript import RESPONSE_FORMATS, format_result, postprocess_text

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
MAX_UPLOAD_BYTES = positive_int('MAX_UPLOAD_MB', 100, 4096) * 1024 * 1024
STREAMING_RESPONSE_FORMATS = {'json', 'text'}


def error_response(status, message, error_type='invalid_request_error', param=None, code=None):
    return JSONResponse(status_code=status, content={'error': {
        'message': message, 'type': error_type, 'param': param,
        'code': status if code is None else code,
    }})


class UploadLimitMiddleware:
    def __init__(self, app):
        self.app = app
        self.active = False

    async def __call__(self, scope, receive, send):
        if scope['type'] != 'http' or scope.get('method') != 'POST':
            return await self.app(scope, receive, send)
        if self.active:
            return await error_response(429, 'Another upload or transcription is in progress')(scope, receive, send)
        self.active = True
        try:
            await self.handle_upload(scope, receive, send)
        finally:
            self.active = False

    async def handle_upload(self, scope, receive, send):
        limit = MAX_UPLOAD_BYTES + 1024 * 1024
        headers = dict(scope.get('headers', []))
        if b'content-length' in headers:
            try:
                length = int(headers[b'content-length'])
                if length < 0:
                    raise ValueError
            except ValueError:
                return await error_response(400, 'Invalid Content-Length')(scope, receive, send)
            if length > limit:
                return await error_response(413, 'Request exceeds upload size limit')(scope, receive, send)
        size = 0
        exceeded = False
        response_started = False

        async def limited_receive():
            nonlocal size, exceeded
            message = await receive()
            if message['type'] == 'http.request':
                size += len(message.get('body', b''))
                if size > limit:
                    exceeded = True
                    # Starlette closes partially spooled files on MultiPartException.
                    raise MultiPartException('Request exceeds upload size limit')
            return message

        async def limited_send(message):
            nonlocal response_started
            if message['type'] == 'http.response.start':
                response_started = True
                if exceeded:
                    message = {'type': 'http.response.start', 'status': 413,
                               'headers': [(b'content-type', b'application/json')]}
            if exceeded and message['type'] == 'http.response.body':
                message = {'type': 'http.response.body',
                           'body': b'{"error":{"message":"Request exceeds upload size limit","type":"invalid_request_error","param":null,"code":413}}',
                           'more_body': False}
            await send(message)

        try:
            await self.app(scope, limited_receive, limited_send)
        except MultiPartException:
            if not exceeded:
                raise
        if exceeded and not response_started:
            await error_response(413, 'Request exceeds upload size limit')(scope, receive, send)


@asynccontextmanager
async def lifespan(app):
    app.state.transcriber = await anyio.to_thread.run_sync(Transcriber)
    # threading.Lock (not anyio.Lock): the streaming path releases it from the
    # response body task, which anyio's task-owned lock would reject.
    app.state.request_lock = threading.Lock()
    yield


app = FastAPI(title='MOSS-Transcribe-Diarize / Ascend 300I Pro', lifespan=lifespan)
app.add_middleware(UploadLimitMiddleware)


@app.exception_handler(StarletteHTTPException)
async def http_error(request, exc):
    error_type = 'invalid_request_error' if exc.status_code < 500 else 'server_error'
    return error_response(exc.status_code, str(exc.detail), error_type)


@app.exception_handler(RequestValidationError)
async def validation_error(request, exc):
    return error_response(422, 'Invalid request fields: ' + '; '.join(
        f"{'.'.join(map(str, error['loc']))}: {error['msg']}" for error in exc.errors()
    ))


@app.get('/health')
async def health():
    state = app.state.transcriber.status()
    return {'status': 'healthy', **state}


@app.get('/v1/models')
async def models():
    model_id = app.state.transcriber.model_id
    return {'object': 'list', 'data': [{
        'id': model_id, 'object': 'model', 'created': 0, 'owned_by': 'sglang-omni',
        'permission': [{'id': 'modelperm-default', 'object': 'model_permission',
                        'allow_create_engine': False, 'allow_sampling': True,
                        'allow_logprobs': True}],
        'root': model_id,
    }]}


def sse_event(payload):
    return f"data: {json.dumps(payload, separators=(',', ':'))}\n\n"


async def streaming_transcription(transcriber, request, path, *, prompt, language,
                                  max_new_tokens, temperature, repetition_penalty):
    request_id = f'transcription-{uuid.uuid4()}'
    loop = asyncio.get_running_loop()
    queue = asyncio.Queue()
    cancel_event = threading.Event()

    def on_delta(piece):
        loop.call_soon_threadsafe(queue.put_nowait, piece)

    def run():
        try:
            return transcriber.transcribe(
                path, prompt=prompt, language=language, max_new_tokens=max_new_tokens,
                temperature=temperature, repetition_penalty=repetition_penalty,
                on_delta=on_delta, cancel_event=cancel_event,
            )
        finally:
            loop.call_soon_threadsafe(queue.put_nowait, None)

    task = asyncio.create_task(anyio.to_thread.run_sync(run, abandon_on_cancel=False))

    async def stop_worker():
        cancel_event.set()
        with anyio.CancelScope(shield=True):
            await asyncio.gather(task, return_exceptions=True)

    # Keep admission failures HTTP errors until the first delta.
    try:
        while True:
            try:
                first = await asyncio.wait_for(queue.get(), timeout=0.05)
                break
            except asyncio.TimeoutError:
                if await request.is_disconnected():
                    raise HTTPException(499, 'Client disconnected during transcription')
        if first is None:
            await asyncio.shield(task)
    except BaseException:
        await stop_worker()
        raise

    async def body():
        try:
            piece = first
            while piece is not None:
                yield sse_event({'type': 'transcript.text.delta', 'delta': piece})
                piece = await queue.get()
            result = await task
            duration = result['duration']
            usage = {'type': 'duration', 'seconds': math.ceil(duration)} if duration > 0 else None
            done = {'type': 'transcript.text.done', 'text': postprocess_text(result['text'])}
            if usage:
                done['usage'] = usage
            yield sse_event(done)
            yield 'data: [DONE]\n\n'
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.exception('Transcription failed')
            yield sse_event({'type': 'error', 'error': {'message': str(exc)}})

    # Sending headers can fail before the body generator ever starts.
    class TranscriptionResponse(StreamingResponse):
        async def __call__(self, scope, receive, send):
            try:
                await super().__call__(scope, receive, send)
            finally:
                try:
                    await stop_worker()
                    path.unlink(missing_ok=True)
                finally:
                    app.state.request_lock.release()

    return TranscriptionResponse(
        body(), media_type='text/event-stream',
        headers={'Cache-Control': 'no-cache', 'X-Request-Id': request_id},
    )


@app.post('/v1/audio/transcriptions')
async def transcriptions(
    request: Request,
    file: Annotated[UploadFile, File()],
    model: Annotated[str | None, Form()] = None,
    response_format: Annotated[str, Form()] = 'json',
    prompt: Annotated[str, Form()] = '',
    language: Annotated[str | None, Form()] = None,
    max_new_tokens: Annotated[int | None, Form(ge=1)] = None,
    temperature: Annotated[float | None, Form(allow_inf_nan=False)] = None,
    repetition_penalty: Annotated[float | None, Form(gt=0.0, le=2.0)] = None,
    stream: Annotated[bool, Form()] = False,
):
    transcriber = app.state.transcriber
    path = None
    acquired = False
    try:
        response_format = response_format.strip().lower()
        if response_format not in RESPONSE_FORMATS:
            raise HTTPException(
                400,
                f'Unsupported response_format for /v1/audio/transcriptions: {response_format!r}',
            )
        if stream and response_format not in STREAMING_RESPONSE_FORMATS:
            raise HTTPException(
                400,
                f"stream=true supports only response_format 'json' or 'text', got {response_format!r}",
            )
        if not app.state.request_lock.acquire(blocking=False):
            raise HTTPException(429, 'The NPU is busy; retry later')
        acquired = True
        with tempfile.NamedTemporaryFile(prefix='moss-audio-', suffix='.bin', delete=False) as target:
            path = Path(target.name)
            size = 0
            while chunk := await file.read(1024 * 1024):
                size += len(chunk)
                if size > MAX_UPLOAD_BYTES:
                    raise HTTPException(413, 'Audio file exceeds MAX_UPLOAD_MB')
                target.write(chunk)
        if not size:
            raise HTTPException(400, 'Uploaded audio file is empty')

        if stream:
            response = await streaming_transcription(
                transcriber, request, path, prompt=prompt, language=language,
                max_new_tokens=max_new_tokens,
                temperature=temperature if temperature is not None else 0.0,
                repetition_penalty=repetition_penalty,
            )
            # The streaming body now owns the lock and the temp file.
            acquired = False
            path = None
            return response

        def run():
            return transcriber.transcribe(
                path, prompt=prompt, language=language, max_new_tokens=max_new_tokens,
                temperature=temperature if temperature is not None else 0.0,
                repetition_penalty=repetition_penalty,
            )

        result = await anyio.to_thread.run_sync(run, abandon_on_cancel=False)
        try:
            body, media_type = format_result(result, response_format, language)
        except ValueError as exc:
            logger.warning('Invalid model transcript: %s', exc)
            raise HTTPException(400, str(exc)) from exc
        if isinstance(body, dict):
            return JSONResponse(body)
        return Response(body, media_type=media_type)
    except BusyError as exc:
        raise HTTPException(429, str(exc)) from exc
    except InputError as exc:
        raise HTTPException(400, str(exc)) from exc
    except HTTPException:
        raise
    except Exception:
        logger.exception('Transcription failed')
        return error_response(500, 'NPU inference failed; inspect container logs', 'server_error')
    finally:
        try:
            with anyio.CancelScope(shield=True):
                try:
                    await file.close()
                finally:
                    if path is not None:
                        path.unlink(missing_ok=True)
        finally:
            if acquired:
                app.state.request_lock.release()


@app.post('/v1/audio/translations')
async def translations(model: Annotated[str | None, Form()] = None):
    if model and model != app.state.transcriber.model_id:
        return error_response(404, f'The model {model!r} does not exist.',
                              code='model_not_found')
    return error_response(
        400,
        f'Model {app.state.transcriber.model_id!r} does not support /v1/audio/translations; '
        'use /v1/audio/transcriptions instead.',
    )

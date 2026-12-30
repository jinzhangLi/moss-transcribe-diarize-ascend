import logging
import math
import os
from pathlib import Path
import subprocess
import threading
import time

import numpy as np
import torch
import torch_npu
from transformers import AutoConfig, AutoModelForCausalLM, AutoProcessor

from attention import BACKEND_NAME, MAX_SEQUENCE_LENGTH, register_attention

logger = logging.getLogger(__name__)
DEFAULT_PROMPT = (
    '请将音频转写为文本，每一段需以起始时间戳和说话人编号（[S01]、[S02]、[S03]…）开头，'
    '正文为对应的语音内容，并在段末标注结束时间戳，以清晰标明该段语音范围。'
)


class BusyError(Exception):
    pass


class InputError(ValueError):
    pass


def _ensure_checkpoint_compat():
    """The MOSS checkpoint remote code targets transformers 5.x, but the MindIE image
    pins 4.51.0 for atb_llm compatibility. Shim torch_compilable_check (5.x-only,
    a TorchDynamo-safe assertion) with its eager equivalent so the remote modeling
    module imports; the runtime never compiles the graph.

    The checkpoint's tokenizer_config.json also stores extra_special_tokens as a list
    (the 5.x format). 4.51 only accepts a dict there and crashes on .keys(); coerce the
    list into the named-token dict 4.51 natively supports so the tokens still register
    as special tokens."""
    import transformers.utils
    from transformers.tokenization_utils_base import PreTrainedTokenizerBase

    if not hasattr(transformers.utils, 'torch_compilable_check'):
        def torch_compilable_check(condition, message, error_type=ValueError):
            if not condition:
                raise error_type(message)
        transformers.utils.torch_compilable_check = torch_compilable_check

    _orig_set_special = PreTrainedTokenizerBase._set_model_specific_special_tokens
    if not getattr(_orig_set_special, '_extra_special_tokens_list_compat', False):
        def _set_model_specific_special_tokens(self, special_tokens):
            if isinstance(special_tokens, (list, tuple)):
                special_tokens = {str(token): token for token in special_tokens}
            return _orig_set_special(self, special_tokens)
        _set_model_specific_special_tokens._extra_special_tokens_list_compat = True
        PreTrainedTokenizerBase._set_model_specific_special_tokens = _set_model_specific_special_tokens


def positive_int(name, default, maximum):
    value = int(os.environ.get(name, default))
    if not 1 <= value <= maximum:
        raise ValueError(f'{name} must be between 1 and {maximum}')
    return value


def _load_atb_decoder_class():
    backend = os.environ.get('DECODER_BACKEND', 'atbv3').lower()
    if backend == 'atbv3':
        try:
            from atb_v3_decoder import AtbQwen3V3Decoder
            return AtbQwen3V3Decoder
        except (ImportError, RuntimeError) as exc:
            raise RuntimeError(f'ATB v3 decoder unavailable: {exc}') from exc
    if backend != 'atb':
        return None
    try:
        from atb_decoder import AtbQwen3Decoder, _import_atb
        _import_atb()  # probe the atb_llm stack; only its absence may fall back
        return AtbQwen3Decoder
    except (ImportError, RuntimeError) as exc:
        logger.warning('Falling back to the eager decoder; ATB unavailable: %s', exc)
        return None


def token_budget(requested, fixed, duration):
    if requested is not None:
        return requested
    if fixed is not None:
        return fixed
    return max(512, math.ceil(duration * 10)) if duration > 0 else 128


def sample_token(logits, temperature):
    if temperature == 0:
        return logits.argmax(dim=-1, keepdim=True)
    values, indices = torch.topk(logits.float(), 50, dim=-1)
    weights = torch.softmax((values - values[:, :1]) / temperature, dim=-1)
    # Retain the token that crosses the nucleus threshold.
    weights = weights.masked_fill(weights.cumsum(dim=-1) - weights >= 0.95, 0)
    return indices.gather(1, torch.multinomial(weights, num_samples=1))


class Transcriber:
    def __init__(self):
        self.lock = threading.Lock()
        self.model_id = os.environ.get('MODEL_ID', 'MOSS-Transcribe-Diarize')
        self.context_limit = positive_int('MAX_CONTEXT_TOKENS', 16384, MAX_SEQUENCE_LENGTH)
        self.fixed_new_tokens = (positive_int('MAX_NEW_TOKENS', 2048, self.context_limit - 1)
                                 if os.environ.get('MAX_NEW_TOKENS') else None)
        self.encoder_batch_size = positive_int('ENCODER_BATCH_SIZE', 1, 128)
        self.prefill_chunk_size = positive_int('PREFILL_CHUNK_SIZE', 512, self.context_limit)
        self.max_audio_seconds = positive_int('MAX_AUDIO_SECONDS', 600, 5400)
        model_path = Path(os.environ.get('MODEL_PATH', '/models/MOSS-Transcribe-Diarize')).resolve()
        if not (model_path / 'config.json').is_file():
            raise ValueError(f'Local model config missing: {model_path}; download weights explicitly first')
        self.device = torch.device(os.environ.get('NPU_DEVICE', 'npu:0'))
        if self.device.type != 'npu' or not torch.npu.is_available():
            raise RuntimeError('An available Ascend NPU is required; CPU fallback is disabled')
        torch.npu.set_device(self.device)
        device_name = torch.npu.get_device_name(self.device)
        if '310P' not in device_name.upper():
            raise RuntimeError(f'This package targets Ascend 310P, detected {device_name}')
        register_attention(self.prefill_chunk_size)
        _ensure_checkpoint_compat()
        config = AutoConfig.from_pretrained(model_path, trust_remote_code=True, local_files_only=True)
        if config.model_type != 'moss_transcribe_diarize':
            raise ValueError('Expected a MOSS-Transcribe-Diarize checkpoint')
        # The checkpoint is full-attention but does not set text_config.sliding_window, so
        # it inherits Qwen3Config's default 4096. transformers 4.51 folds that window into
        # the causal mask without consulting use_sliding_window/layer_types, silently
        # truncating attention past 4096 tokens (~5 min of audio at the 12.5 tokens/s budget).
        config.text_config.sliding_window = None
        self.context_limit = min(self.context_limit, config.text_config.max_position_embeddings)
        self.processor = AutoProcessor.from_pretrained(
            model_path, trust_remote_code=True, local_files_only=True,
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path, config=config, trust_remote_code=True, local_files_only=True,
            torch_dtype=torch.float16, attn_implementation=BACKEND_NAME,
        ).to(self.device).eval()
        for child in (self.model.model.whisper_encoder, self.model.model.language_model):
            if child.config._attn_implementation != BACKEND_NAME:
                raise RuntimeError('Custom attention backend was not applied to both model components')
        eos = self.model.generation_config.eos_token_id
        if eos is None:
            raise ValueError('generation_config.json must define eos_token_id')
        self.eos_ids = set(eos if isinstance(eos, list) else [eos])
        self.sample_rate = int(self.processor.feature_extractor.sampling_rate)
        self.decoder = None
        atb_cls = _load_atb_decoder_class()
        if atb_cls is not None:
            self.decoder = atb_cls(
                model_path,
                device=self.device,
                num_blocks=int(os.environ['KV_POOL_BLOCKS']) if os.environ.get('KV_POOL_BLOCKS') else None,
                max_sequence_tokens=self.context_limit,
                max_new_tokens=self.fixed_new_tokens or 2048,
            )
            self.decoder.warmup()
        logger.info('Loaded %s on %s (%s), FP16, context=%s, encoder_batch=%s, prefill_chunk=%s, decoder=%s',
                    self.model_id, self.device, device_name, self.context_limit,
                    self.encoder_batch_size, self.prefill_chunk_size,
                    self.decoder.status()['backend'] if self.decoder else 'eager')

    def status(self):
        state = {
            'backend': self.decoder.status() if self.decoder is not None
            else {'backend': 'eager'},
            'device': str(self.device),
            'context_limit': self.context_limit,
        }
        try:
            free, total = torch.npu.mem_get_info(self.device)
            state['npu_memory'] = {'free_bytes': int(free), 'total_bytes': int(total)}
        except Exception:  # pragma: no cover - depends on driver counters
            pass
        return state

    def load_audio(self, audio_path):
        path = Path(audio_path)
        if not path.is_file():
            raise InputError('Audio file does not exist')
        try:
            with path.open('rb') as source:
                process = subprocess.run(
                    ['ffmpeg', '-nostdin', '-hide_banner', '-loglevel', 'error',
                     '-protocol_whitelist', 'pipe', '-i', 'pipe:0', '-vn',
                     '-t', str(self.max_audio_seconds + 1), '-ac', '1', '-ar', str(self.sample_rate),
                     '-f', 'f32le', 'pipe:1'],
                    stdin=source, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                    timeout=max(60, self.max_audio_seconds * 2), check=False,
                )
        except subprocess.TimeoutExpired as exc:
            raise InputError('Audio decoding timed out') from exc
        if process.returncode:
            logger.warning('ffmpeg decoding failed: %s', process.stderr.decode('utf-8', errors='replace')[-2000:])
            raise InputError('Cannot decode this audio; convert it to WAV, FLAC or MP3 and retry')
        waveform = np.frombuffer(process.stdout, dtype='<f4').copy()
        if not waveform.size or not np.isfinite(waveform).all():
            raise InputError('Audio is empty or contains non-finite samples')
        duration = waveform.size / self.sample_rate
        if duration > self.max_audio_seconds:
            raise InputError(f'Audio exceeds MAX_AUDIO_SECONDS={self.max_audio_seconds}; no automatic splitting is performed')
        return waveform, duration

    def transcribe(self, audio_path, *, prompt='', language=None, max_new_tokens=None,
                   temperature=0.0, repetition_penalty=None, on_delta=None, cancel_event=None):
        if not self.lock.acquire(blocking=False):
            raise BusyError('The NPU is processing another request; retry later')
        try:
            torch.npu.set_device(self.device)
            with torch.inference_mode():
                return self._transcribe(audio_path, prompt, language, max_new_tokens,
                                        temperature, repetition_penalty, on_delta, cancel_event)
        finally:
            self.lock.release()

    def _transcribe(self, audio_path, prompt, language, max_new_tokens, temperature,
                    repetition_penalty, on_delta, cancel_event):
        if not math.isfinite(temperature) or not 0 <= temperature <= 2:
            raise InputError('temperature must be between 0 and 2')
        if repetition_penalty is not None and not 0 < repetition_penalty <= 2:
            raise InputError('repetition_penalty must be in (0, 2]')
        if len(prompt) > 8192 or (language is not None and len(language) > 64):
            raise InputError('Prompt or language is too long')
        total_start = time.perf_counter()
        waveform, duration = self.load_audio(audio_path)
        max_new_tokens = token_budget(max_new_tokens, self.fixed_new_tokens, duration)
        if not isinstance(max_new_tokens, int) or max_new_tokens < 1:
            raise InputError('max_new_tokens must be at least 1')
        instruction = prompt if prompt.strip() else DEFAULT_PROMPT
        messages = [{'role': 'user', 'content': [
            {'type': 'audio', 'audio': 'local'}, {'type': 'text', 'text': instruction},
        ]}]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        try:
            inputs = self.processor(text=text, audio=[waveform], max_length=self.context_limit, return_tensors='pt')
        except ValueError as exc:
            raise InputError(str(exc)) from exc
        prompt_tokens = inputs['input_ids'].shape[1]
        # sglang-omni clamps max_new_tokens to the remaining context instead of
        # rejecting, so large explicit values are safe to send.
        remaining = self.context_limit - prompt_tokens - 1
        if remaining < 1:
            raise InputError(
                f'Input has {prompt_tokens} tokens; exceeds MAX_CONTEXT_TOKENS={self.context_limit}'
            )
        max_new_tokens = min(max_new_tokens, remaining)
        preprocess_seconds = time.perf_counter() - total_start
        torch.npu.reset_peak_memory_stats(self.device)
        torch.npu.synchronize(self.device)
        encoder_start = time.perf_counter()
        features = inputs['input_features']
        lengths = inputs['audio_feature_lengths']
        audio_embeddings = []
        for start in range(0, features.shape[0], self.encoder_batch_size):
            end = min(start + self.encoder_batch_size, features.shape[0])
            audio_embeddings.extend(self.model.get_audio_features(
                input_features=features[start:end],
                audio_feature_lengths=lengths[start:end],
                audio_chunk_mapping=torch.zeros(end - start, dtype=torch.long),
            ))
        audio_embeddings = torch.cat(audio_embeddings, dim=1).squeeze(0)
        input_ids = inputs['input_ids'].to(self.device)
        embeddings = self.model.get_input_embeddings()(input_ids)
        positions = torch.where(inputs['input_ids'][0] == self.model.config.audio_token_id)[0]
        if positions.numel() != audio_embeddings.shape[0]:
            raise RuntimeError('Audio embedding count does not match processor placeholders')
        embeddings[0].index_copy_(0, positions.to(self.device), audio_embeddings)
        del audio_embeddings, inputs, features
        torch.npu.synchronize(self.device)
        encoder_seconds = time.perf_counter() - encoder_start
        prefill_start = time.perf_counter()
        decoder = self.decoder
        cache = None
        if decoder is not None:
            decoder.begin(prompt_tokens, max_new_tokens)
        try:
            if decoder is not None:
                logits = decoder.prefill(embeddings[0])
                del embeddings, input_ids
            else:
                # Single-shot full prefill: the 310P PFA only accepts an
                # explicit mask when Qs == Kvs AND both lengths are multiples
                # of 16 (chunked prefill and raw unequal lengths both fail
                # tiling). Left-pad the sequence to 16 with masked-out zeros so
                # the real tokens keep rotary positions 0..T-1 and the last
                # logit stays at index -1.
                pad = (-prompt_tokens) % 16
                if pad:
                    pad_embeds = torch.zeros(1, pad, embeddings.shape[-1],
                                             dtype=embeddings.dtype, device=embeddings.device)
                    model_embeds = torch.cat([pad_embeds, embeddings], dim=1)
                    step_mask = torch.zeros(1, prompt_tokens + pad, dtype=torch.long, device=self.device)
                    step_mask[:, pad:] = 1
                    position_ids = torch.cat([
                        torch.zeros(1, pad, dtype=torch.long, device=self.device),
                        torch.arange(prompt_tokens, dtype=torch.long, device=self.device).unsqueeze(0),
                    ], dim=1)
                else:
                    model_embeds = embeddings
                    step_mask = None
                    position_ids = None
                result = self.model(
                    inputs_embeds=model_embeds,
                    attention_mask=step_mask,
                    position_ids=position_ids,
                    past_key_values=cache, use_cache=True, logits_to_keep=1, return_dict=True,
                )
                cache, logits = result.past_key_values, result.logits[:, -1, :]
                del embeddings, input_ids, model_embeds, result
            torch.npu.synchronize(self.device)
            prefill_seconds = time.perf_counter() - prefill_start
            decode_start = time.perf_counter()
            generated = []
            finish_reason = 'length'
            emitted_text = ''
            last_flush = 0.0
            # Host-side per-step overhead dominates a 0.6B decode loop on the
            # 310P: preallocate mask/position buffers once and slice views per
            # step instead of rebuilding tensors, and only pay for the
            # finite-logit sweep every 32 steps.
            decode_kwargs = {}
            if decoder is None and pad:
                decode_mask_buf = torch.ones(
                    1, prompt_tokens + pad + max_new_tokens,
                    dtype=torch.long, device=self.device,
                )
                decode_mask_buf[:, :pad] = 0
                decode_positions_buf = torch.arange(
                    prompt_tokens - pad, prompt_tokens + max_new_tokens,
                    dtype=torch.long, device=self.device,
                ).unsqueeze(0)
                decode_kwargs = {
                    'attention_mask': None,
                    'position_ids': None,
                }
            for step in range(max_new_tokens):
                if cancel_event is not None and cancel_event.is_set():
                    finish_reason = 'abort'
                    break
                if step % 32 == 0 and not torch.isfinite(logits).all().item():
                    raise RuntimeError('Non-finite FP16 logits; validate checkpoint precision and NPU operators')
                if repetition_penalty not in (None, 1.0) and generated:
                    repeated = torch.tensor(sorted(set(generated)), dtype=torch.long,
                                            device=logits.device)
                    values = logits[0, repeated]
                    logits[0, repeated] = torch.where(
                        values > 0, values / repetition_penalty, values * repetition_penalty)
                token = sample_token(logits, temperature)
                token_id = int(token.item())
                generated.append(token_id)
                if token_id in self.eos_ids:
                    finish_reason = 'stop'
                    break
                if on_delta is not None:
                    # Stream output throttled to one flush per 50 ms like
                    # sglang-omni; hold emission while the decoded text ends
                    # with an incomplete multi-byte sequence.
                    now = time.perf_counter()
                    if now - last_flush >= 0.05:
                        text = self.processor.tokenizer.decode(generated, skip_special_tokens=True)
                        if not text.endswith('\ufffd'):
                            piece = text[len(emitted_text):]
                            if piece:
                                on_delta(piece)
                            emitted_text = text
                            last_flush = now
                if step + 1 < max_new_tokens:
                    if decoder is not None:
                        logits = decoder.decode(token_id)
                    else:
                        # With left padding in the cache, decode must block the
                        # pad keys via a growing mask and pin the rotary
                        # position (the default position_ids would carry the
                        # pad offset). Both buffers are views into the
                        # preallocated buffers; with no pad the model defaults
                        # are already correct.
                        if decode_kwargs:
                            decode_kwargs['attention_mask'] = decode_mask_buf[
                                :, :prompt_tokens + pad + step + 1]
                            decode_kwargs['position_ids'] = decode_positions_buf[
                                :, pad + step:pad + step + 1]
                        result = self.model(input_ids=token, past_key_values=cache, use_cache=True,
                                            logits_to_keep=1, return_dict=True, **decode_kwargs)
                        cache, logits = result.past_key_values, result.logits[:, -1, :]
            if on_delta is not None:
                # EOS always triggers a flush regardless of throttle timing.
                text = self.processor.tokenizer.decode(generated, skip_special_tokens=True)
                piece = text[len(emitted_text):]
                if piece:
                    on_delta(piece)
        finally:
            if decoder is not None:
                decoder.end()
        torch.npu.synchronize(self.device)
        decode_seconds = time.perf_counter() - decode_start
        output_text = self.processor.tokenizer.decode(generated, skip_special_tokens=True).strip()
        elapsed = time.perf_counter() - total_start
        metrics = {
            'preprocess_seconds': round(preprocess_seconds, 4),
            'encoder_seconds': round(encoder_seconds, 4),
            'prefill_seconds': round(prefill_seconds, 4),
            'decode_seconds': round(decode_seconds, 4),
            'total_seconds': round(elapsed, 4),
            'rtf': round(elapsed / duration, 4),
            'decode_tokens_per_second': round(len(generated) / max(decode_seconds, 1e-9), 2),
            'peak_allocated_bytes': torch.npu.max_memory_allocated(self.device),
            'peak_reserved_bytes': torch.npu.max_memory_reserved(self.device),
        }
        logger.info('Transcription complete: duration=%.2f, input=%s, output=%s, finish=%s, metrics=%s',
                    duration, prompt_tokens, len(generated), finish_reason, metrics)
        return {
            'text': output_text, 'duration': duration, 'language': language,
            'finish_reason': finish_reason,
            'usage': {'prompt_tokens': prompt_tokens, 'completion_tokens': len(generated),
                      'total_tokens': prompt_tokens + len(generated)},
            'metrics': metrics,
        }

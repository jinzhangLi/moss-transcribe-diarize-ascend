import math
import re

# Ported from sglang-omni's MossTranscribeDiarizeAdapter: the model emits
# [start][S01] text [end] markup and this parses it into OpenAI-style segments.
SEGMENT_PATTERN = re.compile(
    r'\[(?P<start>\d+(?:\.\d+)?)\]\s*\[(?P<speaker>S\d{2,})\]'
    r'(?P<text>.*?)'
    r'\s*\[(?P<end>\d+(?:\.\d+)?)\]'
    r'(?=\s*(?:\[\d+(?:\.\d+)?\]\s*\[S\d{2,}\]|$))',
    re.DOTALL,
)
RESPONSE_FORMATS = {'json', 'verbose_json', 'text', 'srt', 'vtt'}
# The model emits a time marker every 5 seconds, so a valid segment end can
# overshoot the audio tail by up to one marker interval.
TIMESTAMP_TOLERANCE_S = 5.0
SPECIAL_TOKEN_PATTERN = re.compile(r'<\|(?:im_start|im_end|endoftext)\|>')


def postprocess_text(text):
    return SPECIAL_TOKEN_PATTERN.sub('', text).strip()


def parse_segments(text):
    segments = []
    for segment_id, match in enumerate(SEGMENT_PATTERN.finditer(text)):
        speaker = match.group('speaker')
        body = match.group('text').strip()
        segment_text = f'[{speaker}]{body}' if body else f'[{speaker}]'
        segments.append({
            'id': segment_id,
            'start': round(float(match.group('start')), 2),
            'end': round(float(match.group('end')), 2),
            'text': segment_text,
        })
    return segments


def sanitize_segments(segments, audio_duration):
    if audio_duration <= 0:
        return segments
    limit = round(float(audio_duration) + TIMESTAMP_TOLERANCE_S, 2)
    for segment in segments:
        segment['start'] = min(segment['start'], limit)
        segment['end'] = min(max(segment['end'], segment['start']), limit)
    return segments


def fallback_segments(text, audio_duration):
    text = text.strip()
    if not text:
        return []
    if not re.match(r'^\[S\d{2,}\]', text):
        text = f'[S01]{text}'
    return [{
        'id': 0, 'start': 0.0,
        'end': round(max(float(audio_duration), 0.0), 2), 'text': text,
    }]


def _format_timestamp(seconds, always_include_hours, decimal_marker):
    milliseconds = round(seconds * 1000.0)
    hours, milliseconds = divmod(milliseconds, 3600000)
    minutes, milliseconds = divmod(milliseconds, 60000)
    secs, milliseconds = divmod(milliseconds, 1000)
    hours_marker = f'{hours:02d}:' if always_include_hours or hours > 0 else ''
    return f'{hours_marker}{minutes:02d}:{secs:02d}{decimal_marker}{milliseconds:03d}'


def subtitles(segments, response_format):
    is_srt = response_format == 'srt'
    separator = ',' if is_srt else '.'
    blocks = []
    for index, segment in enumerate(segments, 1):
        start = _format_timestamp(segment['start'], is_srt, separator)
        end = _format_timestamp(segment['end'], is_srt, separator)
        cue = segment['text'].strip().replace('-->', '->')
        if is_srt:
            blocks.append(f'{index}\n{start} --> {end}\n{cue}\n\n')
        else:
            blocks.append(f'{start} --> {end}\n{cue}\n\n')
    if is_srt:
        return ''.join(blocks)
    return 'WEBVTT\n\n' + ''.join(blocks)


def format_result(result, response_format, language=None):
    if response_format not in RESPONSE_FORMATS:
        raise ValueError(f'Unsupported response_format: {response_format}')
    text = postprocess_text(result['text'])
    duration = result['duration']
    usage = {'type': 'duration', 'seconds': math.ceil(duration)} if duration > 0 else None
    if response_format == 'text':
        return text, 'text/plain'
    if response_format == 'json':
        body = {'text': text}
        if usage:
            body['usage'] = usage
        return body, 'application/json'
    if response_format == 'verbose_json':
        segments = parse_segments(result['text'])
        if not segments:
            segments = fallback_segments(text, duration)
        segments = sanitize_segments(segments, duration)
        resolved_duration = (
            round(float(duration), 2) if duration > 0
            else max((segment['end'] for segment in segments), default=0.0)
        )
        body = {
            'task': 'transcribe', 'duration': round(resolved_duration, 2),
            'text': text, 'segments': segments,
        }
        if language:
            body['language'] = language
        if usage:
            body['usage'] = usage
        return body, 'application/json'
    segments = parse_segments(result['text'])
    if not segments:
        raise ValueError('model did not produce segment timestamps')
    segments = sanitize_segments(segments, duration)
    return subtitles(segments, response_format), 'text/plain'

import unittest

from transcript import fallback_segments, format_result, parse_segments, sanitize_segments, subtitles


class TranscriptTests(unittest.TestCase):
    def test_adjacent_segments_and_speakers(self):
        segments = parse_segments('[0.48][S01]你好[1.66][2.0][S02]继续\n说话[3.25]')
        self.assertEqual(len(segments), 2)
        self.assertEqual(segments[0], {'id': 0, 'start': 0.48, 'end': 1.66, 'text': '[S01]你好'})
        self.assertEqual(segments[1]['text'], '[S02]继续\n说话')

    def test_unfinished_tail_keeps_complete_segments(self):
        segments = parse_segments('[0.0][S01]完整[1.0][2.0][S02]未完成')
        self.assertEqual(len(segments), 1)

    def test_timestamps_clamped_to_duration_with_tolerance(self):
        segments = [{'id': 0, 'start': 5.0, 'end': 99.0, 'text': '[S01]x'}]
        self.assertEqual(subtitles(sanitize_segments(segments, 10.0), 'srt').splitlines()[1],
                         '00:00:05,000 --> 00:00:15,000')

    def test_fallback_segment_prefixes_speaker(self):
        segments = fallback_segments('你好世界', 12.345)
        self.assertEqual(segments, [{'id': 0, 'start': 0.0, 'end': 12.35, 'text': '[S01]你好世界'}])
        self.assertEqual(fallback_segments('  ', 5), [])

    def test_subtitles_round_into_next_minute(self):
        segments = [{'start': 59.9996, 'end': 61.25, 'text': '[S01] hello'}]
        self.assertIn('00:01:00,000 --> 00:01:01,250', subtitles(segments, 'srt'))
        self.assertTrue(subtitles(segments, 'vtt').startswith('WEBVTT\n\n'))
        self.assertIn('01:00.000 --> 01:01.250', subtitles(segments, 'vtt'))
        self.assertIn('[S01] hello', subtitles(segments, 'srt'))

    def test_subtitle_cue_escapes_arrow(self):
        segments = [{'start': 0.0, 'end': 1.0, 'text': '[S01] a --> b'}]
        self.assertIn('a -> b', subtitles(segments, 'srt'))

    def test_empty_transcript(self):
        self.assertEqual(parse_segments(''), [])
        self.assertEqual(subtitles([], 'srt'), '')

    def test_json_response_matches_sglang_omni_schema(self):
        body, media = format_result({'text': '你好', 'duration': 2.4}, 'json')
        self.assertEqual(media, 'application/json')
        self.assertEqual(body, {'text': '你好', 'usage': {'type': 'duration', 'seconds': 3}})

    def test_json_omits_usage_without_duration(self):
        body, _ = format_result({'text': '你好', 'duration': 0.0}, 'json')
        self.assertEqual(body, {'text': '你好'})

    def test_verbose_json_segments(self):
        result = {'text': '[0.48][S01]你好[1.66]', 'duration': 2.0}
        body, _ = format_result(result, 'verbose_json', language='zh')
        self.assertEqual(body['task'], 'transcribe')
        self.assertEqual(body['language'], 'zh')
        self.assertEqual(body['duration'], 2.0)
        self.assertEqual(body['segments'],
                         [{'id': 0, 'start': 0.48, 'end': 1.66, 'text': '[S01]你好'}])
        self.assertEqual(body['usage'], {'type': 'duration', 'seconds': 2})

    def test_verbose_json_fallback_segment(self):
        body, _ = format_result({'text': '纯文本', 'duration': 4.0}, 'verbose_json')
        self.assertEqual(body['segments'],
                         [{'id': 0, 'start': 0.0, 'end': 4.0, 'text': '[S01]纯文本'}])

    def test_text_response(self):
        body, media = format_result({'text': '你好', 'duration': 1.0}, 'text')
        self.assertEqual((body, media), ('你好', 'text/plain'))


def sanitize(segments, duration):
    from transcript import sanitize_segments
    return sanitize_segments(segments, duration)


if __name__ == '__main__':
    unittest.main()

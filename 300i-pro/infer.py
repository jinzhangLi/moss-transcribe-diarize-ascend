import argparse
import json
import logging
import sys

from transcript import RESPONSE_FORMATS, format_result


def main():
    parser = argparse.ArgumentParser(description='Offline MOSS transcription on Ascend 300I Pro')
    parser.add_argument('--audio', required=True)
    parser.add_argument('--prompt', default='')
    parser.add_argument('--language')
    parser.add_argument('--max-new-tokens', type=int)
    parser.add_argument('--temperature', type=float, default=0.0)
    parser.add_argument('--response-format', choices=sorted(RESPONSE_FORMATS), default='verbose_json')
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, stream=sys.stderr)
    from runtime import Transcriber

    transcriber = Transcriber()
    result = transcriber.transcribe(
        args.audio, prompt=args.prompt, language=args.language,
        max_new_tokens=args.max_new_tokens, temperature=args.temperature,
    )
    body, _ = format_result(result, args.response_format)
    print(json.dumps(body, ensure_ascii=False, indent=2) if isinstance(body, dict) else body)
    if result['finish_reason'] == 'length':
        print('Output reached max_new_tokens and may be incomplete; increase it within the context budget.', file=sys.stderr)


if __name__ == '__main__':
    main()

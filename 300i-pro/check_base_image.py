"""Validate the MindIE 310P base image and freeze its versions for pip.

Writes /tmp/base-constraints.txt so the later pip install cannot pull a stack
the image's atb_llm/mindie_llm were not built against. Kept as a file rather
than a Dockerfile heredoc because the legacy (non-BuildKit) builder truncates
heredoc bodies to empty stdin.
"""

import importlib.metadata as metadata
import importlib.util
import os
import re
import sys
from pathlib import Path

CONSTRAINTS_PATH = Path('/tmp/base-constraints.txt')
TORCH_BASE_OK = (2, 9)

if not (3, 10) <= sys.version_info[:2] <= (3, 12):
    raise SystemExit('BASE_IMAGE must provide Python 3.10-3.12')

if importlib.util.find_spec('atb_llm') is None:
    # During docker build the image's set_env.sh is not sourced, so atb-models may
    # be absent from PYTHONPATH even on a correct image. The runtime path fallback
    # (ATB_MODELS_PATH) covers that, so accept the directory's presence instead.
    if not Path(os.environ.get('ATB_MODELS_PATH', '/usr/local/Ascend/atb-models')).is_dir():
        raise SystemExit(
            'BASE_IMAGE must provide the atb_llm package (MindIE 310P adaptation image)'
        )
    print('atb_llm not on PYTHONPATH; using the ATB_MODELS_PATH directory fallback')

constraints = []
for name in ('torch', 'torch-npu', 'torchaudio', 'torchvision', 'transformers'):
    try:
        version = metadata.version(name)
    except metadata.PackageNotFoundError:
        if name in ('torch', 'torch-npu'):
            raise SystemExit(f'BASE_IMAGE must already provide {name} 2.9.x')
        continue
    if name in ('torch', 'torch-npu'):
        match = re.match(r'^(\d+)\.(\d+)\.\d+(?=$|[+a-zA-Z]|\.(?:post|dev))', version)
        if match is None or tuple(map(int, match.groups())) != TORCH_BASE_OK:
            raise SystemExit(
                f'BASE_IMAGE requires {name} base version 2.9.x; got {version}'
            )
    elif name == 'transformers':
        # atb_llm/mindie_llm in the image are built against transformers 4.51 (MindIE
        # requirement), and attention.py/runtime.py target 4.51's attention and mask APIs.
        if not version.startswith('4.51.'):
            raise SystemExit(
                f'BASE_IMAGE transformers must be 4.51.x for MindIE/atb_llm compatibility; got {version}'
            )
    constraints.append(f'{name}==={version}')

# Fail dependency resolution rather than install unsupported acceleration stacks.
constraints.extend(('triton<0', 'flash-attn<0', 'sglang<0'))
CONSTRAINTS_PATH.write_text('\n'.join(constraints) + '\n', encoding='utf-8')
print('base image checks passed:', ', '.join(constraints))

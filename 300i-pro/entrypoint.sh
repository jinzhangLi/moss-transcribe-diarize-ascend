#!/usr/bin/env bash
set -e

if [[ -f /usr/local/Ascend/ascend-toolkit/set_env.sh ]]; then
    source /usr/local/Ascend/ascend-toolkit/set_env.sh
fi
# atb_llm ships outside site-packages; source its env when present so the
# ATB decoder backend imports without the sys.path fallback.
if [[ -f /usr/local/Ascend/atb-models/set_env.sh ]]; then
    source /usr/local/Ascend/atb-models/set_env.sh
fi
export LD_LIBRARY_PATH="/usr/local/Ascend/driver/lib64/common:/usr/local/Ascend/driver/lib64/driver${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
exec "$@"

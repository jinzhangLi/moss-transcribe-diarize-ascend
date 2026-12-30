#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
IMAGE="${IMAGE:-moss-td-300i-pro:latest}"
NAME="${NAME:-moss-td-300i-pro}"
PORT="${PORT:-41008}"
CARD="${CARD:-0}"
MODEL_DIR="${MODEL_DIR:-${SCRIPT_DIR}/models}"
# Relative overrides are also rooted at the script, never the caller's cwd.
if [[ "$MODEL_DIR" != /* ]]; then
    MODEL_DIR="${SCRIPT_DIR}/${MODEL_DIR}"
fi
MODEL_SCOPE_ENDPOINT="${MODELSCOPE_ENDPOINT:-}"
MODELSCOPE_MODEL_ID="${MODELSCOPE_MODEL_ID:-openmoss/MOSS-Transcribe-Diarize}"
CONTAINER_MODEL_PATH=/models/MOSS-Transcribe-Diarize

fail() {
    printf 'ERROR: %s\n' "$*" >&2
    exit 1
}

usage() {
    printf '%s\n' \
        'Usage: bash deploy.sh {build|model|serve|infer AUDIO [ARGS...]|logs|stop|help}' \
        'build: uses the Dockerfile default BASE_IMAGE (the MindIE 310P adaptation image);' \
        '       BASE_IMAGE=... overrides it, PIP_INDEX_URL overrides the PyPI index URL (default: official PyPI).' \
        'model: explicitly downloads weights using ModelScope; never overwrites an existing model.' \
        '       MODELSCOPE_ENDPOINT sets a custom endpoint (default: public ModelScope); MODELSCOPE_MODEL_ID sets the repository.' \
        'serve: starts the offline API with bridge networking and PORT:8000 (default 41008:8000).' \
        'infer: mounts AUDIO read-only and forwards remaining arguments to infer.py.' \
        '       Relative AUDIO and MODEL_DIR paths are resolved against this script directory.' \
        'logs: follows container logs. stop: stops the container without removing it.' \
        'Defaults: IMAGE=moss-td-300i-pro:latest NAME=moss-td-300i-pro CARD=0 MODEL_DIR=<script>/models.' \
        'serve/infer require local config.json and *.safetensors; neither downloads weights.' \
        'Existing named containers are never removed; choose another NAME or manage them yourself.'
}

require_docker() {
    command -v docker >/dev/null 2>&1 || fail 'docker is not installed.'
    docker info >/dev/null || fail 'Docker daemon is unavailable.'
}

has_model() {
    local weight
    [[ -f "${MODEL_DIR}/config.json" ]] || return 1
    for weight in "${MODEL_DIR}"/*.safetensors; do
        [[ ! -f "$weight" ]] || return 0
    done
    return 1
}

require_new_container() {
    if docker container inspect "$NAME" >/dev/null 2>&1; then
        fail "Container ${NAME} already exists (possibly stopped). Choose a different NAME, or inspect and remove it yourself before retrying."
    fi
}

prepare_runtime() {
    has_model || fail "Local model missing: ${MODEL_DIR} must contain config.json and *.safetensors. Run the explicit model subcommand or provision weights yourself."
    MODEL_DIR="$(cd -- "$MODEL_DIR" && pwd -P)"
    [[ "$CARD" =~ ^[0-9]+$ ]] || fail 'CARD must be a nonnegative device index.'
    require_new_container

    RUNTIME_ARGS=(
        --pull=never
        --name "$NAME"
        --network bridge
        --shm-size 2g
        --volume "${MODEL_DIR}:${CONTAINER_MODEL_PATH}:ro"
        --env "MODEL_PATH=${CONTAINER_MODEL_PATH}"
        --env "ASCEND_RT_VISIBLE_DEVICES=${CARD}"
        --env NPU_DEVICE=npu:0
        --env "MAX_CONTEXT_TOKENS=${MAX_CONTEXT_TOKENS:-16384}"
        --env "MAX_NEW_TOKENS=${MAX_NEW_TOKENS:-}"
        --env "ENCODER_BATCH_SIZE=${ENCODER_BATCH_SIZE:-1}"
        --env "PREFILL_CHUNK_SIZE=${PREFILL_CHUNK_SIZE:-512}"
        --env "MAX_AUDIO_SECONDS=${MAX_AUDIO_SECONDS:-600}"
        --env "MAX_UPLOAD_MB=${MAX_UPLOAD_MB:-100}"
        --env "DECODER_BACKEND=${DECODER_BACKEND:-atbv3}"
        --env "KV_POOL_BLOCKS=${KV_POOL_BLOCKS:-}"
        --env "OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}"
        --env HF_HUB_OFFLINE=1
        --env TRANSFORMERS_OFFLINE=1
        --env "HF_HOME=${HF_HOME:-/tmp/huggingface}"
        --env "MODEL_ID=${MODEL_ID:-MOSS-Transcribe-Diarize}"
    )
    if [[ -n "${ATB_DEBUG_LOG:-}" ]]; then
        # ATB graph errors only print the real cause with ATB logging on.
        # ATB_DEBUG_LOG=1 -> error level; ATB_DEBUG_LOG=1 ATB_LOG_LEVEL=0 -> full debug
        # (needed to dump op params like splitSizes). bash deploy.sh serve
        RUNTIME_ARGS+=(--env "ASCEND_GLOBAL_LOG_LEVEL=${ATB_LOG_LEVEL:-3}"
                       --env ASCEND_SLOG_PRINT_TO_STDOUT=1)
    fi
    local device path
    for device in "/dev/davinci${CARD}" /dev/davinci_manager /dev/hisi_hdc; do
        [[ -e "$device" ]] || fail "Required Ascend device is missing: ${device}"
        RUNTIME_ARGS+=(--device "${device}:${device}")
    done
    if [[ -e /dev/devmm_svm ]]; then
        RUNTIME_ARGS+=(--device /dev/devmm_svm:/dev/devmm_svm)
    fi
    for path in /usr/local/Ascend/driver /usr/local/dcmi /etc/ascend_install.info; do
        if [[ -e "$path" ]]; then
            RUNTIME_ARGS+=(--volume "${path}:${path}:ro")
        fi
    done
    if [[ -e /usr/local/sbin/npu-smi ]]; then
        RUNTIME_ARGS+=(--volume /usr/local/sbin/npu-smi:/usr/local/bin/npu-smi:ro)
    fi
}

command_name="${1:-help}"
if (( $# > 0 )); then
    shift
fi
if [[ "$command_name" != infer ]] && (( $# > 0 )); then
    fail "Unexpected arguments for ${command_name}; run help for usage."
fi

case "$command_name" in
    build)
        require_docker
        BUILD_ARGS=()
        if [[ -n "${BASE_IMAGE:-}" ]]; then
            BUILD_ARGS+=(--build-arg "BASE_IMAGE=${BASE_IMAGE}")
        fi
        if [[ -n "${PIP_INDEX_URL:-}" ]]; then
            BUILD_ARGS+=(--build-arg "PIP_INDEX_URL=${PIP_INDEX_URL}")
        fi
        docker build "${BUILD_ARGS[@]}" --tag "$IMAGE" --file "${SCRIPT_DIR}/Dockerfile" "$SCRIPT_DIR"
        ;;
    model)
        has_model && fail "Existing config.json and safetensors found in ${MODEL_DIR}; refusing automatic overwrite. Select another MODEL_DIR or manage the existing files yourself."
        require_docker
        mkdir -p -- "$MODEL_DIR"
        MODEL_DIR="$(cd -- "$MODEL_DIR" && pwd -P)"
        MODEL_ENV_ARGS=()
        if [[ -n "$MODEL_SCOPE_ENDPOINT" ]]; then
            printf 'Explicit ModelScope download: %s -> %s (endpoint: %s)\n' "$MODELSCOPE_MODEL_ID" "$MODEL_DIR" "$MODEL_SCOPE_ENDPOINT"
            MODEL_ENV_ARGS+=(--env "MODELSCOPE_ENDPOINT=${MODEL_SCOPE_ENDPOINT}" --env "MODEL_SCOPE_ENDPOINT=${MODEL_SCOPE_ENDPOINT}")
        else
            printf 'Explicit ModelScope download: %s -> %s (public ModelScope)\n' "$MODELSCOPE_MODEL_ID" "$MODEL_DIR"
        fi
        docker run --rm --pull=never --network bridge "${MODEL_ENV_ARGS[@]}" \
            --volume "${MODEL_DIR}:/download" \
            --env HF_HUB_OFFLINE=0 --env TRANSFORMERS_OFFLINE=0 \
            "$IMAGE" modelscope download --model "$MODELSCOPE_MODEL_ID" --local_dir /download
        has_model || fail "Download did not produce config.json and safetensors in ${MODEL_DIR}."
        ;;
    serve)
        [[ "$PORT" =~ ^[0-9]{1,5}$ ]] || fail 'PORT must be an integer from 1 to 65535.'
        (( 10#$PORT >= 1 && 10#$PORT <= 65535 )) || fail 'PORT must be an integer from 1 to 65535.'
        require_docker
        prepare_runtime
        docker run --detach "${RUNTIME_ARGS[@]}" --publish "${PORT}:8000" "$IMAGE"
        ;;
    infer)
        (( $# >= 1 )) || fail 'infer requires an audio file followed by optional infer.py arguments.'
        audio="$1"
        shift
        if [[ "$audio" != /* ]]; then
            audio="${SCRIPT_DIR}/${audio}"
        fi
        [[ -f "$audio" ]] || fail "Audio file not found: ${audio}"
        audio="$(cd -- "$(dirname -- "$audio")" && pwd -P)/$(basename -- "$audio")"
        audio_name="${audio##*/}"
        suffix="${audio_name##*.}"
        [[ "$audio_name" == *.* && "$suffix" =~ ^[[:alnum:]]+$ ]] || fail 'Audio file must have an alphanumeric extension (for example .wav).'
        container_audio="/input/audio.${suffix}"
        NAME="${INFER_NAME:-${NAME}-infer}"
        require_docker
        prepare_runtime
        docker run --rm "${RUNTIME_ARGS[@]}" \
            --volume "${audio}:${container_audio}:ro" \
            "$IMAGE" python /app/infer.py --audio "$container_audio" "$@"
        ;;
    logs)
        require_docker
        docker logs --follow "$NAME"
        ;;
    stop)
        require_docker
        docker stop "$NAME"
        ;;
    help|-h|--help)
        usage
        ;;
    *)
        usage >&2
        fail "Unknown subcommand: ${command_name}"
        ;;
esac

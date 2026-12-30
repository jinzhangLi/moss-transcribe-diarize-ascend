#!/usr/bin/env bash
# Deploy MOSS-Transcribe-Diarize on a 910B host: build image, fetch weights, serve.
set -euo pipefail

IMAGE=${IMAGE:-moss-td-910b:latest}
NAME=${NAME:-moss-td}
PORT=${PORT:-8000}
CARD=${CARD:-0}                                # davinci device id
MODEL_DIR=${MODEL_DIR:-/data/models/MOSS-Transcribe-Diarize}
MODELSCOPE_ID=${MODELSCOPE_ID:-openmoss/MOSS-Transcribe-Diarize}
CFG=${CFG:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/configs/moss_td_npu.yaml}

case "${1:-all}" in
  build)
    dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
    build_args=()
    [ -n "${BASE_IMAGE:-}" ] && build_args+=(--build-arg "BASE_IMAGE=${BASE_IMAGE}")
    [ -n "${PIP_INDEX_URL:-}" ] && build_args+=(--build-arg "PIP_INDEX_URL=${PIP_INDEX_URL}")
    [ -n "${OMNI_REF:-}" ] && build_args+=(--build-arg "OMNI_REF=${OMNI_REF}")
    if [ ! -f "${dir}/vendor/sglang-omni.tar.gz" ]; then
      echo "note: vendor/sglang-omni.tar.gz not found; Dockerfile will download the pinned OMNI_REF from GitHub" >&2
      echo "      (for offline builds, run scripts/fetch_omni_source.sh on a networked machine first)" >&2
    fi
    docker build "${build_args[@]}" -t "${IMAGE}" "${dir}"
    ;;

  model)
    [ -d "${MODEL_DIR}" ] && [ -n "$(ls -A "${MODEL_DIR}" 2>/dev/null)" ] && {
      echo "already present: ${MODEL_DIR}"; exit 0; }
    mkdir -p "${MODEL_DIR}"
    # 容器内拉取：镜像自带 modelscope，默认走公网 ModelScope（可用 MODELSCOPE_ENDPOINT 覆盖），宿主机零依赖
    endpoint_args=()
    if [ -n "${MODELSCOPE_ENDPOINT:-}" ]; then
      endpoint_args=(-e "MODELSCOPE_ENDPOINT=${MODELSCOPE_ENDPOINT}")
    fi
    docker run --rm --entrypoint python3 "${endpoint_args[@]}" \
      -v "${MODEL_DIR}:/models/MOSS-Transcribe-Diarize" \
      "${IMAGE}" \
      -m modelscope.cli.cli download --model "${MODELSCOPE_ID}" \
        --local_dir /models/MOSS-Transcribe-Diarize
    ;;

  serve)
    docker rm -f "${NAME}" 2>/dev/null || true
    # model_path in the yaml is the in-container path; host weights mount there.
    docker run -d --name "${NAME}" \
      --privileged --network=host --ipc=host --shm-size=16g \
      --device="/dev/davinci${CARD}" --device=/dev/davinci_manager --device=/dev/hisi_hdc \
      --entrypoint sgl-omni \
      -v "${MODEL_DIR}:/models/MOSS-Transcribe-Diarize:ro" \
      -v "${CFG}:/app/configs/moss_td_npu.yaml:ro" \
      "${IMAGE}" \
      serve \
        --model-path /models/MOSS-Transcribe-Diarize \
        --config /app/configs/moss_td_npu.yaml \
        --port "${PORT}"
    echo "logs: docker logs -f ${NAME}"
    ;;

  test)
    audio=${2:-}
    curl -s "http://localhost:${PORT}/v1/models" | python3 -m json.tool
    if [ -n "${audio}" ]; then
      curl -s -X POST "http://localhost:${PORT}/v1/audio/transcriptions" \
        -F "file=@${audio}" -F response_format=verbose_json \
        | python3 -m json.tool | head -60
    fi
    ;;

  all)
    "$0" build && "$0" model && "$0" serve
    ;;

  *)
    echo "usage: $0 [build|model|serve|test [audio.wav]|all]" >&2; exit 2 ;;
esac

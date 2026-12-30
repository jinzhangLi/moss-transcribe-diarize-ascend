# Base image requirements are enforced by check_base_image.py below.
# No BuildKit-only syntax is used so the legacy builder works too.
# Required: the MindIE 310P / 300I Pro adaptation image
# (3.1.0-cann9.0.1-torch_npu2.9.0.post4-310p-openeuler24.03_lts-py3.11),
# which ships atb_llm under /usr/local/Ascend/atb-models and mindie_llm.
# Package metadata cannot establish hardware or driver compatibility.
# Public AscendHub MindIE image; override with --build-arg BASE_IMAGE=... for mirrors/private registries.
ARG BASE_IMAGE=swr.cn-south-1.myhuaweicloud.com/ascendhub/mindie:3.1.0-cann9.0.1-torch_npu2.9.0.post4-310p-openeuler24.03_lts-py3.11
FROM ${BASE_IMAGE}

USER root
WORKDIR /app

# Inspect distribution metadata only; do not initialize torch_npu during build.
# Kept as a script file: the legacy (non-BuildKit) builder truncates heredocs.
COPY check_base_image.py /tmp/check_base_image.py
RUN python /tmp/check_base_image.py

# ffmpeg ships in the MindIE adaptation image (same assumption as the 910B build).

# Defaults to official PyPI when PIP_INDEX_URL is unset/empty.
ARG PIP_INDEX_URL
COPY requirements.txt /app/requirements.txt
RUN python -m pip install --no-cache-dir ${PIP_INDEX_URL:+--index-url=$PIP_INDEX_URL} \
    --constraint /tmp/base-constraints.txt --requirement /app/requirements.txt

COPY *.py /app/
COPY tests/ /app/tests/
COPY entrypoint.sh /app/entrypoint.sh

ENV MODEL_PATH=/models/MOSS-Transcribe-Diarize \
    NPU_DEVICE=npu:0 \
    MAX_CONTEXT_TOKENS=16384 \
    ENCODER_BATCH_SIZE=1 \
    PREFILL_CHUNK_SIZE=512 \
    MAX_AUDIO_SECONDS=600 \
    MAX_UPLOAD_MB=100 \
    DECODER_BACKEND=atbv3 \
    ATB_MODELS_PATH=/usr/local/Ascend/atb-models \
    OMP_NUM_THREADS=4 \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    HF_HOME=/tmp/huggingface \
    MODEL_ID=MOSS-Transcribe-Diarize

EXPOSE 8000
ENTRYPOINT ["bash", "/app/entrypoint.sh"]
CMD ["python", "-m", "uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]

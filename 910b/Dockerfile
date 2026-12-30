# MOSS-Transcribe-Diarize serving on Ascend 910B via sglang-omni (NPU build)
# Base: official SGLang Ascend image, CANN 9.0.0 / py3.11 / torch+torch_npu 2.10
#       / triton-ascend / sgl-kernel-npu / sglang v0.5.18 (matches sglang-omni precheck)
#
# Offline build: run scripts/fetch_omni_source.sh on a networked machine to place
# vendor/sglang-omni.tar.gz in the build context first. When the tarball is absent,
# the build downloads OMNI_REF directly from GitHub. PIP_INDEX_URL optionally
# overrides the default PyPI index (official PyPI when unset).
ARG BASE_IMAGE=quay.io/ascend/sglang:v0.5.18-cann9.0.0-910b
FROM ${BASE_IMAGE}

ARG OMNI_REF=822b7c276b436fad05ce9b20fb67a13c35dd0f1d
ARG PIP_INDEX_URL

ENV PIP_NO_CACHE_DIR=1

COPY vendor /tmp/vendor
# --skip-device-check still imports native NPU libraries, which can abort without devices.
# The source scan below rejects Omni revisions needing sglang>=0.5.19 (upstream 76a2a48),
# which otherwise only surface as ModuleNotFoundError at container startup.
RUN set -eu; \
    tarball=/tmp/vendor/sglang-omni.tar.gz; \
    if [ ! -f "$tarball" ]; then \
        mkdir -p /tmp/vendor; \
        python3 -c "import urllib.request; urllib.request.urlretrieve('https://codeload.github.com/sgl-project/sglang-omni/tar.gz/${OMNI_REF}', '$tarball')"; \
    fi \
 && mkdir -p /opt \
 && tar -xf "$tarball" -C /opt \
 && rm -rf /tmp/vendor \
 && mv /opt/sglang-omni-* /opt/sglang-omni \
 && cd /opt/sglang-omni \
 && python3 -c 'import sys; from importlib.metadata import distributions, version; from packaging.version import Version; \
    packages = ("torch", "torch-npu", "triton-ascend", "sgl-kernel-npu", "sglang"); \
    versions = {name: version(name) for name in packages}; \
    Version(versions["sglang"]).release[:3] == (0, 5, 18) or sys.exit("SGLang must be on the 0.5.18 release line"); \
    Version(versions["torch"]).release[:2] == Version(versions["torch-npu"]).release[:2] or sys.exit("torch and torch_npu major.minor versions must match"); \
    versions.update({d.metadata["Name"]: d.version for d in distributions() if d.metadata["Name"].lower().replace("_", "-") in ("torchaudio", "torchvision", "memfabric")}); \
    print("\n".join(f"{name}=={value}" for name, value in versions.items()))' > /tmp/npu-constraints.txt \
 && python3 -c 'import sys, pathlib; \
    banned = ("sglang.srt.arg_groups.model_override_base", ".resolve_once("); \
    hits = [str(p.relative_to("."))+":"+str(i)+": "+line.strip() \
            for p in pathlib.Path("sglang_omni").rglob("*.py") \
            for i, line in enumerate(p.read_text(encoding="utf-8", errors="replace").splitlines(), 1) \
            if any(b in line for b in banned)]; \
    sys.exit("Omni source targets sglang 0.5.19 APIs but base image is 0.5.18:\n"+"\n".join(hits)) if hits else None' \
 && cp pyproject_npu.toml pyproject.toml \
 && python3 -m pip install ${PIP_INDEX_URL:+--index-url=$PIP_INDEX_URL} -c /tmp/npu-constraints.txt -e . \
 && rm /tmp/npu-constraints.txt

RUN python3 -m pip install ${PIP_INDEX_URL:+--index-url=$PIP_INDEX_URL} -U modelscope

# Fix concurrent decode-graph deadlock on 910B: the base image's NPU backend runs
# graph.update() on a background thread concurrently with graph.replay() on the
# same captured graph, which wedges in graph_task_update_end under concurrent
# requests (py-spy: scheduler-asr stuck in thread.join, _update thread stuck in
# torch_npu graph_task_update_end). Serialize update-then-replay; keeps the decode
# CUDA graph and its throughput. Aborts loudly if the base layout ever changes.
COPY patches/serialize_npu_graph_input_update.py /tmp/serialize_npu_graph_input_update.py
RUN python3 /tmp/serialize_npu_graph_input_update.py \
 && rm /tmp/serialize_npu_graph_input_update.py

WORKDIR /app
EXPOSE 8000

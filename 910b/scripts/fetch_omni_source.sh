#!/usr/bin/env bash
# Run on a networked machine: fetch sglang-omni source tarball into vendor/.
# The tarball root dir (sglang-omni-<ref>/) matches the mv glob in the Dockerfile.
#
# Default is pinned to the last Omni commit compatible with the Ascend base
# image's sglang==0.5.18. Upstream commit 76a2a48 ("Bump SGLang to 0.5.19")
# introduced sglang.srt.arg_groups.model_override_base imports that break at
# startup on 0.5.18. Bump OMNI_REF only together with a matching base image.
set -euo pipefail

OMNI_REF=${OMNI_REF:-822b7c276b436fad05ce9b20fb67a13c35dd0f1d}
REF=${1:-${OMNI_REF}}
OUT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/vendor"
mkdir -p "${OUT}"

# codeload's bare-ref path accepts a commit SHA, tag, or branch name.
curl -fL "https://codeload.github.com/sgl-project/sglang-omni/tar.gz/${REF}" \
  -o "${OUT}/sglang-omni.tar.gz"

echo "saved ref=${REF}: ${OUT}/sglang-omni.tar.gz ($(du -h "${OUT}/sglang-omni.tar.gz" | cut -f1))"
echo "for offline builds, copy 910b/ (incl. vendor/) to the build host and run: docker build -t moss-td-910b:latest ."

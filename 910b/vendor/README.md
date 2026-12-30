# vendor

离线构建前可在有网机器上执行 `bash scripts/fetch_omni_source.sh`，生成 `sglang-omni.tar.gz` 放在本目录（已被 `.gitignore` 忽略）。

若本目录没有该压缩包，Dockerfile 会在构建时自动从 GitHub 拉取 `OMNI_REF` 指定的锁定 commit。

# MOSS-Transcribe-Diarize on Ascend 910B (SGLang-Omni)

在 910B 上用 sglang-omni（SGLang 官方 omni 分支）启动 MOSS-Transcribe-Diarize 0.9B，
暴露 OpenAI 兼容 `/v1/audio/transcriptions` 端点。

> **上游关系**：本目录是上游 [OpenMOSS/MOSS-Transcribe-Diarize](https://github.com/OpenMOSS/MOSS-Transcribe-Diarize)
> 官方推荐的推理后端 `sglang-omni` 在昇腾 910B 上的下游部署封装。模型权重来自官方源
> （ModelScope `openmoss/MOSS-Transcribe-Diarize`），`sglang-omni` 源码构建时从
> [sgl-project/sglang-omni](https://github.com/sgl-project/sglang-omni) 拉取锁定 commit，均不随本仓库 git 分发；
> 本目录只新增 NPU 参数配置（`configs/`）与运行时补丁（`patches/`）。完整上下游映射见
> [根 README](../README.md) 的「与上游仓库的关系」一节。

## 结论与依据

- MOSS-TD 的 sglang 实现在 [sgl-project/sglang-omni](https://github.com/sgl-project/sglang-omni)
  （`sgl-omni serve`），原生提供 `/v1/audio/transcriptions`。
- sglang-omni 有官方 Ascend NPU 安装路径（`docs/get_started/installation_npu.md`、
  `scripts/npu/install_npu.sh`），要求 **SGLang 0.5.18 发行线**（拒绝其它版本）。
- SGLang 官方发布 910B 镜像 `quay.io/ascend/sglang:v0.5.18-cann9.0.0-910b`
  （CANN 9.0.0 / Python 3.11 / torch 2.10 + torch_npu + triton-ascend + sgl-kernel-npu 已装好），
  与 sglang-omni NPU 预检正好匹配（Dockerfile 默认使用，可用 `BASE_IMAGE` 覆盖为自有镜像仓地址）。
- NPU 上 ASR 音频模型有先例：sglang-omni 的 NPU CI 已覆盖 Qwen3-ASR。
- ⚠️ 风险：MOSS-TD 本身未在 NPU CI 中验证（NPU 示例配置目前只有 Qwen3-TTS）。
  Whisper encoder 的 CUDA-graph 捕获路径（`encoder_cuda_graph.py`）是 CUDA-only，
  但在 `disable_cuda_graph: true` 时不会被初始化（`engine_builder.py` 里由
  `generation_cuda_graph_enabled` 门控），理论可绕开。真跑不通的兜底见文末。

## 组件版本矩阵

| 组件 | 版本 |
|---|---|
| 硬件 | Ascend 910B（A2 系列，Atlas 800I/300I 等） |
| HDK（驱动+固件） | 与 CANN 9.0.0 匹配的发行版 |
| CANN | 9.0.0（Toolkit + ops + NNAL） |
| torch / torch_npu | 2.10.0 / 2.10.0（镜像内已含） |
| triton-ascend | 随 CANN 9.0.0 发行线（镜像内已含） |
| sgl-kernel-npu | 匹配 torch2.10/py3.11/910b（镜像内已含） |
| SGLang | v0.5.18 NPU 版（镜像内已含） |
| sglang-omni | 固定在 `822b7c2`（`pyproject_npu.toml` editable 安装） |
| Python | 3.11 |

驱动/CANN 需在宿主机预先装好（官方文档：CANN 9.0.0 软件安装指南 + HDK 社区下载页）。

## 步骤

### 0. 宿主机前置

```bash
# 驱动/固件/CANN 装好后验证
npu-smi info
# docker 需按昇腾方式透传设备（deploy.sh 已带 --device 参数，或用 ascend-docker-cli 安装的 runtime）
```

### 1. 构建镜像

**在线构建**：`vendor/` 中没有源码包时，Dockerfile 会自动从 GitHub 下载锁定 commit 的 sglang-omni：

```bash
docker build -t moss-td-910b:latest .
# 或 bash deploy.sh build
```

**离线构建**（构建机无外网）：先在有网机器预取源码包到 `vendor/`，再把 `910b/` 整个目录拷到构建机：

```bash
# 有网机器：拉 sglang-omni 源码包到 vendor/sglang-omni.tar.gz（默认锁定 822b7c2）
bash scripts/fetch_omni_source.sh
# 离线构建机：
docker build -t moss-td-910b:latest .
```

Omni 源码必须停在 0.5.18 兼容线上：上游 `76a2a48`（"[Deps] Bump SGLang to 0.5.19"）
开始引用 `sglang.srt.arg_groups.model_override_base` 与 `ServerArgs.resolve_once()`，
这两个 API 在基础镜像的 0.5.18 里不存在，症状是启动即 `ModuleNotFoundError`。
因此 `fetch_omni_source.sh` 默认 `OMNI_REF=822b7c2`；Dockerfile 在 pip 安装前会全树扫描
这两个 API，命中即构建失败，避免把错配带到运行时。只升 Omni 不升基础镜像无效，
反之要用 0.5.19 版 SGLang 的昇腾镜像（当前无官方发行）。

pip 依赖默认从官方 PyPI 解析；可通过 `--build-arg PIP_INDEX_URL=<镜像源地址>`（或 `PIP_INDEX_URL=... bash deploy.sh build`）
指定加速/内网源。完全离线的 pip 环境需自行预置 wheels 并在 Dockerfile 中加 `--no-index --find-links`。
镜像仓不可直连时同样用 `--build-arg BASE_IMAGE=<镜像仓>/sglang:<tag>` 覆盖基础镜像。

构建阶段不调用 `install_npu.sh`：即使传 `--skip-device-check`，它仍会导入原生 NPU 库，
在未挂载设备/驱动的构建容器中可能直接 abort（退出码 134）。Dockerfile 只读取包元数据校验版本，
使用上游 `pyproject_npu.toml` 安装，并将基础镜像中的 NPU 栈及已安装的 torchaudio/torchvision/memfabric
版本写入 pip constraints；依赖冲突会使构建失败，而不是替换这些组件。设备检查留到挂载 NPU 后运行。

### 2. 下载模型（容器内拉取，宿主机零依赖）

镜像已内置 modelscope CLI，默认从公网 ModelScope 拉取（可用 `MODELSCOPE_ENDPOINT` 指定自定义端点）：

```bash
bash deploy.sh model    # docker run --entrypoint python3 ... modelscope download
```

权重落在宿主机 `${MODEL_DIR:-/data/models/MOSS-Transcribe-Diarize}`，serve 时只读挂载进容器。

### 3. 启动

```bash
docker compose up -d       # 默认 davinci0，默认网桥，宿主 41008 → 容器 8000
docker compose logs -f     # 首次启动加载权重较慢
# 覆盖默认值：
CARD=1 PORT=41008 MODEL_DIR=/data/models/MOSS-Transcribe-Diarize docker compose up -d
```

compose 显式 `network_mode: bridge`，挂 Docker 默认网桥，不会新建 `<项目>_default` 网络；
端口走 `${PORT:-41008}:8000` 映射。等价脚本方式 `PORT=41008 bash deploy.sh serve`
仍用 `--network=host`（端口直接 41008，不做映射），两条路只选其一。

关键覆盖在 `configs/moss_td_npu.yaml`：`attention_backend: ascend`、
`sampling_backend: pytorch`、`cuda_graph_backend_prefill: disabled`、
`disable_overlap_schedule: true`、`enable_torch_compile: false`、
`encoder_chunk_buckets: []`（关闭 encoder graph，保留 decode graph）—— 与 sglang-omni 官方
Qwen3-TTS NPU 示例配置同套路，并覆盖 MOSS-TD 默认配置里的 `enable_torch_compile: True`。
yaml 中 `gpu: 0` / `device: "npu:0"` 指容器内逻辑卡号，物理卡通过 `CARD`（compose / deploy.sh）
或 `ASCEND_RT_VISIBLE_DEVICES` 映射。

### 4. 冒烟验证

```bash
bash deploy.sh test /data/some/audio.wav
```

## API

```
POST /v1/audio/transcriptions
  file=multipart 音频          model=可省略（用服务端默认）
  response_format=json | verbose_json | text | srt | vtt
  language=可选                max_new_tokens=长音频调大（如 65536）
  temperature=0（默认贪心）
```

- 输出为 `[start][Sxx]text[end]` 流式拼接；`verbose_json` 才给分段 segments。
- 该模型 **不支持** `/v1/audio/translations`（返回 400）。
- 支持 50+ 语种、最长约 90 分钟音频（128K 上下文）、默认 prompt 即转写+说话人分离，
  可在 `prompt` 字段追加「热词提示：…」做 hotword 增强。

```bash
curl -X POST http://localhost:41008/v1/audio/transcriptions \
  -F file=@audio.wav -F response_format=verbose_json \
  -F max_new_tokens=65536
```

## 风险与兜底

1. **起服务时报未知 engine 参数**：`attention_backend`/`sampling_backend`/
   `disable_overlap_schedule` 是 SGLang NPU 版 ServerArgs 直通键（EngineArgs `extra=allow`），
   若版本对不上会显式报错，删掉对应键逐项试。
2. **某算子无 NPU 实现**：优先升到 `main-cann9.0.0-910b` 每日镜像
   （注意 sglang-omni 预检只收 0.5.18 线，需要先装匹配的 sglang）。
3. **彻底跑不通**：兜底走 transformers + torch_npu（`attn_implementation=sdpa`，
   模型自带 fastapi 依赖可自己包一层 OpenAI 兼容端点），或提 issue 到
   sglang-omni（他们 NPU CI 正在往 ASR 模型扩，Qwen3-ASR 已进）。
4. 长音频并发吞吐未实测，910B 显存 64GB 对 0.9B 模型余量很大，
   `max_running_requests` 可从 8 往上调压测。

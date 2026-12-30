# MOSS-Transcribe-Diarize on Ascend NPU（910B / 300I Pro 双硬件适配）

在昇腾 NPU 上部署 [OpenMOSS/MOSS-Transcribe-Diarize](https://github.com/OpenMOSS/MOSS-Transcribe-Diarize)（官方模型权重：
[ModelScope `openmoss/MOSS-Transcribe-Diarize`](https://modelscope.cn/models/openmoss/MOSS-Transcribe-Diarize) /
[HuggingFace `OpenMOSS-Team/MOSS-Transcribe-Diarize`](https://huggingface.co/OpenMOSS-Team/MOSS-Transcribe-Diarize)）0.9B，
对外暴露 OpenAI 兼容的 `POST /v1/audio/transcriptions`：语音转写 + 说话人分离
（`[start][Sxx]text[end]` 流式拼接，`verbose_json` 给分段），支持 50+ 语种、
hotword 提示，默认 prompt 即转写+分离，不需要 `/v1/audio/translations`。

仓库按硬件分成两个**互不共享代码**的部署变体，各自带完整 Dockerfile / 部署脚本 / README：

```
910b/        # 910B 变体：sglang-omni（SGLang 官方 omni 分支）原生 NPU 路径
300i-pro/    # 300I Pro（310P）变体：自建 FastAPI 服务 + ATB 图引擎解码器
```

## 与上游仓库的关系（Upstream / Downstream）

本仓库是 **[OpenMOSS/MOSS-Transcribe-Diarize](https://github.com/OpenMOSS/MOSS-Transcribe-Diarize)** 的
**下游（downstream）硬件部署适配仓库**，不是上游官方仓库的分支或镜像，也不隶属 OpenMOSS 团队。

```text
上游（官方模型与参考实现，Apache-2.0）
  OpenMOSS/MOSS-Transcribe-Diarize
    ├─ 模型结构 / remote code（moss_transcribe_diarize 包，面向 transformers>=5.6）
    ├─ 官方权重（0.9B，Apache-2.0）：
    │    HuggingFace: OpenMOSS-Team/MOSS-Transcribe-Diarize
    │    ModelScope : openmoss/MOSS-Transcribe-Diarize   ← deploy.sh model 默认拉取源
    └─ 官方推荐推理引擎（主要面向 CUDA）：sgl-project/sglang-omni、vLLM
                          │
                          ▼  模型权重、remote code、prompt 与输出协议来自上游
本仓库（下游昇腾 NPU 部署适配，Apache-2.0）
    ├─ 910b/       复用上游推荐的 sglang-omni 推理路径 + NPU 参数覆盖与并发补丁
    └─ 300i-pro/   直接加载官方权重（remote code）+ transformers 4.51 垫片 + ATB 图解码适配
                          │
                          ▼  对外输出（下游服务）
昇腾 910B / Atlas 300I Pro 上的 OpenAI 兼容服务：POST /v1/audio/transcriptions
```

### 上游与本仓库的分工边界

| 维度 | 上游官方仓库 | 本仓库（下游） |
|---|---|---|
| 核心职责 | 模型结构定义、remote code、官方权重、微调脚本（`finetune.py`）、字幕工具与 prompt 规范 | 昇腾 NPU（910B / 310P）上的容器化推理部署与服务接口适配 |
| 模型权重 | 训练并发布权重（HuggingFace / ModelScope） | **不训练、不微调、不重新分发权重文件**；`deploy.sh model` 只从官方源拉取并只读挂载 |
| 官方运行栈 | Python 3.12、`transformers>=5.6,<6`、PyTorch（CUDA 为主） | 910B：CANN 9.0 + sglang-omni NPU；310P：CANN 9.0.1 + MindIE（锁 `transformers==4.51.0`）+ torch_npu |
| 推理后端 | SGLang Omni（CUDA 13）、vLLM（CUDA 12/13） | 910B 用 SGLang Omni 的 Ascend NPU 路径；310P 自建 FastAPI + ATB V3 解码器 |
| 许可证 | Apache-2.0（代码与 ModelScope 权重均为 `apache-2.0`） | Apache-2.0（见 `LICENSE`、`NOTICE`） |

### 上游代码/接口到本仓库的映射（改了什么、没改什么）

| 上游资产 | 本仓库如何使用 / 改造 | 位置 |
|---|---|---|
| 官方权重目录（`config.json`、safetensors、tokenizer、`modeling_*.py` 等 remote code） | 原样下载加载，不改权重值；通过 `trust_remote_code` 运行权重内模型类 | 运行时挂载目录 `/models/MOSS-Transcribe-Diarize` |
| 上游 remote code 面向 transformers 5.6 API | 310P 在加载前注入兼容垫片（`torch_compilable_check` 替身、`extra_special_tokens` list→dict、`sliding_window=None` 修正）以在 MindIE 钉死的 4.51 下运行 | `300i-pro/runtime.py` |
| 上游默认 `sdpa` / `flash_attention_2` attention 与 HF generate 循环 | 310P 注册自定义 `ascend310p` attention（FP16 NPU 算子路径）并替换解码器为 ATB V3 Python 图引擎（含权重前缀、audio embedding 旁路等 4 处 MOSS 适配） | `300i-pro/attention.py`、`atb_decoder.py`、`atb_v3_decoder.py` |
| 上游规范输出 `[start][Sxx]text[end]` 与 sglang-omni 的 `MossTranscribeDiarizeAdapter` 解析逻辑 | `300i-pro/transcript.py` 的分段解析移植自 sglang-omni 适配器（Apache-2.0，出处见文件头注释与 `NOTICE`），用于对齐 `verbose_json` 与 srt/vtt 字幕格式 | `300i-pro/transcript.py` |
| 上游推荐的 `sgl-omni serve` 服务 | 910B 原样使用上游 `sgl-omni` 命令与 `/v1/audio/transcriptions` schema；仅通过 yaml 覆盖 NPU 引擎参数，并在镜像构建期应用 decode graph 并发更新串行化补丁 | `910b/configs/moss_td_npu.yaml`、`910b/patches/` |

> 注：`sglang-omni` 源码仓本身不随本仓库 git 分发（`910b/vendor/` 只保留说明文件）。在线构建时 Dockerfile 按锁定的
> commit `822b7c2` 从 `sgl-project/sglang-omni` 拉取；离线构建可自行预取源码包放入 `vendor/`。

### 问题反馈归属与跟随上游升级

- **问题去哪提**：
  - 识别准确率、模型结构/权重、训练微调、官方 prompt 语义 → 上游 [OpenMOSS/MOSS-Transcribe-Diarize Issues](https://github.com/OpenMOSS/MOSS-Transcribe-Diarize/issues)。
  - sglang-omni 引擎通用逻辑问题 → [sgl-project/sglang-omni](https://github.com/sgl-project/sglang-omni)。
  - 昇腾 NPU 部署（CANN/torch_npu 版本匹配、ATB 图解码、NPU yaml 开关、本仓库补丁与 compose/脚本）→ 本仓库 issue。
- **跟随上游升级的检查点**（升级权重版本或 `OMNI_REF` 前必读）：
  1. 上游 `pyproject.toml` 当前要求 `transformers>=5.6`：310P 的 `4.51.0` 兼容垫片针对当前 remote code 编写，若上游 `modeling_*.py` / `configuration_*.py` 新增 5.x API 或改动层名/权重键前缀（解码器适配依赖 `model.language_model` 前缀），需同步更新 `300i-pro/runtime.py` 垫片与解码器适配。
  2. 上游 tokenizer 配置格式若变化（如 `extra_special_tokens` 结构），先核对 `runtime.py` 的转换逻辑是否仍适用。
  3. 升级 `sglang-omni`（`OMNI_REF`）时，注意上游 `76a2a48` 起需要 SGLang 0.5.19 API，与默认基础镜像的 SGLang `0.5.18` 不兼容（构建期已有拦截检查）。
  4. 若上游将 NPU 图并发修复合入官方 `sglang-omni` 主线，本仓库 `910b/patches/` 对应补丁可在升级后评估下线。


## 为什么是两个变体：310P 与 910B 不是同一颗 AI Core

两者同属达芬奇（Da Vinci）架构家族、共用 CANN/AscendCL 编程模型与 ATC 图编译链路，
算子概念通用；但核心规格、代际和软件栈差异足以让推理路线完全不同：

| | Ascend 910B | Ascend 310P（Atlas 300I Pro） |
|---|---|---|
| AI Core | 32 颗达芬奇大核（Da Vinci Max） | 边缘级少核设计（Da Vinci V200，310P 为 8 核） |
| CPU | 16× TaiShan V110 | TaiShan V200M |
| 定位 | 训练/大推理 | 边缘推理卡 |
| 精度 | FP16/FP32/INT8，910B 支持 BF16 | FP16/INT8 为主，无训练能力 |

工程上的直接后果：

- **算子集与图编译产物不通用**——910B 上编译的图/高性能 kernel 不能假设在 310P 上跑，要分别编译验证；
- **软件栈分叉**——910B 走官方 SGLang NPU 镜像 + sglang-omni；310P 走 MindIE 适配镜像 + atb_llm，
  transformers 还被 MindIE 钉在 4.51.0（与 910B 镜像里的 torch 2.10 / 新版栈不同）；
- **同一模型在两侧的瓶颈完全不同**——310P 上 decode 的 C++ ATB 图直接不可用（见下），
  910B 上 encoder 的 graph 捕获会死锁。适配逻辑基本就是在各自绕开这些硬限制。

## 910B 适配逻辑（`910b/`）

路线：上游 [sgl-project/sglang-omni](https://github.com/sgl-project/sglang-omni) 的 `sgl-omni serve`，
原生提供 `/v1/audio/transcriptions`。适配集中在三处：

**1. 版本锁定（构建期强制）**
- 基础镜像默认用官方公网镜像 `quay.io/ascend/sglang:v0.5.18-cann9.0.0-910b`
  （可通过 `BASE_IMAGE` 覆盖为自有镜像仓地址），CANN 9.0.0 / torch 2.10 / py3.11 /
  triton-ascend / sgl-kernel-npu 齐备。
- sglang-omni 源码 vendor 预取并锁在 commit `822b7c2`：上游 `76a2a48` 起引用
  sglang 0.5.19 才有的 API（`model_override_base` / `resolve_once()`），在 0.5.18 镜像上
  启动即 `ModuleNotFoundError`。Dockerfile 全树扫描这两个 API，命中即构建失败。
- pip 默认从官方 PyPI 解析依赖（可用 `PIP_INDEX_URL` 指定镜像源），基础镜像里的 NPU 栈/torchaudio/memfabric 版本写进 constraints 钉死。

**2. NPU 引擎开关（`configs/moss_td_npu.yaml`）**
- `attention_backend: ascend`、`sampling_backend: pytorch`、`cuda_graph_backend_prefill: disabled`、
  `disable_overlap_schedule: true`、`enable_torch_compile: false`——对齐 sglang-omni 官方
  Qwen3-TTS NPU 示例套路，并覆盖 MOSS-TD 默认的 `enable_torch_compile: True`。
- `encoder_cache_size_bytes: 0`：同一文件重复上传曾卡死——encoder LRU 缓存命中的
  side-stream 异步 H2D 回传在 NPU 上死锁。
- `encoder_chunk_buckets: []`：encoder graph 按 bucket 懒捕获，NPU 上 Whisper Conv2D
  捕获必败且把 stream 留在 captureActive 态，导致并发死锁；空列表 = 不捕任何 encoder graph，
  encoder 恒走 eager。
- **不要**加 `disable_cuda_graph: true`：它是 encoder+decode graph 总开关，会连 decode graph
  一起杀掉（吞吐 100+ → ~20 tok/s）。encoder graph 已由空 bucket 关掉，decode graph 必须保留。

**3. decode graph 并发死锁补丁（`patches/serialize_npu_graph_input_update.py`）**
- 根因：sglang NPU 后端在后台线程跑 `graph.update()`、主线程同时 `graph.replay()` 同一张捕获图，
  NPU 上 update 路径卡死在 `graph_task_update_end`，并发请求把整个 asr stage worker 挂死
  （py-spy 实证）。
- 修法：改成调用线程上先 update 再 replay 串行执行——语义上也更正确（replay 应看到更新后的
  seq_lens），decode graph 和吞吐完整保留。基础镜像布局变化时补丁脚本显式报错拒绝瞎猜。

部署：`docker compose up -d`（默认网桥 `network_mode: bridge`，宿主 41008 → 容器 8000，
`CARD`/`MODEL_DIR`/`PORT` 可覆盖）；脚本方式 `bash deploy.sh build|model|serve|test`
（`--network=host`，默认端口 8000，可用 `PORT=41008` 覆盖）；
权重走容器内 modelscope 拉取（默认公网 ModelScope，可用 `MODELSCOPE_ENDPOINT` 自定义端点），
只读挂载 `/models/MOSS-Transcribe-Diarize`。

## 300I Pro（310P）适配逻辑（`300i-pro/`）

路线：**自建 FastAPI 服务**（`app.py` + uvicorn，`runtime.py` 编排），
混合架构——**torch-npu eager 音频前端**（Whisper encoder + VQ adaptor）+
**ATB 图引擎 Qwen3 解码器**（默认 `DECODER_BACKEND=atbv3`）+
**启动时一次性预分配的固定 KV block 池**。权重只读挂载，服务启动不联网。

**1. 音频前端：自定义 310P attention 后端（`attention.py`）**
- `BACKEND_NAME='ascend310p'`，注册进 transformers `AttentionInterface` 与 Whisper attention 类表，
  纯推理、强制 FP16 Q/K/V、支持 2D padding mask 与 transformers 4.51 的 4D additive mask 两条流。

**2. 解码器：五种开关组合的真机结论（截至 2026-10-14）**

| 路线 | 开关 | 真机结论 |
|---|---|---|
| **MindIE V3 Python 图引擎** | `DECODER_BACKEND=atbv3`（默认） | **推荐，已真机跑通**。官方 qwen3 路由（engine.graph=python → FlashQwen2ForCausalLMV3）：warmup 用 Python 拼图一次性建 prefill+decode 两引擎，之后每步纯 engine execute；decode 走健康的 PagedAttention 算子，绕开 C++ Decoder_layer builder；decode 形状恒定 `[1,*]`，不随输入长度重编译是该路线关键收益 |
| ATB 原生 C++ 图 | `DECODER_BACKEND=atb`（不设 VIA_PREFILL） | 死刑：decode 图必挂 `SplitOperation splitSizes`（QKVLinearSplitPack 闭源缺陷，`ATB_DECODE_ATTN_BACKEND=aclnn` 强切 ACLNN 同挂） |
| ATB prefill 复用 =1 | `ATB_DECODE_VIA_PREFILL=1` | 死刑：310P PFA 对 Qs≠Kvs 的调用**静默算错**（不报错），输出乱码 |
| ATB prefill 复用 =2 | `ATB_DECODE_VIA_PREFILL=2` | 精度正确（用户确认），但每步全量 recompute O(T²)，0.74 tok/s，只作精度基准 |
| eager 兜底 | `DECODER_BACKEND=eager` | 精度正确，0.53 tok/s，op dispatch-bound（400+ 次下发/步），仅兜底 |

- `atbv3` 对 stock V3 的四处 MOSS 定制见 `atb_v3_decoder.py` 文件头：权重前缀
  `model.language_model`、prefill 吃预计算音频 embedding（inputs_embeds 旁路）、
  tie_word_embeddings 复用 embed_tokens、decode 在主机侧查表 embedding。
- atbv3 加载失败直接报错不静默回退；旧 `atb` 不可用时降级 eager 并打 warning。

**同场实测（2026-10-14，同一段 120.81s 音频，input=1649 / output=32，finish=length）：**

| 指标 | eager-fast | atb-prefill m2 | **atbv3** |
|---|---|---|---|
| encoder | 14.99s | 7.63s | **0.66s** |
| prefill | 11.31s | 0.85s | **0.23s** |
| decode | 60.68s | 52.31s | **0.40s** |
| 总耗时 | 87.32s | 61.13s | **1.59s** |
| RTF | 0.72 | 0.51 | **0.013** |
| decode tok/s | 0.53 | 0.61 | **80.75** |
| peak allocated | 2.09GB | 6.20GB | 6.52GB |

atbv3 是全场最强且相对 m2 全项占优：decode 52.3s → 0.40s（-99%），总耗时 -97%
（约 38 倍），RTF 0.013 留有约 75 倍实时余量；显存与 m2 持平（固定 KV 池 ≈6.2GB，
eager ≈2.1GB）。此时瓶颈已转移到 encoder（0.66s，占总耗时 41%）。
注：路线调查阶段的历史单测读数为 eager 0.53 / atb=2 0.74 tok/s，与本次同场数值
略有差异（不同轮次）；本表以同场数据为准。文本正确性尚未做 diff 验证
（目前只确认 output token 数与 finish=length 一致）。

**3. checkpoint 兼容垫片（`runtime.py`）——MindIE 镜像钉死 transformers 4.51.0，而 checkpoint
自带 remote code 按 5.x 写**
- `torch_compilable_check`（5.x-only）用 eager 等价物垫片，让 remote modeling 模块能 import；
- `tokenizer_config.json` 的 `extra_special_tokens` 是 list（5.x 格式），4.51 只认 dict，
  启动时 `.keys()` 崩——启动时把 list 收成 dict；
- 4.51 的掩码构造器不看 `layer_types`，`config.sliding_window` 非空就按滑窗截断，而
  checkpoint 未写该键、吃 Qwen3Config 默认 4096——加载后强制 `sliding_window = None`；
- **QScale 陷阱**：MOSS 28 层恰好命中 ATB 的 Qwen2.5-7B 分支条件，
  `atb_decoder.py`/`atb_v3_decoder.py` 已把 `transformers_version` 钉成 `0.0.0`，
  输出乱码/NaN 先查这里。

**4. 显存与并发模型**
- 固定 KV block 池（block size 128，`KV_POOL_BLOCKS` 启动即定死，不随流量增长），
  容量不够 `begin()` 抛 `CapacityError`（500 + 日志给出缺口）；
- 单请求串行：`Transcriber.lock` + 应用层 `request_lock`，撞车返回 429 不排队；
- `MAX_AUDIO_SECONDS=600` 超长直接 400，不自动切分；`max_new_tokens` 受
  `MAX_CONTEXT_TOKENS`（默认 16384，装不下 910B 那种 65536）约束。

**5. 构建与部署约束**
- 基础镜像 `mindie:3.1.0-cann9.0.1-torch_npu2.9.0.post4-310p-...`（默认华为云 SWR `ascendhub` 公网地址，`BASE_IMAGE` 可覆盖），
  atb_llm 在 `/usr/local/Ascend/atb-models`（不在 site-packages，entrypoint.sh source 其 set_env.sh）；
- **不用任何 BuildKit-only 语法**（legacy builder 会把 heredoc 截成空 stdin），
  基础镜像校验写成 `check_base_image.py` 用 COPY+RUN 执行，读包元数据钉死
  CANN/torch_npu/transformers 版本，不匹配直接构建失败；
- 部署可用 `docker compose up -d --build`（与 `deploy.sh` 默认镜像名统一为 `moss-td-300i-pro:latest`，
  `network_mode: bridge` 挂默认网桥、不新建项目网络，桥接 `41008:8000`，`CARD` 选卡、`MODEL_DIR`
  指权重目录、`PORT` 覆盖宿主机端口，无条件挂驱动目录）；
  `deploy.sh`（build/model/serve/infer/logs/stop，默认 41008）是等价替代；
  compose 改环境变量必须 `down && up` 重建。

## 两侧共同约定

- **运行期离线、构建可离线**：serve 阶段容器零联网（权重宿主机只读挂载、`HF_HUB_OFFLINE=1`）。
  910B 离线构建可在有网机器先跑 `scripts/fetch_omni_source.sh` 把源码包预取到 `vendor/` 再拷入构建机；
  若 `vendor/` 无源码包则构建时从 GitHub 自动拉取锁定的 commit。pip 默认官方 PyPI（`PIP_INDEX_URL`
  可覆盖为内网/镜像源）；权重用容器内 modelscope 拉取（默认公网 ModelScope，`MODELSCOPE_ENDPOINT` 可覆盖）。
- **同一套对外 API**：`/v1/audio/transcriptions`（file/model/response_format/language/
  max_new_tokens/temperature/prompt，支持 `stream=true` SSE，仅限 json/text），差异在限制上——
  300I Pro 单请求串行（并发撞车 429 不排队）、`max_new_tokens` 受上下文上限约束。
- 冒烟：910B `bash deploy.sh test audio.wav`；300I Pro `curl localhost:41008/health`
  （确认 `backend.backend == "atbv3"`）+ POST 转写；吞吐指标（encoder/prefill/decode_seconds、
  rtf、decode_tokens_per_second、peak_allocated_bytes）打印在服务端日志中。

## 测试与验收

- `300i-pro/tests/`：pytest，覆盖 ATB 解码器、checkpoint 兼容垫片、掩码流集成。
- 910B 无单测，靠 curl 冒烟 + 并发压测（`max_running_requests` 从 8 上调）。
- 真机验收清单（310P atbv3 吞吐基线、prefill 变长不重编译、长音频掩码不截断、
  KV 块不泄漏等）见 `300i-pro/README.md` 文末；910B 风险与兜底见 `910b/README.md` 文末。
- 详细排障记录（910B 并发卡死根因、310P 解码器路线死刑记录）见两侧 README 的
  「结论与依据」「解码器路线与真机结论」小节。

## 当前状态

- **910B**：sglang-omni + graph 串行化补丁跑通；长音频并发吞吐未实测（64GB 显存对
  0.9B 余量很大）。
- **300I Pro**：atbv3 路线 2026-10-14 真机跑通，并完成正式 wav（120.81s）同场实测——
  总耗时 1.59s、RTF 0.0132、decode 80.75 tok/s，三路线中最强（KV 池指纹 ≈6.2GB vs
  eager ≈2.1GB 可防打到旧服务）。待办：文本正确性 diff 验证、冷启动/稳态确认、
  长音频与并发泛化；遗留优化项是 encoder `query_chunk_size` 调优（实测 encoder
  0.66s 已占总耗时 41%，是新的最大头）。

## 许可证与致谢

- 本仓库代码以 [Apache-2.0](LICENSE) 开源；第三方组件来源声明见 [NOTICE](NOTICE)。
- 感谢 [OpenMOSS Team](https://github.com/OpenMOSS/MOSS-Transcribe-Diarize) 开源 MOSS-Transcribe-Diarize 模型与权重，
  以及 [sgl-project/sglang-omni](https://github.com/sgl-project/sglang-omni) 提供的推理框架与转写接口实现。

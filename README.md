# MOSS-Transcribe-Diarize on Ascend NPU（910B / 300I Pro 双硬件适配）

在昇腾 NPU 上部署 [openmoss/MOSS-Transcribe-Diarize](https://modelscope.cn/models/openmoss/MOSS-Transcribe-Diarize) 0.9B，
对外暴露 OpenAI 兼容的 `POST /v1/audio/transcriptions`：语音转写 + 说话人分离
（`[start][Sxx]text[end]` 流式拼接，`verbose_json` 给分段），支持 50+ 语种、
hotword 提示，默认 prompt 即转写+分离，不需要 `/v1/audio/translations`。

仓库按硬件分成两个**互不共享代码**的部署变体，各自带完整 Dockerfile / 部署脚本 / README：

```
910b/        # 910B 变体：sglang-omni（SGLang 官方 omni 分支）原生 NPU 路径
300i-pro/    # 300I Pro（310P）变体：自建 FastAPI 服务 + ATB 图引擎解码器
```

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

# MOSS-Transcribe-Diarize on Ascend 300I Pro (310P)

在 300I Pro（310P）上跑 MOSS-Transcribe-Diarize 0.9B，暴露 OpenAI 兼容
`/v1/audio/transcriptions`。走混合路线：**torch-npu eager 音频前端**（Whisper encoder + VQ adaptor）
+ **ATB 图引擎 Qwen3 解码器**（默认 `DECODER_BACKEND=atbv3`，MindIE 官方 V3/GraphType.PYTHON
路线：Python 拼图在 warmup 一次性建 prefill/decode 两引擎，之后每步纯 engine execute）
+ **启动时一次性预分配的固定 KV block 池**。

权重一律由宿主机目录**只读挂载**进容器，服务启动过程不联网、不下载。

> **上游关系**：本目录是上游官方仓库 [OpenMOSS/MOSS-Transcribe-Diarize](https://github.com/OpenMOSS/MOSS-Transcribe-Diarize)
> 在 310P 上的下游推理适配（非官方仓库，不改权重、不分发权重文件）。权重内的模型 remote code 原样使用，
> 与上游的差异集中在 transformers 4.51 兼容垫片（`runtime.py`）、`ascend310p` 自定义 attention（`attention.py`）
> 和 ATB V3 解码器（`atb_*decoder.py`）；分段解析移植自 sglang-omni 适配器（`transcript.py`，见根目录 `NOTICE`）。
> 完整上下游映射与升级注意事项见[根 README](../README.md) 的「与上游仓库的关系」一节。

## 与 910B 版的差异

| | 910B | 300I Pro |
|---|---|---|
| 推理栈 | sglang-omni（`sgl-omni serve`） | transformers 前端 + ATB 解码器，自带 FastAPI |
| 基础镜像 | `sglang:v0.5.18-cann9.0.0-910b` | `mindie:3.1.0-cann9.0.1-torch_npu2.9.0.post4-310p-openeuler24.03_lts-py3.11` |
| CANN / torch_npu | 9.0.0 / 2.10 | 9.0.1 / 2.9.0.post4 |
| 解码加速 | SGLang CUDA-graph（NPU 侧关图） | MindIE V3 Python 图引擎（`atbv3`，官方 qwen3 路线）；旧 C++ 图路线 decode 必挂，见下方真机结论 |
| KV 显存 | 引擎动态池 | 固定池，启动即定死，不随流量增长 |
| 端口映射 | 41008:8000（compose 默认 bridge；脚本 host 网络默认 8000） | 41008:8000（compose 默认 bridge，`PORT` 可覆盖；脚本默认同为 41008） |

## 组件版本矩阵

| 组件 | 版本 |
|---|---|
| 硬件 | Ascend 300I Pro（310P，Atlas 300I Pro / 800I A2 上的 310P 卡等） |
| HDK（驱动+固件） | 与 CANN 9.0.1 匹配的发行版 |
| CANN | 9.0.1（Toolkit + ops + NNAL，镜像内已含） |
| torch / torch_npu | 2.9.0 / 2.9.0.post4（镜像内已含） |
| atb_llm | MindIE 适配镜像内 `/usr/local/Ascend/atb-models`（不在 site-packages） |
| transformers | **4.51.0**（MindIE/atb_llm 兼容版，`check_base_image.py` 构建期钉死；不能装 5.x，会把 atb_llm 打挂。注意：checkpoint 自带 remote code 是按 5.x 写的，`runtime.py` 已内置 `torch_compilable_check` 兼容垫片，`attention.py` 按 4.51 的 4D additive 掩码流实现） |
| Python | 3.11 |

`check_base_image.py` 在构建期读包元数据把上面几项钉死，不匹配直接构建失败。
驱动/CANN 需在宿主机预先装好。

## 步骤

### 0. 宿主机前置

```bash
npu-smi info          # 能看到 310P 卡即可
docker info           # daemon 可用
```

设备/驱动挂载靠 `deploy.sh` 自动探测；用裸 `docker run` 时见下方第 3 步的等价命令。

### 1. 构建镜像

`BASE_IMAGE` 默认使用华为云 SWR 的公网 MindIE 镜像（与目标 310P/CANN/torch_npu 版本一致），直接构建即可：

```bash
docker build -t moss-td-300i-pro:latest .
# 或走脚本：bash deploy.sh build
```

要点：

- Dockerfile 不使用任何 BuildKit-only 语法（兼容 legacy builder），基础镜像校验写成
  `check_base_image.py` 用 `COPY` + `RUN` 执行。
- pip 默认走官方 PyPI；内网或加速场景可传 `PIP_INDEX_URL`（例如
  `docker build --build-arg PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple ...`），
  并用构建期从基础镜像抓到的 constraints 钉住 torch/torch_npu/transformers 版本。
- `BASE_IMAGE` 也可覆盖为自有镜像仓里的同版本 MindIE 镜像：
  `docker build --build-arg BASE_IMAGE=<your-registry>/mindie:<tag> -t moss-td-300i-pro:latest .`
- **不预装 ffmpeg**：假设 MindIE 适配镜像内已带。
- `.dockerignore` 排掉了 `models/`、`logs/`、缓存目录等；`tests/` 在构建上下文内（Dockerfile 会 `COPY tests/`）。
- `atb_llm` 使用基础镜像内置版本（`/usr/local/Ascend/atb-models`），仓库不附带其源码副本。

### 2. 权重落盘（一次性，可换成手工拷贝）

镜像内置 modelscope CLI，默认从公网 ModelScope 拉取（可用 `MODELSCOPE_ENDPOINT` 指定自建/内网镜像端点）：

```bash
bash deploy.sh model                       # 落到 <脚本目录>/models
# MODEL_DIR=/data/models/MOSS-Transcribe-Diarize bash deploy.sh model
```

已经有权重就跳过这一步，直接指向自己的目录。`deploy.sh` 只认「目录里有 `config.json` +
任意 `*.safetensors`」，已存在时拒绝覆盖。

### 3. 启动（docker-compose，实际部署方式）

部署以 `docker-compose.yml` 为准（不是 deploy.sh）：

```yaml
services:
  moss-310p:
    container_name: moss-310p
    build: .
    image: ${IMAGE:-moss-td-300i-pro:latest}
    privileged: true
    # 挂 Docker 默认网桥，不新建 compose 项目网络。
    network_mode: bridge
    shm_size: 16g
    environment:
      ASCEND_GLOBAL_LOG_LEVEL: 0
      ASCEND_SLOG_PRINT_TO_STDOUT: 1
      ASCEND_RT_VISIBLE_DEVICES: "${CARD:-0}"
      ASCEND_VISIBLE_DEVICES: "${CARD:-0}"
      DECODER_BACKEND: "${DECODER_BACKEND:-atbv3}"
      MAX_NEW_TOKENS: "${MAX_NEW_TOKENS:-}"
    volumes:
      - ${MODEL_DIR:-./models}:/models/MOSS-Transcribe-Diarize:ro
      - /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro
      - /usr/local/dcmi:/usr/local/dcmi:ro
      - /etc/ascend_install.info:/etc/ascend_install.info:ro
      - /usr/local/sbin/npu-smi:/usr/local/bin/npu-smi:ro
    ports:
      - "${PORT:-41008}:8000"
```

```bash
docker compose up -d --build
# 覆盖默认值，例如换卡/换端口/换权重目录：
CARD=0 PORT=41008 MODEL_DIR=/data/models/MOSS-Transcribe-Diarize docker compose up -d
```

compose 要点：

- `network_mode: bridge` 挂 Docker 默认网桥，不会新建 `<项目>_default`；端口靠
  `${PORT:-41008}:8000` 映射。要回到 compose 独立网络就删掉这一行（改完需 `down && up`）。
- 环境变量改动必须 `docker compose down && up` 重建容器才生效（`restart` 不重读 compose）；
  `down` 会清掉 `docker cp` 进去的调试文件，重建后要重拷。
- 驱动挂载是无条件挂（deploy.sh 是「存在才挂」）：宿主机缺该路径时 docker 会建空目录
  盖掉镜像内同名内容。
- compose 与 `deploy.sh` 默认镜像名均为 `moss-td-300i-pro:latest`（compose 可用 `IMAGE` 环境变量覆盖）。

调试轮次常在容器内手动起服务（`docker exec` 继承 compose 的 environment；容器是旧 env
时在命令前显式带上 `DECODER_BACKEND=atbv3`）：

```bash
docker exec -it moss-310p bash
pkill -f uvicorn; sleep 2
DECODER_BACKEND=atbv3 nohup python -m uvicorn app:app --host 0.0.0.0 --port 8000 > logs/<轮次>.log 2>&1 &
tail -f logs/<轮次>.log
```

启动日志 `Loaded ... decoder=atbv3` 一行确认后端真的选对了；metrics 里的
`peak_allocated` 指纹同理（atbv3/atb ≈ 6.2GB KV 池，eager ≈ 2.1GB），防止打到旧服务。

deploy.sh（build/model/serve/infer/logs/stop）与裸 `docker run` 仍是等价替代，命令见脚本内 `help`；默认端口同为 41008。

启动会做两件事，第一次启动慢是正常的：

1. HF 权重加载 + attn 后端注册；
2. decoder warmup：`atbv3` 在首次 forward 用 Python 拼图一次性编译 prefill + decode
   两张 ATB 图引擎（日志 `ATB v3 decoder warmup: building prefill/decode graph engines`
   → `warmup complete`）；旧 `atb` 路线编译的是 C++ 图。
   图编译期间 `/health` 还没就绪，别当成卡死。

查看日志 / 停止：

```bash
bash deploy.sh logs
bash deploy.sh stop     # 只停不删；重启用 docker start moss-td-300i-pro
```

### 4. 冒烟验证

```bash
curl -s localhost:41008/health | python -m json.tool
# 期望 backend.backend == "atbv3"；"atb"=旧路线（310P 上 decode 图会挂），
# "eager"=兜底路径，看启动日志确认是不是故意选的

# 测试音可用容器自带 ffmpeg 生成：
docker exec moss-310p ffmpeg -f lavfi -i sine=frequency=440:duration=5 /tmp/test.wav

curl -X POST http://localhost:41008/v1/audio/transcriptions \
  -F file=@/data/audio/test.wav -F response_format=verbose_json \
  -F max_new_tokens=8192

bash deploy.sh infer /data/audio/test.wav                 # 离线直推，不走 HTTP
bash deploy.sh infer /data/audio/test.wav --max-new-tokens 4096
```

`max_new_tokens` 会被钳制到剩余上下文（输入 token + 输出 token 不能超 `MAX_CONTEXT_TOKENS`），
默认 16384 装不下 910B 那种 65536；要更长输出就同时调大
`MAX_CONTEXT_TOKENS`（不超过 checkpoint 的 `max_position_embeddings`）和 `KV_POOL_BLOCKS`。

## 解码器路线与真机结论（截至 2026-10-14）

| 路线 | 开关 | 真机结论 |
|---|---|---|
| **MindIE V3 Python 图引擎** | `DECODER_BACKEND=atbv3` | **推荐，已跑通，全场最强**。官方 qwen3 路由（engine.graph=python → FlashQwen2ForCausalLMV3）：warmup 用 Python 拼图一次性建 prefill+decode 两引擎，decode 走 PagedAttention 健康算子，每步纯 engine execute。对 stock V3 的四处 MOSS 定制见 `atb_v3_decoder.py` 文件头注释。2026-10-14 正式 wav 实测 decode 80.75 tok/s / RTF 0.0132，见下方同场实测 |
| ATB 原生 C++ 图 | `DECODER_BACKEND=atb`（不设 VIA_PREFILL） | 死刑：decode 图必挂 `SplitOperation splitSizes`（QKVLinearSplitPack 闭源缺陷，`ATB_DECODE_ATTN_BACKEND=aclnn` 强切 ACLNN 同挂） |
| ATB prefill 复用 =1 | `ATB_DECODE_VIA_PREFILL=1` | 死刑：310P PFA 对 Qs≠Kvs 的调用**静默算错**（不报错），输出乱码 |
| ATB prefill 复用 =2 | `ATB_DECODE_VIA_PREFILL=2` | 精度正确（用户确认），但每步全量 recompute O(T²)，0.74 tok/s，只作精度基准 |
| eager 兜底 | `DECODER_BACKEND=eager` | 精度正确，0.53 tok/s，op dispatch-bound（400+ 次下发/步），仅兜底 |

## 同场实测对比（2026-10-14，同一段 120.81s 音频，input=1649 / output=32，finish=length）

| 指标 | eager-fast | atb-prefill m2 | **atbv3** |
|---|---|---|---|
| encoder | 14.99s | 7.63s | **0.66s** |
| prefill | 11.31s | 0.85s | **0.23s** |
| decode | 60.68s | 52.31s | **0.40s** |
| 总耗时 | 87.32s | 61.13s | **1.59s** |
| RTF | 0.72 | 0.51 | **0.013** |
| decode tok/s | 0.53 | 0.61 | **80.75** |
| peak allocated | 2.09GB | 6.20GB | 6.52GB |
| peak reserved | 2.34GB | 6.84GB | 7.15GB |

- atbv3 相对 m2 全项占优：decode -99%（52.3s → 0.40s），总耗时 -97%（约 38 倍），
  RTF 0.013 留有约 75 倍实时余量；显存与 m2 持平（固定 KV 池 ≈6.2GB）。
- 瓶颈已转移：decode 从占总耗时 85% 降到 25%，encoder（0.66s，41%）成为新的最大头，
  后续优化转 `query_chunk_size`。
- 上表路线调查阶段的历史单测读数为 eager 0.53 / atb=2 0.74 tok/s，与本次同场数值
  （0.53 / 0.61）略有差异，不同轮次测得；本表以同场数据为准。
- **文本正确性尚未 diff 验证**：目前只确认 output token 数与 `finish=length`
  和历史一致，转写文本对齐仍是待办（防「快了但错了」）。

## 可调环境变量

| 变量 | 默认 | 说明 |
|---|---|---|
| `DECODER_BACKEND` | `atbv3` | `atbv3`=MindIE V3 Python 图路线（**默认**；加载失败直接报错，不静默回退）；`atb`=旧 C++ 图路线（310P 上必须配 `ATB_DECODE_VIA_PREFILL=2` 才正确）；`eager`=HF eager 兜底。旧 `atb` 不可用时自动降级 `eager` 并打 warning |
| `ATB_DECODE_VIA_PREFILL` | 未设 | 仅旧 `atb` 路线：`2`=每步全量重 prefill（固定形状，精度基准）；`1`=chunked（310P 上乱码，勿用）；未设=原生 decode 图（310P 必挂） |
| `ATB_SPEED_HOME_PATH` | 自动探测 | V3 路线 import `_libatb_torch` 必需；未设时 `atb_v3_decoder` 在 `/usr/local/Ascend` 下 glob `lib/libatb_speed_torch.so` |
| `KV_POOL_BLOCKS` | 自动 | KV 池块数。留空 = 按 `MAX_CONTEXT_TOKENS + MAX_NEW_TOKENS`（未设置时池预留按 2048 计算） 刚好够一条最长请求 + 1 块预留。想并发/长音频就调大（显存换） |
| `MAX_CONTEXT_TOKENS` | 16384 | 输入+输出上限，会被 checkpoint 的 `max_position_embeddings` 截断 |
| `MAX_NEW_TOKENS` | 未设置 | 未设置时按时长自动计算；配置正整数后固定默认输出预算。请求参数优先，最终受剩余上下文限制 |
| `PREFILL_CHUNK_SIZE` | 512 | 仅 `eager` 路径用到 |
| `ENCODER_BATCH_SIZE` | 1 | Whisper encoder 分批 |
| `MAX_AUDIO_SECONDS` | 600 | 超长直接 400，不做自动切分 |
| `MAX_UPLOAD_MB` | 100 | 上传体积上限（中间件与 handler 双重限制） |
| `ATB_MODELS_PATH` | `/usr/local/Ascend/atb-models` | 换镜像时指路 |
| `MODELSCOPE_ENDPOINT` | 未设（公网 ModelScope 官方端点） | 仅 `model` 子命令用，可指定自建/内网镜像 |

单请求串行：`Transcriber.lock` + 应用层 `request_lock`，撞车返回 429，不会排队堆料。
KV 池不够时 `begin()` 抛 `CapacityError`（当前按服务端错误返回 500，容器日志里有需要多少块、
还剩多少块），处理方式是调大 `KV_POOL_BLOCKS` 或缩小该请求的 `max_new_tokens`。

## API

接口行为对齐 910B 的 sglang-omni（`/v1/audio/transcriptions` 同一套 schema）：

```
POST /v1/audio/transcriptions
  file=multipart 音频          model=可省略（任意值均接受，服务端用默认模型）
  response_format=json | verbose_json | text | srt | vtt
  language=可选                prompt=非空时替换默认转写指令，language 不拼入指令
  temperature=0（默认贪心，正温度时 top_k=50、top_p=0.95）    repetition_penalty=(0,2]，默认 1.0=关闭（显式设置才生效）
  max_new_tokens=请求值优先，其次为显式配置的 MAX_NEW_TOKENS，均未设时取
                max(512, ceil(音频秒数 × 10))，最终钳制到剩余上下文
  stream=true → SSE 流式（仅 json/text），事件 transcript.text.delta /
                transcript.text.done / [DONE]，断连自动中止解码
GET /health   → {"status": "healthy", ...}
GET /v1/models → sglang-omni ModelCard（id/object/created/owned_by/permission/root）
/v1/audio/translations → 400（模型不支持；未知 model 返回 404 model_not_found）
```

响应 schema（对齐 sglang-omni，排除 None 字段）：

- `json` → `{"text": ..., "usage": {"type": "duration", "seconds": N}}`
- `verbose_json` → `{"task": "transcribe", "language": ..., "duration": ..., "text": ...,
  "segments": [{"id", "start", "end", "text": "[S01]..."}], "usage": ...}`；解析不出分段时
  回退为整段 `[S01]` 段，时间戳钳制到音频时长 +5s 容差
- `text` → 纯文本；`srt`/`vtt` → 由分段生成，均返回 `text/plain`（vtt 小时为 0 时省略）

与 sglang-omni 的已知差异（310P 后端限制）：单请求串行，撞车返回 429 而不是排队；
不支持长音频自动切分（`MAX_AUDIO_SECONDS` 直接 400）。
注意：为对齐 sglang-omni，响应里不再带 `X-Finish-Reason` 头和 `metrics` 字段
（metrics 仍打在服务端日志里）；`finish_reason` 同样只在日志可见。

## 风险与真机验收清单

本地只能做语法校验，下面这些必须在 310P 上跑出来的数：

1. **atbv3 吞吐基线已测**：2026-10-14 同一段 120.81s 正式 wav 同场实测——atbv3
   总耗时 1.59s / RTF 0.0132 / decode 80.75 tok/s，对照 eager 87.32s / 0.53 tok/s、
   旧 atb=2 61.13s / 0.61 tok/s（完整数据见上方实测表）。**文本正确性尚未 diff
   验证**（目前只确认 output token 数与 finish=length 一致），转写文本与 eager
   基准逐段对齐是头号待办。
2. **atbv3 prefill 变长形状**：不同长度音频逐条跑，确认 ATB 引擎不因 prefill
   形状变化逐次重编译（decode 形状恒定 `[1,*]` 是该路线的关键收益点）。
3. **长音频单次 prefill** 的显存峰值（`peak_reserved_bytes`）与 `kv_pool_bytes` 之和不能顶到 HBM 上限。
4. `DECODER_BACKEND=eager` 兜底路径已验证正确（2026-10-14）。
5. `/health` 里 `backend.block_size / num_blocks / free_blocks / kv_pool_bytes` 是否符合预期，
   请求前后 `free_blocks` 要能回到初值（不泄漏块）。
6. QScale 陷阱：MOSS 是 28 层 + 310P 恰好命中 ATB 的 Qwen2.5-7B 分支条件，
   `atb_decoder.py`/`atb_v3_decoder.py` 已把 `transformers_version` 钉成 `0.0.0`。
   若输出乱码/NaN，先怀疑这里。
7. transformers 4.51 的掩码构造器不看 `use_sliding_window`/`layer_types`，只要
   `config.sliding_window` 非空就按滑窗截断；本 checkpoint 未写该键、吃 Qwen3Config
   默认 4096。`runtime.py` 已在加载后置 `text_config.sliding_window = None` 消除。
   真机验收要用超过 4096 token 的长音频（约 5 分钟以上）确认转写不丢段。
8. checkpoint 的 `tokenizer_config.json` 里 `extra_special_tokens` 是 list（transformers
   5.x 格式），4.51 只认 dict，启动时 tokenizer 初始化直接 `.keys()` 崩。
   `runtime.py._ensure_checkpoint_compat` 已垫片把 list 收成 4.51 原生支持的
   `{token: token}` dict，token 照常注册进 `all_special_tokens`。
9. 后续优化项：encoder `query_chunk_size` 调优（encoder 段 7.6~15s，是 RTF 第二贡献项，
   与解码器无关）。

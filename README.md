# SmartSubtitle — OpenHarmony 实时 AI 字幕

面向 OpenHarmony aarch64 平台的**端侧实时中英文字幕**应用。核心推理全部在本地完成，不依赖任何云端服务：

- **CPU 推理**：[sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) + 流式 Paraformer（中英双语）+ Silero VAD，可运行在**任意 aarch64 芯片**的 OpenHarmony 系统上；
- **NPU 推理**：模型经 [RKNN](https://github.com/airockchip/rknn-toolkit2) 转换后运行在 **Rockchip RK3588** NPU 上（rknpu2 运行时），优先适配 RK3588。

## 目录

- [整体架构](#整体架构)
- [仓库与版本要求](#仓库与版本要求)
- [环境准备](#环境准备)
- [CPU 推理环境搭建（任意 aarch64 OpenHarmony）](#cpu-推理环境搭建)
- [NPU 推理环境搭建（RK3588）](#npu-推理环境搭建rk3588)
- [NPU 精度调研记录（RK3588）](#npu-精度调研记录rk3588)
- [NPU 拼接路线（NPU 浅层 + CPU 深层）](#npu-拼接路线npu-浅层--cpu-深层)
- [独立二进制（CLI）构建与运行](#独立二进制构建与运行)
- [OpenHarmony 应用构建](#openharmony-应用构建)
- [应用实现说明](#应用实现说明)
- [常见问题](#常见问题)

## 整体架构

```
┌────────────────────────────────────────────────────────────┐
│                    OpenHarmony 应用 (HAP)                  │
│  ArkTS UI (entry/src/main/ets)                             │
│    pages/Index.ets      麦克风采集 + 字幕渲染 + 后端切换      │
│              │ feedAudio(ArrayBuffer) / startEngine()      │
│              ▼                                             │
│  NAPI 桥接 (entry/src/main/cpp/napi_init.cpp)              │
└──────────────┬─────────────────────────────────────────────┘
               │ 依赖
┌──────────────▼─────────────────────────────────────────────┐
│              subtitle core (core/，纯 C/C++，无 OHOS 依赖)  │
│  AsrBackend 接口                                            │
│   ├─ CpuBackend   sherpa-onnx 流式 Paraformer + Silero VAD  │
│   └─ NpuBackend   RKNN Runtime (RK3588 NPU) + CPU CTC 解码  │
│  smartsubtitle_cli  独立可执行程序（脱离应用直接运行）        │
└────────────────────────────────────────────────────────────┘
```

关键设计点：

1. **核心与解耦**：`core/` 目录不包含任何 OpenHarmony API，用任意 CMake + clang 工具链即可编译出静态库 `subtitle_core` 与独立二进制 `smartsubtitle_cli`，可直接在任何 aarch64 Linux/OpenHarmony 系统上以命令行方式运行验证；OpenHarmony 应用只是核心库之上的一层 NAPI 封装。
2. **双后端**：`AsrBackend` 统一接口（`Init/Feed/Reset`），CPU 与 NPU 后端可运行时切换；当某后端的第三方依赖未编译进来时自动退化为 stub 并给出明确的错误提示，工程始终可编译。
3. **实时管线**：麦克风 16 kHz/16bit/单声道 PCM → 100 ms 块 → Silero VAD 静音门控 → 流式识别 → partial/final 结果经 NAPI 线程安全函数回传 UI 渲染。

## 仓库与版本要求

| 组件 | 仓库 | 版本 | 用途 |
|---|---|---|---|
| sherpa-onnx | https://github.com/k2-fsa/sherpa-onnx | v1.10.30 | CPU 推理运行时（ONNX Runtime 封装） |
| onnxruntime | https://github.com/microsoft/onnxruntime | 1.17.1（sherpa-onnx 内部依赖） | CPU 推理引擎 |
| Paraformer（流式中英） | https://github.com/k2-fsa/sherpa-onnx/releases/tag/asr-models | sherpa-onnx-streaming-paraformer-bilingual-zh-en (2024-11-04) | 实时中英文字幕识别模型 |
| Silero VAD | https://github.com/snakers4/silero-vad（随 sherpa-onnx asr-models 发布 silero_vad.onnx） | v5 | 语音活动检测 |
| rknn-toolkit2 | https://github.com/airockchip/rknn-toolkit2 | v2.1.0 | x86 主机上把 ONNX 模型转换为 .rknn |
| rknpu2 | https://github.com/airockchip/rknn-model-zoo 与 https://github.com/airockchip/rknn-toolkit2 中的 runtime | v2.1.0 | RK3588 板端 NPU 运行时（librknnrt.so） |
| OpenHarmony SDK | 本地 SDK | API 18（兼容 API 15+） | 应用编译工具链（hvigor/clang） |

> 版本为当前验证组合；sherpa-onnx 向后兼容良好，更新版本亦可，但建议同步更新其附带的 onnxruntime。

## 环境准备

以下所有命令在 **x86_64 Linux 构建主机**（Ubuntu 20.04/22.04）上执行。

### 1. OpenHarmony SDK 与 clang 工具链

本工程统一使用 OpenHarmony SDK 自带的 clang 工具链编译原生代码：

```
~/tools/openharmony/Sdk/18/native/llvm/bin/clang++ --version
```

若该路径不存在，从 https://developer.openharmony.cn/ 下载 Linux 版 SDK（API 18）并解压到 `~/tools/openharmony/Sdk`。

### 2. 构建工具

```bash
# CMake >= 3.15、Python >= 3.10（rknn-toolkit2 需要）、hvigor 随 DevEco/SDK 提供
sudo apt install cmake python3.10 python3-pip
pip3 install --user numpy onnx  # rknn-toolkit2 的基础依赖
```

### 3. 下载第三方运行时与模型

```bash
mkdir -p ~/smartsubtitle-work && cd ~/smartsubtitle-work

# (1) sherpa-onnx 源码（用于交叉编译或获取预编译库）
git clone https://github.com/k2-fsa/sherpa-onnx.git
cd sherpa-onnx && git checkout v1.10.30 && cd ..

# (2) 流式 Paraformer 中英模型 + Silero VAD
wget https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-streaming-paraformer-bilingual-zh-en.tar.bz2
tar xf sherpa-onnx-streaming-paraformer-bilingual-zh-en.tar.bz2
wget https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx

# 说明: 以下文件因超过 GitHub 50M 建议上限未入库, 均来自上面的
# tar.bz2 压缩包内, 解压即得:
#   - decoder.int8.onnx (68 MB, 端侧推理必需)
#   - encoder.onnx / encoder.int8.onnx / decoder.onnx (>100M 原始模型)
# onnxruntime 交叉编译依赖 tensorboard.zip (73 MB) 会在配置阶段
# 由 onnxruntime 的 cmake 自动下载, 或手动放入 third_party/_deps-download/

# (3) rknpu2（RK3588 NPU 运行时）
git clone https://github.com/airockchip/rknn-toolkit2.git
cd rknn-toolkit2 && git checkout v2.1.0 && cd ..
```

## CPU 推理环境搭建

目标：让识别模型跑在**任意 aarch64 芯片**的 OpenHarmony 系统上（纯 CPU，ONNX Runtime）。

### 1. 模型准备

使用 sherpa-onnx 发布的流式 Paraformer 中英双语模型（int8 量化版体积小、适合端侧）：

```bash
cd ~/smartsubtitle-work/sherpa-onnx-streaming-paraformer-bilingual-zh-en
# int8 量化版（推荐端侧使用，约 30 MB）
ls sherpa-onnx-streaming-paraformer-bilingual-zh-en.int8.onnx tokens.txt
```

部署到设备（设备端通过 hdc shell 执行）：

```bash
hdc shell mkdir -p /data/local/tmp/smartsubtitle/models
hdc file send sherpa-onnx-streaming-paraformer-bilingual-zh-en.int8.onnx \
    /data/local/tmp/smartsubtitle/models/paraformer-streaming-zh-en.int8.onnx
hdc file send tokens.txt /data/local/tmp/smartsubtitle/models/tokens.txt
hdc file send ~/smartsubtitle-work/silero_vad.onnx /data/local/tmp/smartsubtitle/models/silero_vad.onnx
```

> 模型目录约定：`paraformer-streaming-zh-en.int8.onnx`、`tokens.txt`、`silero_vad.onnx`。应用（`pages/Index.ets`）默认从 `/data/local/tmp/smartsubtitle/models` 读取，可在代码中修改 `MODEL_DIR` 常量。

### 2. 交叉编译 sherpa-onnx（aarch64 / OpenHarmony）

sherpa-onnx v1.10.30 原始源码已按原样引入本仓库 `third_party/sherpa-onnx/`（未修改，便于后续对照修改源码）。它依赖的 onnxruntime 官方预编译包按 GNU libstdc++ 构建，与 OpenHarmony 的 libc++（`std::__n1` 版本空间）ABI 不兼容，因此必须用 OHOS clang 从源码重建 onnxruntime，再让 sherpa-onnx 使用。仓库已提供全流程脚本：

```bash
export OHOS_LLVM=~/tools/openharmony/Sdk/18/native/llvm/bin
export PATH=$OHOS_LLVM:$PATH

cd third_party

# (1) 交叉编译 onnxruntime 静态库（源码位于 third_party/onnxruntime，
#     检出 v1.17.1 发布对应提交 54153c73），产出
#     onnxruntime-linux-aarch64-static_lib-1.17.1.zip
./build-onnxruntime-ohos.sh

# (2) 交叉编译 sherpa-onnx C API（自动使用 (1) 的本地 zip），产出
#     sherpa-onnx/build-ohos/lib/libsherpa-onnx-c-api.a 与安装目录
#     sherpa-onnx/install/
./build-ohos.sh
```

两个脚本均为独立脚本，不依赖 OpenHarmony 应用工程。已对源码做过两处必要修改（均已入库）：

- `onnxruntime/cmake/deps.txt`：全部第三方依赖（abseil、protobuf、onnx、eigen、cutlass、tensorboard 等 45 项）改为指向 `third_party/_deps-download/` 本地预下载文件，其中 onnx（rel-1.14.1 分支）与 eigen 3.4 因归档下载被网络阻断，改为本地克隆后打包的 zip（`third_party/onnx-rel-1.14.1.zip`、`third_party/eigen-3.4.zip`），SHA1 已同步更新；
- `onnxruntime/onnxruntime/core/platform/posix/env.cc`：OpenHarmony musl 没有 `pthread_setaffinity_np`，该处以 `sched_setaffinity` 等价实现（带 `__OHOS__` 条件编译，不影响其他平台）；
- `sherpa-onnx/cmake/onnxruntime-linux-aarch64-static.cmake`：onnxruntime 下载 URL/HASH 改为指向本地 zip。

> 注意：`build-ohos.sh` 只构建并安装 `sherpa-onnx-c-api` 目标（本工程所需的 C API）。sherpa-onnx 自带的 `bin/sherpa-onnx` 命令行演示程序当前无法在 OHOS 上链接（其用例代码未适配），如需请自行处理。

### 3. 安装到工程 third_party 目录

`build-ohos.sh` 的安装产物位于 `third_party/sherpa-onnx/install/`，复制到应用 NDK 引用目录即可：

```
entry/src/main/cpp/third_party/sherpa-onnx/
├── include/sherpa-onnx/c-api/c-api.h
└── libs/arm64-v8a/libsherpa-onnx-c-api.a
```

`libsherpa-onnx-c-api.a` 为静态库，应用链接时还需同时链接 onnxruntime 的合并静态库（`onnxruntime/build-ohos/libonnxruntime.a`，或从 `onnxruntime-linux-aarch64-static_lib-1.17.1.zip` 解包），链接顺序：`libsherpa-onnx-c-api.a` 在前、`libonnxruntime.a` 在后，并追加 `-lc++`（见 `entry/src/main/cpp/CMakeLists.txt`）。

## NPU 推理环境搭建（RK3588）

目标：把 Paraformer 编码器经 RKNN 转换后跑在 RK3588 的 NPU 上，降低 CPU 占用与功耗。


### HAP 内 NPU 的线程模型要求

HAP 应用进程内首次加载 `librknnrt.so`（即首次 dlopen `libentry.so` 发生在 JS Worker 线程内）在部分 RK3588 板卡（如 Orange Pi 5B, OpenHarmony 6.1）上会触发系统 musl 动态链接器符号解析崩溃（WorkerThread `find_sym2` SIGSEGV，见 faultlogger）。

**解决方案**（已实现）：构建期链接 + 主线程预加载：

- `librknnrt.so` 采用构建期链接（DT_NEEDED），`EntryAbility` 在主线程预加载 `libentry.so`（连带拉起 `librknnrt.so`）；
- 之后 Worker 线程（`SubtitleWorker`）调用 `startEngine`/`feedAudio`/`stopEngine` 不再触发新的 dlopen，规避 musl 崩溃；
- CPU 后端不依赖 `librknnrt.so`，非 RK3588 设备上行为一致。

注意：应用沙箱内目录（filesDir）与 `/data/local/tmp` 的运行时 dlopen 会被 OHOS 安全策略静默拒绝（返回 null），因此运行时 dlopen 方案不可行，必须使用构建期链接。

### 1. x86 主机安装 rknn-toolkit2（模型转换用）

```bash
# 建议使用 conda 独立环境
conda create -n rknn python=3.10 -y && conda activate rknn
cd ~/smartsubtitle-work/rknn-toolkit2/rknn-toolkit2
pip install -r packages/requirements_cp310-2.1.0.txt
pip install packages/rknn_toolkit2-2.1.0+*-cp310-cp310-linux_x86_64.whl
```

### 2. 模型转换（ONNX → RKNN）

仓库内置转换脚本 `third_party/rknn/convert_paraformer_encoder.py`，支持 float 与 int8 量化：

```bash
pip3 install rknn-toolkit2==v2.1.0
python3 third_party/rknn/convert_paraformer_encoder.py \
    --onnx third_party/models/sherpa-onnx-streaming-paraformer-bilingual-zh-en/encoder.onnx \
    --output paraformer-encoder.rknn --frames 18 --feat-dim 560
```

RK3588 NPU 对动态 shape 支持有限，转换脚本做三步预处理：

1. **固定 shape**：流式编码器的动态 batch/长度固定为 `[1, 18, 560]`
   （18 帧 = 左右文缓存 8 帧 + 当前 10 帧，对应 600 ms 音频；特征 560 = 80 维
   fbank × 7 帧 LFR 堆叠）；
2. **speech_lengths 常量化**：把 `speech_lengths` 固化为 INT32 初始化器
   （值 = 帧数）并从图输入移除，使 `make_pad_mask` 的动态 `Range` 可被
   常量折叠（否则转换报 "Range need to be constant"）；
3. **onnxsim 常量折叠**：生成 `*.sim.onnx` 静态图后再转换。

> 主机 onnxruntime 需 ≥ 1.16 才能加载 opset 18 的 Cast(19) 节点。

#### int8 量化（推荐）

NPU 以 fp16 原生精度运行 float 模型，Paraformer 编码器的注意力在 fp16 下
会溢出（输出 inf）。实测需使用 int8 量化模型：

```bash
# 校准数据 = 板端运行时导出的真实特征 (每块 18×560 float32)
python3 third_party/rknn/convert_paraformer_encoder.py \
    --onnx ... --output paraformer-encoder-int8.rknn \
    --frames 18 --feat-dim 560 --dataset calib_data/calib.txt
```

校准数据生成方法：把 CLI 部署到板卡后，设置 `SSUB_NPU_DUMP_CALIB=1`
运行一次 `--wav` 识别，会自动把真实特征导出到 `/data/local/tmp/npu/calib/`
（最多 32 块），拉回主机后转成 `.npy` 并列成 `calib.txt` 即可。

### 3. NPU 推理管线（core/src/backends/npu_backend.cc）

NPU 后端与 sherpa-onnx 的流式 Paraformer 识别管线逐层对齐。2026-11-28 起默认走
**拼接路线**（NPU 浅层 + CPU 深层，见下节）：

```
16k int16 PCM → fbank(80) → LFR 7 帧堆叠(560) → CMVN(模型元数据) →
位置编码 → 左右文缓存(5+3 帧) → [1,18,560] →
  ① RKNN 前段 (NPU, 块 0–25, w8a8, paraformer-encoder-front.rknn) →
     块 25 残差 [1,18,512]（fp32 精确交接, 无量化边界）→
  ② ORT 尾部 (CPU, 块 26–49 + after_norm + 末端长度相关步骤,
     paraformer-encoder-tail.onnx, int8, 输入 mid + speech_lengths) →
     enc [1,18,512] →
外置 CIF (cif.onnx, CPU) → alphas → CIF 静音阈值搜索 → 声学嵌入 →
解码器 CTC (decoder.int8.onnx, CPU) → token id → 文本
```

- 模型目录同时存在 `paraformer-encoder-front.rknn` 与
  `paraformer-encoder-tail.onnx` 时自动进入拼接模式（`SSUB_NPU_DEBUG=1`
  可见 `npu: mode=split(front+tail)`）；缺失任一则回退全量
  `paraformer-encoder.rknn` 单模型（50 块全模型在 RK3588 上因数值不兼容
  文本乱码，见精度调研记录——生产环境应使用拼接路线）；
- 前段只有 1 个输出（无 alphas），拼接模式必须配 `cif.onnx` 外置计算
  alphas；
- 解码器 CTC 在 CPU（ORT + `decoder.int8.onnx`），CMVN/LFR/位置编码参数
  均从前段 RKNN 模型元数据读取；
- 解码器的长度输入为 **int32**（`enc_len`/`acoustic_embeds_len`），
  状态缓存 `in_cache_0..15` 形状 `[1,512,10]`，逐块传递。

### 4. RK3588 板端部署（OpenHarmony）

RKNN 运行时已内置在仓库 `third_party/rknn/`（`librknnrt.so`
取自 rknn-toolkit2 v2.1.0），构建时自动链接并打包进 HAP：

```bash
third_party/rknn/include/           # rknn_api.h 等
third_party/rknn/lib/arm64-v8a/librknnrt.so
entry/src/main/cpp/third_party/rknn/   # 构建时 entry 侧使用的副本
entry/libs/arm64-v8a/librknnrt.so      # 打包进 HAP 的运行时库
```

NPU 拼接路线模型 `paraformer-encoder-front.rknn`（前段, 26 块 w8a8,
~88MB）与 `paraformer-encoder-tail.onnx`（尾部, int8, ~74MB）置于
`third_party/models/sherpa-onnx-streaming-paraformer-bilingual-zh-en/`：
尾部与 `cif.onnx` 已入库；`*.rknn` 体积过大不入库（构建前需按第 2 节
完成 RKNN 转换后放入该目录），`build-hap.sh` 存在即拷贝到
`entry/src/main/resources/rawfile/models/` 并随 HAP 打包，应用启动后由
`copyModelsToSandbox` 自动拷贝到沙箱，无需手工部署。模型生成与切换
深度见 [NPU 拼接路线](#npu-拼接路线npu-浅层--cpu-深层) 一节。

独立 CLI 的模型文件部署到 RK3588 板端（OpenHarmony）：

```bash
hdc shell mkdir -p /data/local/tmp/smartsubtitle/models
M=third_party/models/sherpa-onnx-streaming-paraformer-bilingual-zh-en
hdc file send $M/paraformer-encoder-front.rknn /data/local/tmp/smartsubtitle/models/
hdc file send $M/paraformer-encoder-tail.onnx /data/local/tmp/smartsubtitle/models/
hdc file send $M/cif.onnx /data/local/tmp/smartsubtitle/models/
# Silero VAD 与 tokens.txt 与 CPU 后端共用
hdc file send ~/smartsubtitle-work/silero_vad.onnx /data/local/tmp/smartsubtitle/models/
```

> 注：`librknnrt.so` 由 NPU 后端在运行时自动加载；CPU 后端不依赖它，
> 在非 RK3588 设备上同样可以正常安装运行。

工程内运行时头文件与库的目录约定：

```
entry/src/main/cpp/third_party/rknpu/
├── include/rknn_api.h
└── libs/arm64-v8a/librknnrt.so
```

> NPU 后端初始化时通过 `rknn_set_core_mask` 绑定到 NPU 核 0（RK3588 三核 NPU，流式编码器单核即可，其余核留给相机/渲染等场景）。若需多路并发字幕，可在 `npu_backend.cc` 中扩展多实例并分核绑定。

## NPU 精度调研记录（RK3588）

2026-11-27 修复三处管线 bug（见常见问题第 9 条）后，CPU 后端上板验证通过（端到端输出
完整双语文本），但 NPU int8 编码器仍输出乱码。2026-11-28 起进行了系统性调研，
过程与证据链如下，最终定位根因。

### 调研过程与证据链

**(1) 输入依赖验证**（排除"固定输出"故障假设）
向 float RKNN 编码器喂两种不同输入（全零特征 vs 真实特征），板卡输出随之变化——
NPU 在真实执行计算图，问题在数值保真度，而非输出固定模式。

**(2) 深度二分**（定位发散深度）
用 `tools/make_trunc_model.py` 生成不同块数的截断编码器（目标 = 各块残差 Add 输出
张量），转 int8 RKNN 后上板与主机 ORT 同深度输出逐帧对照（16 块音频 × 18 帧）：

| 模型深度 | 逐帧 cos（板卡 vs ORT） | 幅值比 |
|---|---|---|
| 2 块 | 0.9947–0.9980 | 0.996–1.016（干净） |
| 26 块 | 0.945–0.968 | 0.81–0.92（轻度） |
| 32 块 | 0.796–0.979 | 0.65–0.87（中度） |
| 39 块 | 0.16–0.99 | 0.6–12×（混乱） |
| 50 块（全模型） | ~0.06 | ±127 饱和 |

误差随深度加速累积、约 32 块后急剧发散——**不是单个坏块，而是残差流的数值
不稳定性随深度放大**（softmax/深度放大效应）。

**(3) 902 层 fp16 激活混合量化**（排除激活量化假设）
用两步混合量化流程（`hybrid_quantization_step1` → 编辑 `.quantization.cfg` →
`step2`）把主路径 902 个 int8 激活张量（除 CIF 分支与 SDPA 内部临时量）全部设为
float16（权重仍 int8，模型 311MB）：板卡输出仍为 18 帧全部 ±127 饱和（每 chunk
9216 个值仅 2 个唯一值，即 int8 反量化的 ±max）。**"激活 int8 量化误差"被排除
为主因**——激活 fp16（激活量化误差为零）依然崩溃。

**(4) int16（`w16a16i_dfp`，toolkit 2.5.0）**（int16 路径被拒）
toolkit 2.5.0 支持 `quantized_dtype='w16a16i_dfp'`（int16 权重 + int16 激活）。
标定阶段即被拒绝：
`The 'min/max' of '/encoder/encoders/encoders.27/Add_1_output_0-rs' is too large for 'w16a16i_dfp'`
——**模型第 27 块残差流的动态范围超出 int16 表示能力**（该检查基于 float 标定
数据，是模型固有属性，与板卡/NPU 无关）。

**(5) 纯 float（toolkit 2.3.2 与 2.5.0）**（fp16 溢出）
`do_quantization=False` 构建：RK3588 NPU 无 fp32 执行路径，构建日志显示所有张量
`type is set to float16 by default`——"float 模型"实为 fp16。板卡输出全 NaN
（两块板、toolkit 2.3.2 与 2.5.0 均复现）。**fp16 在深层块同样溢出**。

**(6) mmse 标定算法**（非主因，且不可行）
v2.3.2 的 mmse 标定在本模型上病态慢（4 小时仅完成 28% 层组的 73%），且实验 (3)
已证明激活量化误差清零也崩溃，标定算法不是主因。

**(7) 跨板验证**（排除板卡/驱动个体差异）
同一 int8 全模型在两块 RK3588 板（NPU 驱动均为 v0.9.8）上以相同模式失败
（饱和帧位置随输入内容变化、乱码文本一致）——非特定固件/驱动问题。

### 根因结论

**50 块流式 Paraformer 编码器的激活（残差流 + 注意力/FFN 中间量）动态范围超出
RK3588 NPU 任一支持数值格式（int8 / int16 / fp16）的表示能力：**

- int8：深度依赖发散（证据 (2)）；
- int16：第 27 块残差 min/max 超出表示范围，toolkit 拒绝构建（证据 (4)）；
- fp16：深层块 NaN 溢出（证据 (5)）。

这是**模型架构 ↔ 硬件的数值不兼容**，无法通过标定算法、混合量化、toolkit 版本
或喂数方式修复。架构背景：流式 Paraformer 为 pre-norm 结构，残差流直到最终
`after_norm` 才归一化，后段块残差逐元素幅值合法增长到 O(10²–10³)，远超定点
与 fp16 的动态范围。

### 当前交付状态

- **HAP 默认 CPU 后端**：板卡端到端验证通过（环境检查按钮识别预制 0.wav，输出
  完整双语文本"昨天是monday today is 礼拜二(零八二) the day after tomorrow 是
  星期三"），任意 aarch64 设备均可正确运行；
- **NPU 拼接路线已交付**（2026-11-28）：26 块前段（NPU w8a8）+ 24 块尾部
  （CPU ORT int8）+ 外置 CIF + 解码器，板卡 CLI 与 HAP 环境检查验证通过，
  文本质量与 CPU int8 路径同级（详见 [NPU 拼接路线](#npu-拼接路线npu-浅层--cpu-深层)）；
- 50 块全模型 NPU 路线保留为代码回退（front+tail 缺失时自动使用
  `paraformer-encoder.rknn`），因上述数值不兼容文本乱码，HAP 不再打包
  全量模型。

### 可行替代（后续工作）

1. **量化感知训练（QAT）**：~~可行性评估待做~~ **已投入并完成实证**
   （2026-11-30，完整记录见 [docs/qat.md](docs/qat.md)）：PyTorch QAT
   （精确权重恢复 + 31k 双语数据 + 2×A40 1300 步，val loss 4.188）与
   QDQ ONNX 导出（逐级位级一致）均成功；但 QDQ-ONNX → w8a8 RKNN 转换
   **五条路径全部被 RKNN 2.5.0 工具链封死**（ONNX 直转 = Rockchip
   issue #144 的 cal_bias fp16 bug；hybrid cfg 注入 296 条全锁；
   per-channel no-op；auto_hybrid 深层 fp16 溢出 NaN；onnx2tf→TFLite
   产物为 float 权重），板卡实测亦确认"QAT 权重 + PTQ 参数"失配会退化
   为重复循环。交付维持拼接路线；复活条件：Rockchip 修复 issue #144，
   或以 PyTorch FX 接口重做 QAT（docs/qat.md §9.4）；
2. **动态范围更小的模型**：更浅的编码器（如 6–12 块 conformer 流式 ASR）可直接
   复用现有 NPU 管线（仅需替换模型转换）；
3. **更新工具链/硬件**：后续 RKNN 版本若支持更大数值范围或逐层混合 int16，可
   用 `tools/rknn_experiment.py --dtype` 复测；
4. ~~**NPU 浅块 + CPU 深块混合切分**~~ → **已实现**，见
   [NPU 拼接路线](#npu-拼接路线npu-浅层--cpu-深层)（2026-11-28 交付，
   板卡验证通过）。

### 调研工具（tools/）

| 工具 | 用途 |
|---|---|
| `tools/rknn_experiment.py` | RKNN A/B 转换：`--no-hybrid` / `--no-flash` / `--algo normal/mmse/kld` / `--dtype w8a8/w8a16/w16a16i_dfp/w4a16` / `--float` / `--onnx` |
| `tools/make_trunc_model.py` | 生成 N 块截断编码器（目标张量为任意残差节点输出）+ ORT 自洽校验 |
| `tools/hybrid_fp16.py` | 两步混合量化（step1 → 幂等 cfg 编辑 → step2，支持 .model/.data 复用） |
| `tools/hybrid_bigset.py` | 大批量 fp16 混合（自动剔除 CIF/SDPA 内部临时量） |
| `tools/gen_calib.py` | 由真实音频生成流式编码器校准特征集（`calib_clean/`，606 样本） |
| `tools/make_tail_model.py` | 从编码器截取"尾部"子图（块 N 之后的后缀图；默认源 encoder.int8.onnx；输入固定 `mid`+`speech_lengths`，输出 `enc`）+ ORT 全图一致性自校验——拼接路线用 |
| `tools/export_cif_subgraph.py` | 从 encoder.onnx 提取 CIF 分支为独立 `cif.onnx`（输入 enc+speech_lengths，输出 alphas，与内置 alphas 逐位一致） |

## NPU 拼接路线（NPU 浅层 + CPU 深层）

2026-11-28 交付。基于深度二分证据（26 块干净、32 块后发散，见上节），把 50 块
编码器在块 25 残差处一分为二：

```
[1,18,560] ──► RKNN 前段 (块 0–25, w8a8, NPU) ──fp32──► ORT 尾部 (块 26–49, int8, CPU)
                                                             │
                                                  enc [1,18,512]
                                                             │
                              cif.onnx (CPU) → alphas → CIF 阈值 → 解码器 int8 (CPU) → 文本
```

**为什么有效**：前 26 块内残差流动态范围尚在 w8a8 表示能力内（逐帧 cos
0.945–0.968 vs ORT，轻度）；尾部 int8 与 CPU 路径已验证的
`encoder.int8.onnx` 同源，同一输入下与全模型输出位精确一致（主机 ORT
校验 `tail(front) == full`，max|diff| = 0.0）。交接点是精确 fp32 张量
（无量化边界），端到端误差由前段 NPU int8 误差主导——与 CPU int8 全量路径
属同一误差类，文本质量同级。

**模型文件**（`third_party/models/sherpa-onnx-streaming-paraformer-bilingual-zh-en/`）：

| 文件 | 生成方法 | 体积 | 入库 |
|---|---|---|---|
| `paraformer-encoder-front.rknn` | `make_trunc_model.py`（26 块，目标 `/encoder/encoders/encoders.24/Add_1_output_0`）→ `rknn_experiment.py` w8a8 转换 | ~88MB | 否（*.rknn gitignore） |
| `paraformer-encoder-tail.onnx` | `make_tail_model.py`（从 encoder.int8.onnx 截取后缀图；输入 `mid`[1,18,512] + `speech_lengths`[1] int32，输出 `enc`） | ~74MB | 是 |
| `cif.onnx` | `export_cif_subgraph.py`（缺省时 `build-hap.sh` 现场生成） | ~3MB | 是 |

**板卡验证**（2026-11-28，0.wav，`smartsubtitle_cli --backend npu`，
`npu: mode=split(front+tail)`）：输出"昨天是monday today 礼拜二对after
tomorrow 是星期三"，对照 CPU int8 全量路径"昨天是monday today is 零八二the
day after tomorrow 是星期三"（正确文本：昨天是monday today is 礼拜二 the day
after tomorrow 是星期三）——两者同为 int8 级词级误差，拼接路线反而正确识别
"礼拜二"（CPU int8 误为"零八二"）。结论：**26 块深度成立，无需回退更浅切点**。

**C++ 实现**（`core/src/backends/npu_backend.cc`）：

- 自动检测：模型目录同时存在 front+tail → 拼接模式；否则回退全量
  `paraformer-encoder.rknn`；
- 拼接模式要求 `cif.onnx`（前段无 alphas 输出）；
- 每块执行：RKNN 前段 → fp32 交接 → ORT 尾部（喂 `mid` +
  `speech_lengths`=18）→ 外置 CIF → 解码器；
- **坑（已踩过）**：CLI 静态链接的 ORT 在 aarch64 板端，
  `OrtGetInputNameAllocated` C API 为坏调用——Session 构造成功后调用即跳未映射
  地址（SEGV_MAPERR，进程退出码 139）；同一模型走硬编码输入名的外置 CIF
  路径不受影响。故 NPU 后端全部输入名硬编码，尾部输入名由
  `make_tail_model.py` 固定为 `mid` / `speech_lengths`；请勿使用
  `Get*NameAllocated` API。

**切点切换**：若文本退化需回退更浅切点（如 12 块），用 `make_trunc_model.py`
（目标 `/encoder/encoders/encoders.11/Add_1_output_0`）重生成前段并
`rknn_experiment.py` 转 `.rknn`，再用 `make_tail_model.py` 同目标张量重生成
尾部——C++ 侧零改动（输入名与形状由约定固定）。

**HAP 打包**：front + tail 替换原 171MB 全量 `paraformer-encoder.rknn`
（HAP 体积 437MB → 412MB）；`build-hap.sh` 从 `third_party/models/` 自动
拷贝（front.rknn 缺失时跳过并提示按第 2 节转换），
`copyModelsToSandbox`（`entry/src/main/ets/pages/Index.ets`）负责沙箱拷贝。

## 独立二进制构建与运行

`core/` 目录不依赖 OpenHarmony，可编译出独立可执行文件 `smartsubtitle_cli`，用于在任何 aarch64 Linux/OpenHarmony 系统（包括 RK3588 开发板的终端）上直接验证识别管线。

### 1. 构建（使用 OpenHarmony clang）

```bash
cd SmartSubtitle/core
export OHOS_LLVM=~/tools/openharmony/Sdk/18/native/llvm/bin
export PATH=$OHOS_LLVM:$PATH
export SHERPA_ONNX_ROOT=~/smartsubtitle-work/sherpa-onnx-ohos-aarch64   # CPU 后端
# export RKNPU_ROOT=~/smartsubtitle-work/rknn-toolkit2/rknn-toolkit2/runtime/Linux  # NPU 后端

mkdir -p build && cd build
cmake -DCMAKE_TOOLCHAIN_FILE=../toolchain.cmake \    # 与 CPU 章节相同的 clang 工具链文件
      -DCMAKE_BUILD_TYPE=Release ..
make -j$(nproc)
# 产物：libsubtitle_core.a 与 smartsubtitle_cli
```

### 2. 运行

```bash
# 从 WAV 文件识别（16 kHz/16bit/单声道）
./smartsubtitle_cli --backend cpu --model-dir /data/local/tmp/smartsubtitle/models --wav test.wav

# 从管道读取原始 PCM
arecord -D hw:0,0 -f S16_LE -r 16000 -c 1 | ./smartsubtitle_cli --backend cpu \
    --model-dir /data/local/tmp/smartsubtitle/models --stdin

# RK3588 上使用 NPU 后端 + 板载麦克风（需 ALSA）
./smartsubtitle_cli --backend npu --model-dir /data/local/tmp/smartsubtitle/models --mic
```

输出格式：每行一个结果，`PARTIAL <text>` 为实时部分结果，`FINAL <text>` 为断句后的最终结果。

## OpenHarmony 应用构建

1. 用 DevEco Studio 打开本仓库根目录，或在工程根目录命令行构建：

```bash
# 依赖：hvigor + SDK 18；第三方运行时已按上文放入 entry/src/main/cpp/third_party/
hvigorw assembleHap --mode module -p module=entry -p buildMode=release
```

2. 产物位于 `entry/build/default/outputs/default/entry-default-signed.hap`（需在 `build-profile.json5` 中配置签名 material）。
3. 安装并运行：

```bash
hdc install entry-default-signed.hap
hdc shell aa start -a EntryAbility -b com.ohos.smartsubtitle
```

## 应用实现说明

| 路径 | 职责 |
|---|---|
| `core/include/subtitle/asr_backend.h` | 后端统一接口与结果模型（partial/final） |
| `core/src/backends/cpu_backend.cc` | CPU 后端：默认手动管线（与 NPU 后端同一条特征/解码路径：ManualFbank + ORT int8 编码器）；`SSUB_CPU_REF_PIPELINE=1` 切回 sherpa C API 参考管线（OnlineRecognizer + 端点检测 + VAD 门控） |
| `core/src/backends/npu_backend.cc` | NPU 后端：RKNN 编码器推理 + CPU 贪心 CTC 解码 |
| `core/cli/main.cc` | 独立 CLI：WAV/stdin/ALSA 麦克风三种输入 |
| `entry/src/main/cpp/napi_init.cpp` | NAPI 桥接 + 线程安全回调（`napi_threadsafe_function`） |
| `entry/src/main/ets/workers/SubtitleWorker.ets` | Worker 线程：承载耗时的引擎初始化与推理，结果经 `postMessage` 回传 |
| `entry/src/main/ets/pages/Index.ets` | UI：麦克风采集（`@ohos.multimedia.audio` AudioCapturer）、模型预置复制、字幕滚动渲染、识别配置摘要（只读） |
| `entry/src/main/ets/pages/Settings.ets` | 设置页：外观主题（深色/浅色）、推理后端（CPU/NPU）、字幕语言 |
| `entry/src/main/ets/common/Settings.ets` | 设置持久化：Preferences（`ss_settings`）+ AppStorage 跨页联动 |
| `entry/src/main/module.json5` | 权限声明：`MICROPHONE`、`INTERNET` |

模型预置与加载：模型文件（`encoder.int8.onnx` / `decoder.int8.onnx` / `tokens.txt` / `silero_vad.onnx`）打包在 HAP 的
`resources/rawfile/models/` 下（`build-hap.sh` 自动从 `third_party/models/` 复制）；应用启动时经
`resourceManager.getRawFileContentSync` 复制到沙箱 `filesDir/models/`（已存在且大小一致则跳过），
再由 Worker 线程按路径加载，避免阻塞 UI 线程。

线程模型：UI 线程仅负责采集与渲染；Worker（`worker.ThreadWorker`）内完成 `startEngine`
（ONNX Runtime 初始化）与 `feedAudio` 推理喂入；识别结果经 `napi_threadsafe_function` 回调
Worker，再 `postMessage` 到 UI 线程。采集回调中的 ArrayBuffer 属于外部内存，需先 `slice(0)`
拷贝再发送（Worker 序列化不支持直接克隆）。

解码方式：CPU 后端使用 `greedy_search`（当前 sherpa-onnx v1.10.30 构建仅支持贪心解码，
`modified_beam_search` 会触发 "Unsupported decoding method" 并 abort）。

双语说明：流式 Paraformer 中英双语模型可同时识别中文与 English，无需语言切换；设置页中"字幕语言"显示固定的"中文 + English"。

应用设置与主题：右上角菜单进入设置页，可配置外观主题（深色/浅色）、推理后端（CPU/NPU，识别进行中不可切换）与字幕语言；设置经 Preferences（`ss_settings`）持久化，跨页面经 AppStorage 联动。主题配色定义于 `resources/base/element/color.json`（浅色）与 `resources/dark/element/color.json`（深色）双份资源，应用级配色模式经 `ApplicationContext.setColorMode`（API 18+）应用，与系统深色模式无关。

实时管线时序：

```
AudioCapturer(16k/16bit/单声道)
  → readData 回调 → feedAudio(ArrayBuffer) → NAPI → PcmRing 缓冲
  → 解码线程：VAD 门控 → 流式识别 → partial/final
  → napi_threadsafe_function → ArkTS onSubtitle → 字幕 UI（partial 灰色、final 白色）
```

结果输出策略：默认手动管线以滚动 partial 输出完整累计文本（不做规则断句，整句随音频推进逐步补全）；参考管线（`SSUB_CPU_REF_PIPELINE=1`）使用 sherpa-onnx 规则断句——句尾静音 ≥ 0.8 s 立即断句；起始静音场景放宽至 2.4 s；单句超过 20 s 强制断句（`OnlineRecognizerEndpointConfig`）。

## 常见问题

1. **`startEngine` 返回 false**：先用 `getLastError()` 查看原因。最常见是模型目录不对或文件名不匹配（必须包含 `paraformer-streaming-zh-en.int8.onnx` / `tokens.txt`）。
2. **工程编译通过但未链接 sherpa-onnx/RKNN**：说明 `third_party/` 下对应运行时未放置，CPU/NPU 后端此时为 stub，只有 NAPI 与 UI 可用。按上文目录约定补齐即可。
3. **NPU 后端 `rknn_run failed`**：确认 `.rknn` 模型转换时 `target_platform='rk3588'`，且板端 `librknnrt.so` 版本 ≥ 转换用 toolkit 版本。
4. **延迟偏高**：CPU 后端可将 `num_threads` 调至 4–6；确认使用的是 int8 量化模型；RK3588 上优先切换 NPU 后端。
5. **识别结果全为空**：检查采样率是否为 16 kHz、声道是否为单声道；VAD 门控在持续静音时会主动丢弃音频，属于预期行为。
6. **NPU float 编码器输出损坏（alphas 恒定 0.357、enc 含 inf）**：rknn-toolkit2 v2.1.0 转出的 float 编码器在 RK3588 NPU 上不可用（48 帧与 18 帧转换均复现），HAP 内请使用 int8 量化版本。另注意 int8 版 RKNN 输出的 alphas 总和较 ORT 参考系统性偏大（约 6 倍，rknn_alpha_sum≈7.9 vs ort≈1.2），该缩放偏差是 NPU 识别文本重复乱码的疑似主因。2026-11-28 定论：该偏差是深度块
数值发散（残差流动态范围超出 NPU 数值格式表示能力）的下游表现，见「NPU 精度
调研记录」章节。（2026-11-27 复核：修复第 9 条三个管线 bug 后，在**正确输入**下 float 版仍 alphas 恒 0.357 + enc 含 inf，int8 版仍乱码——此前 alphas 对比数据多在损坏输入上取得，结论需按干净输入重新评估，见第 9 条。）
7. **rknn-toolkit2 v2.3.2 定向量化实验**：`config(custom_quantize_layers)` 在 v2.3.2 已移除；改用混合量化两步流程（`hybrid_quantization_step1` + 编辑 .quantization.cfg + `step2`）时，step2 对 ONNX 来源的 .model 文件反序列化失败（`_pickle.UnpacklingError`，疑似 v2.3.2 兼容问题），且 cfg 中仅 Sigmoid 层名可匹配到 alpha 分支。v2.3.2 + 新校准数据的 normal int8 重转后 alphas 仍散乱（块内总和 1.9-3.2 vs ORT 参考 ~1.2），文本仍为乱码。另实测 hardware_npu2 的 runtime/ohos/librknnrt.so.2.4.1 与当前部署库 md5 相同（65d7ffa），Linux aarch64 变体为 glibc 链接、OHOS musl 环境不可用。alpha 分支持换保真度问题仍待解决，转换脚本已支持 `--hybrid`/`--float-layers`/`--algorithm` 参数供后续版本验证。
8. **rknn-toolkit2 v2.3.2 + mmse 量化实测无改善**：使用 v2.3.2 的 mmse 算法重转 int8 模型，其 alphas 逐帧输出与 v2.1.0 mmse 版完全一致（识别文本仍为 `</s></s></s>` 特殊 token），说明 alpha 分支的量化保真度问题与 toolkit 版本无关，需从转换图结构（如 CIF 门控归一化、混合精度量化）方向继续攻关。
9. **2026-11-27 根因排查：三处管线 bug 修复（此前板卡 CLI 结果全部无效）**：板卡 CLI 长期"乱码/无文本"由三个叠加 bug 造成——
    (a) CLI `LoadWav` 用 `istreambuf_iterator<char>` 把数据块**逐字节**值扩展为 int16 样本（样本数翻倍、值域 0..255），板卡 CLI 实际喂入的是字节级垃圾而非音频（dump 实测：缓冲 347300 样本 = 数据块字节数 321700 + 尾部静音 25600，首样本序列与 wav 数据块 LE 字节逐一吻合）；
    (b) `npu_backend.cc` 的 `ApplyCMVN` 用 `(x + neg_mean)`，而 funasr 导出的 `neg_mean` 按"待减均值"约定，正确公式为 `(x - neg_mean) * inv_stddev`（与 vendored 参考 `online-recognizer-paraformer-impl.h` 一致）；
    (c) 位置编码顺序：CMVN/位置编码应**只作用于 10 个新增 LFR 帧**，再前缀 8 帧左右文缓存（缓存帧沿用上一块的归一化结果，匹配参考 `DecodeStream` 装配顺序）；先对整窗 18 帧处理再截断会使特征整体偏移。
    修复后上板验证：CLI 默认 CPU（手动管线）与 HAP 环境检查均输出完整文本"昨天是monday today is 礼拜二(零八二) the day after tomorrow 是星期三"，与主机 numpy 参考管线（`tools/host_ref2.py`）逐块一致；主机上 int8 与 float 的 ORT 编码器在相同特征下 alpha 几乎相同，int8 编码器文件本身无精度问题。
    NPU 在干净输入下复核：int8 RKNN 仍乱码、float RKNN 仍 alphas 恒 0.357 + enc 含 inf（第 6 条），NPU 编码器问题与输入无关、仍在转换图/运行期方向攻关。
    2026-11-28 调研完结：根因确认为 RK3588 NPU 数值范围（int8/int16/fp16）不足以承载该 50 块模型激活，完整证据链见「NPU 精度调研记录」章节；交付以 CPU 后端为主路径。
    新增诊断工具：`tools/host_ref2.py`（与参考逐行一致的 numpy 管线，可输出逐块 alpha/文本）、`tools/host_ref_int8.py`（同特征 float/int8 ORT 编码器对照）、`tools/dump_feats.py`（导出主机特征块供与板卡 dump 对比）；`SSUB_NPU_DUMP_RAW=1` 现同时导出板卡 fbank 收到的全部 PCM（`pcm_all.bin`）用于输入级核对。

## 许可

Apache-2.0。第三方组件许可见其上游仓库（sherpa-onnx: Apache-2.0，Silero VAD: MIT，rknn-toolkit2: Apache-2.0 / BSD-3）。

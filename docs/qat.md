# QAT 路线详细步骤（NPU w8a8 精度问题）

> 目标：让 50 块全编码器在 RK3588 NPU 上以 w8a8 直跑且精度可用，摆脱
> "NPU 浅层 + CPU 深层" 拼接路线。方法：量化感知训练（QAT）——在 PyTorch
> 训练循环中插入 int8 伪量化节点，让网络学会在量化误差下工作，把残差流
> 动态范围压进 int8 安全区。
>
> **进度（2026-11-30，收尾）**：权重精确恢复 ✅ → 部署 regime 实证 ✅ →
> 训练管线部署一致性验收 ✅（`qat/verify_deploy_match.py`，负对照标定）→
> 双语数据（train 31,218 / val 3,037）✅ → 2×A40 QAT 训练 1300 步
> ✅（val loss 4.188 / acc 0.1162）→ QDQ ONNX 导出 + 图管线
> （逐级位级一致）✅ → **w8a8 RKNN 转换：五条路径全部实证封死（见 §9.2）** →
> 板卡三组对照 ✅（见 §9.3）。结论：QAT 训练与导出成功；全 NPU w8a8
> 受 RKNN 2.5.0 工具链限制，交付采用已验证的拼接路线（§9.4）。

## 0. 可行性定论（已实证）

QAT 路线的可行性已**实验验证**（非仅理论论证）。决定性证据：

| 项 | 结果 |
|---|---|
| 精确权重恢复 | encoder 652/652 + CIF 4/4，`load_state_dict(strict=True)` 通过 |
| 前向一致性（encoder） | PyTorch vs ONNX **cos = 1.0000000000**，max\|diff\| = 2.4e-06 |
| 前向一致性（CIF alphas） | **cos = 1.0000000000**，max\|diff\| = 1.8e-07 |
| 权重来源 | `encoder.onnx` 内 656 个 initializer 可 100% 映射回 PyTorch state_dict |

**结论**：部署模型的**精确权重**可在 FunASR PyTorch 中完整重建，且重建模型
前向与 ONNX 位级一致。因此 QAT 可直接从"设备上正在跑的那个模型"出发
（无能力差、无需任何张量重初始化），插入伪量化后微调。这比旧方案
"公开基座 model.pt 起步 + decoder 重初始化"更优，且后者前提有误（见 §2）。

验证脚本：`smartsubtitle-qat/scripts/recover_parity_test.py`（可复跑）。

## 1. 为什么需要 QAT（背景）

- 直接对 fp32 `encoder.onnx` 做 w8a8 RKNN 转换后，NPU 精度不可用
  （见 README"NPU 精度问题排查"章节）：残差流激活 max 达 O(10²–10³)，
  int8 对称量化的步长过大，深层噪声累积导致识别崩坏。
- 常规 PTQ（训练后量化）只能改量化参数（scale/offset），无法改变网络
  激活的分布形状；QAT 通过反向传播调整权重，使激活分布本身变"量化友好"，
  网络学会在量化误差下工作。
- RKNN toolkit 2.5.0 未提供 `qat()` API（方法列表已确认），故采用
  **PyTorch QAT**：用 FunASR 的模型类 + 从 ONNX 恢复的精确权重 + 伪量化节点训练。

## 2. 模型谱系与权重来源

我们交付模型的训练配置（`csukuangfj/streaming-paraformer-zh` 仓库
config.yaml，与本项目模型逐项一致）：

| 项 | 值 |
|---|---|
| model | FunASR `paraformer_online`（当前分支注册名 `ParaformerStreaming`） |
| encoder | `sanm_chunk_opt` / `SANMEncoderChunkOpt`，**50 blocks × 512 dim × 2048 FFN**，heads 4，kernel 11，chunk_size [20] stride [10] pad_left [5] |
| decoder | `paraformer_decoder_sanm` / `ParaformerSANMDecoder`，16 blocks |
| predictor | `cif_predictor_v2` / `CifPredictorV2`，idim 512，threshold 1.0 |
| frontend | 80-mel fbank（25ms/10ms）+ LFR(7,6) → 560 维 + am.mvn |
| 词表 | 中英混合（中文单字 + 英文 `and@@` 式子词），即本项目 `tokens.txt` |

**权重来源（修正后的定论）**：

- 原始 PyTorch 权重未公开（私有 /nfs 训练，`init_param` 指向
  `/nfs/init_model/paraformer_9k_bigmodel.pth`）。
- 公开基座 `iic/speech_paraformer-large_asr_nat-zh-cn-16k-common-vocab8404-online`
  （model.pt 880,716,041 B，fp32）与交付模型**架构逐项相同、词表完全一致
  （8404/8404，0 差异）**，但其 encoder 权重与交付模型是**微调级别差异**
  （相对 L2 差 p50≈4%，max≈21%）——它是交付模型的**祖先版本**，不是精确权重。
- **精确权重就在 `encoder.onnx` 里**：656 个 initializer 全部可映射回
  PyTorch state_dict——452 个直接按名（`encoder.model.*` 前缀去掉即
  state_dict key：bias/norm/fsmn 等）+ 200 个 Linear 权重经 `onnx::MatMul_*`
  转置常量（节点名含模块路径，如
  `/encoder/encoders/encoders.0/self_attn/linear_out/MatMul`）+ 4 个 CIF
  （`predictor.*` + `/cif_output/MatMul`）。已验证 `strict=True` 加载、cos=1.0 前向。

因此 QAT 使用**从 ONNX 恢复的精确权重**起步（而非基座 model.pt）：

- 无能力差：直接从设备上的精确模型出发，QAT 只加"量化鲁棒性"，不重学生成模型。
- 无需任何张量重初始化：词表 8404/8404 完全一致。旧文档"词表 8404→8599、
  decoder.embed/out 重初始化"的判断**不成立**（两者词表均为 8404 且逐条相同）。
- 基座 model.pt 不再需要（它曾是"拿不到精确权重"时的退路，现已可恢复精确权重）。

工作目录：`/home/data/minjie.yu/smartsubtitle-qat/`

```
├── modelscope/paraformer-large-online/   # 基座权重（仅参考，QAT 不再使用）
├── FunASR/                               # FunASR 源码（模型类 / 训练工具）
├── csukuangfj/                           # add-model-metadata.py 等导出辅助
├── data/                                 # 音频语料 + 提取出的特征窗口
├── scripts/                              # recover_parity_test.py 等验证脚本
└── qat/
    ├── prepare_feats.py                  # 音频 → 18×560 特征窗口（复用 gen_calib 管线）
    ├── qat_train.py                      # QAT 训练（DDP + 伪量化 + 范围探针 + 蒸馏）
    └── qat_run/                          # 训练输出（checkpoint / log）
```

## 3. 部署前向（关键发现，QAT 必须复现）

部署前向**不是**训练时"带内部 PE 的分块流式前向"，而是：

**CPU 特征管线**（`core/src/backends/manual_fbank.h` + `npu_backend.cc`，板端真相；
`/tmp/port_test.py` 逐字移植其数学并复现板端 CPU int8 文本）：

```
16k 单声道 PCM
  → fbank：400/160 样本，NFFT 512，80-mel（20Hz..Nyquist），
     DC 去除，预加重 0.97，povey^0.85 窗
     ⚠ 预加重是 2-tap 非递归滤波（C++ L84-87 降序 in-place：
       pe[k] = fr[k] - 0.97·fr[k-1]，首样本保持），不是标准递归预加重
  → LFR(7,6) → 560 维
  → CMVN：(v - neg_mean) * inv_stddev，整帧 560 维向量
     （neg_mean/inv_stddev 取 encoder.onnx metadata，560 维 = 80 维重复 7 次；
       C++ 模型类加载时已把 inv_stddev 预乘 √512）
  → 加性正弦 PE（只施加在 10 个新帧上，8 帧上下文缓存不重复叠加）：
     kScale = -0.03301197265941284（= -log(10000)/279），
     pos = t + 1 + t_offset（t_offset = 窗口首个新帧的绝对 LFR 帧号，全局位置），
     前 280 维 sin(pos·e^(d·kScale)) 后 280 维 cos
  → 18 帧窗口：前置 8 帧 feat_cache（已含其作为新帧时的 CMVN/PE）+ 10 新帧
```

**NPU 编码器**（`encoder.onnx`，每次调用无状态）：

- 输入 `(B, 18, 560)`——特征**已含特征级 PE + 上下文**。
- **无内部 PE**：导出封装 `SANMEncoderExport` 把 `pe_online`
  （`StreamSinusoidalPositionEncoder`）置 `None`——模型内部位置编码被去掉，
  因为位置信息已经在特征里（§3 的特征级 PE）。
- **无 √512 缩放**：`online=True` 时跳过 `speech *= output_size**0.5`。
- 18 帧整块**全注意力**（无 chunk mask），50 块 SANM。
- 输出 `enc (B, 18, 512)`。

**CIF**：alphas 改用 CPU 侧 `cif.onnx` 计算（板端 NPU 直出的 alphas 系统性
偏高 1.3~5.3 倍、乱码），NPU 编码器的 alphas 输出被忽略。故 **NPU 只消费
encoder 的 enc 输出，QAT 作用域 = encoder（50 块）**；CIF 留 CPU 保持 fp32，不进 QAT。

已验证（两级）：

1. FunASR `SANMEncoderExport.forward(online=True)` vs `encoder.onnx`
   ONNXRuntime：enc/alphas **cos=1.0**，max|diff| 2.4e-6（权重级一致）。
2. **训练管线部署一致性验收**（`qat/verify_deploy_match.py`，0.wav，T=167）：

   | 设置 | rel-Frobenius vs 交付 ONNX |
   |---|---|
   | `DeployFrontend` + 部署一致 torch forward（基线） | **6.8e-05**（fp32 torch/ORT GEMM 内核差） |
   | CMVN 符号翻转 (v+neg) | 6.3e-01 |
   | 去掉 PE | 1.9e-01 |
   | 原 FunASR WavFrontend regime（hamming/dither/am.mvn/图内 scale+PE） | 1.2e+00 |

   负对照高出基线 100~17000×，证明该验收有判别力；训练前向与部署编码器
   已对齐。fbank 另与板端 dump 对照 max|diff| 7.5e-4（float32 FFT 精度级）。

**对 QAT 的含义**（已实现，见 §10 训练命令）：`qat_train.py` 提供
`DeployFrontend`（上述 C++ 前端的 Torch 逐字移植）+ `apply_deploy_patches`
（encoder.forward = 50 块直跑，无 ×√512、无内部 PE、无 chunk 切分；
`overlap_chunk_cls` 换 no-op shim 使 model.forward/loss 走非 chunk 分支）。
训练做整条语句前向（T 最长 ~1250 帧），与部署同一注意力形态（给定窗口内
全注意力、仅 pad mask）——唯一差别是窗口长度（部署 18 帧 / 训练全序列），
由 SANM 相对位置偏置 + 2 epoch 微调吸收。

## 4. 环境

- 主机：2× NVIDIA A40 48GB（CUDA 12.1，driver 535.x）
- venv：`/home/data/minjie.yu/smartsubtitle-qat/venv`（python 3.10，**已装好并验证**：
  `torch 2.4.0+cu121 cuda=2`、`funasr`、`modelscope`、`onnx`、`onnxruntime`、`numpy`）
  ```bash
  python3.10 -m venv venv
  venv/bin/pip install torch==2.4.0 torchaudio==2.4.0 \
      --index-url https://download.pytorch.org/whl/cu121
  venv/bin/pip install funasr modelscope onnx onnxruntime numpy pyarrow
  ```
- 伪量化用 PyTorch 原生 `torch.ao.quantization`（eager QAT，
  `prepare_qat` + `FakeQuantize`），不需要 torch.ao.quantization_fx。

## 5. 数据准备（jsonl 标注 + 一次性 FLAC 抽取）

`qat/prepare_data.py` 生成 train/val jsonl（`{"source","target","src"}`），
`qat_train.py` 的 `QATDataset` 用 `torchaudio.load` 直接读：

- **AISHELL-1（zh）**：32 说话人 × ~345 条 = **11,176 wav（~7.5h）**
  （抽样级子集，每说话人约全量 8%；2 epoch 微调覆盖激活分布足够）。
  transcript uttid = `BAC009S0002W0122`（session 6 + speaker 6 + word），
  说话人 = `uttid[6:12]`。
  **val split = 说话人 S0040**（334 条，与 train 说话人不重叠）。
- **LibriSpeech（en）**：train.clean.100（10 parquet，~100h）+ dev.clean
  0000.parquet（~5h，val）。HF openslr parquet 的 audio 列是
  struct{bytes, path}，**bytes 本身已是 FLAC**（magic `fLaC` 已验证）；
  prepare_data 一次性抽取到 `data/librispeech_wav/<part>/<uttid>.flac`
  （幂等、可断点续跑），jsonl 指向 plain 路径，训练循环不碰 parquet。
- **英文子词**：对目标 8404 词表做贪心最长前缀切分（`@@` 为词续接标记），
  无缺失（词表为双语超集，冒烟验证 0 `<unk>`）。

```bash
venv/bin/python qat/prepare_data.py \
  --tokens <model>/tokens.txt \
  --aishell data/aishell1 --wav_subdir train \
  --librispeech data/librispeech --extract_root data/librispeech_wav \
  --out data/qat_data --val_speakers S0040
# → data/qat_data/{train,val}.jsonl
```

## 6. 伪量化配置（QAT 核心）

`qat/qat_train.py` 的 `apply_qat()`：把编码器内每个 `nn.Linear`/`nn.Conv1d`
原地替换为 `QATLinear`/`QATConv1d`（参数同拷贝 + `FakeQuantize` STE：
激活逐张量 / 权重逐通道，均 `dtype=torch.qint8`，observer 用
`MovingAverageMinMaxObserver` / `MovingAveragePerChannelMinMaxObserver`），
共 **200 Linear + 50 Conv1d = 500 个 FakeQuantize**（FSMN 深度卷积走
per-channel 权重量化）。`QATLinear`/`QATConv1d` 的 forward 是纯
`F.linear/F.conv1d(fq(x), fq(w))` 形式，传统 ONNX 导出器会把它映射为
QDQ 节点（RKNN 可消费的形态），冒烟测试已验证。

要点：

- **只对编码器做 QAT**（NPU 只消费 enc；CIF 在 CPU 跑 fp32，不进 NPU）；
  decoder/CIF 参数冻结（`requires_grad_(False)`），训练只更新编码器。
- 每个 `Linear`/`Conv1d` 输入与权重上的伪量化（STE 反传）与 RKNN w8a8
  的逐层量化位置对应；残差流在层输入处被 DQ。
- 坑（实测）：`FakeQuantize` 的 scale/zero_point/observer buffer 默认建在
  CPU 上，而 `apply_qat` 在 `model.to(device)` 之后执行——QAT 模块必须在
  `__init__` 末尾 `.to(源模块设备)`，否则前向报 device mismatch。
- 坑（实测）：`FakeQuantize` 的 `dtype` 默认是 `torch.quint8`（0..255），
  传 `quant_min=-128` 直接断言失败——必须显式 `dtype=torch.qint8`。
- DDP 用 `broadcast_buffers=False`：观察器的移动平均 buffer 不能跨卡
  广播（否则各卡统计被 rank0 覆盖）。

## 7. QAT 方案与 loss（采用：全 ASR loss；蒸馏放弃）

**采用：全 ASR loss**（FunASR `_calc_att_predictor_loss`：`loss_att` +
`loss_pre × predictor_weight`，ctc_weight=0），与原训练一致。采用理由：

- #5 部署一致性对齐后，**训练前向 == 部署前向**（§3 验收），旧方案里
  "ASR loss 路线训练前向（分块+内部 PE）与部署失配"的反对理由**已不成立**，
  故由"兜底"升为主方案。
- loss 直接优化识别质量（双语），不需要"fp32 teacher 完美"假设——
  fp32 编码器正是 NPU int8 下退化的源头，精确模仿它不保证 int8 学生可用。
- 数据即 §5 的双语 jsonl；英文子词切分在 prepare_data 预完成。
- 超参：AdamW lr 2e-4（warmup 2000 步线性）、betas (0.9, 0.98)、
  weight decay 1e-2、grad clip 5.0、batch 24/卡 × 2 卡、2 epoch、
  SpecAug 与部署一致（LFR 维）。

**放弃：蒸馏到 fp32 编码器**（`MSE(student, teacher)`，18 帧特征窗口，
无标注自包含）——保留为备选：若 ASR loss 路线板端仍不足，可加蒸馏项
（teacher = 同权重 fp32 编码器，`§3` 部署前向）作辅助监督。

## 8. 监控指标（QAT 是否成功的判据）

- **验证 ASR loss**（实测）：1300 步（2 epoch）val loss 4.188 / acc 0.1162
  （best @ 1300，`model_best.pt` 2.15GB）；loss = 全 ASR loss（§7），非蒸馏。
- **范围探针**：训练循环对每块 `EncoderLayerSANM` 输出 + `after_norm`
  挂 forward hook；每 200 步用 16 条固定验证特征（no-grad）前向一次，
  记录逐块 `max|x|`，日志形如 `blkmax 0.52..138.4 p99 12.3 last 8.9`。
  - **基线（QAT 前）**：深层/末端 max 达 O(10²)（精度问题的根源）。
  - **成功判据**：`last`（after_norm 输出，即喂给 CIF 的张量）的 max
    降到 O(10) 量级且全块分布收敛不再上漂（加分项）；**硬判据**始终是
    w8a8 RKNN 板卡识别质量（§9）。
- **验证**：每 1000 步 + 每 epoch 末跑 val 特征集，记蒸馏 loss，
  最优存 `model_best.pt`。

## 9. 导出与板卡验证（实测，2026-11-30）

### 9.1 QDQ ONNX 导出（✅ 位级一致）

`qat/export_onnx.py`（6 处导出修复 + 2 处 `eval()` 补丁 + 自检门
rel-Frobenius < 0.1 且 corr > 0.99）：加载 `model_best.pt`
（**先 `apply_qat` 再 `load_state_dict`**——checkpoint 以 fake-quant 形态
保存），`model.eval()` 按 §3 部署前向导出。eval 模式下 `FakeQuantize`
导出为 QuantizeLinear/DequantizeLinear（QDQ）节点，再经
`qat/inject_meta.py` 注入 LFR/CMVN/vocab 元数据（与
`add-model-metadata.py` 同一元数据通道，C++ 侧从元数据读量化参数）。

**图加工管线**（逐级保 w8a8 结构 + 位级一致，脚本均在 `qat/`，
固定输入输出路径；v1–v4 的 Q/DQ 共 500/500 = 激活 per-tensor +
权重 per-channel 完整 w8a8）：

| 版本 | 工具 | 内容 | 体积 |
|---|---|---|---|
| v1 | `export_onnx.py` | 原始导出（Q→DQ 权重形态） | 638.1MB |
| v2 | `fix_weight_dq.py` | 200 条 Transpose 移入 DQ 内部 | — |
| v3 | `fix_weight_qdq.py` | 250 条权重 DQ 改 stored int8 码 | 795.8MB |
| v4 | `fold_where.py` | 折叠 100 个 Where（mask 选择） | 795.7MB |
| v5s | onnxsim | 权重 Q 折成 int8 码 initializer（Q 250 / DQ 500 保留） | 164.7MB |
| v6 | `static_shapes.py` | 静态形状折叠（ORT graph.output 探针取真实运行时形状 → Shape 常量化 → Gather/ConstantOfShape 定点迭代） | 164.7MB |
| v6q | `squeeze_q_scale.py` | 激活 Q scale/zp (1,)→rank-0 标量 | 164.7MB |
| v6r | `bias_reshape.py` | 302 个 1D bias Add 预插 Reshape (1,1,N) | 164.7MB |

要点：

- ORT 形状推断（`infer_shapes(data_prop=True)`）对 Q/DQ 图零折叠、
  中间名 `session.run` 被拒（initializer 名冲突）——形状只能走
  **ORT 运行时探针**（目标张量追加 Cast→FLOAT 后写入 graph.output，
  一次前向取全部运行时形状；全图静态，运行时形状即静态形状）。
- 每级产物与源图 ORT（`ORT_DISABLE_ALL`）输出 enc/alphas
  **max|diff| = 0**（位级一致），v6 另验证全部 Shape 节点折叠完毕。
- v6q/v6r 为 onnx2tf 对 3D (B,T,C) 图水土不服的图侧绕法（见 §9.2 路径 5）：
  前者绕开其 Q 处理器 rank-1 分支的 None 维崩溃，后者绕开其 bias
  Add 3D 广播错排 (1,N,1)。

### 9.2 w8a8 RKNN 转换：五路径封死证据链（❌）

目标：把 QAT 参数导入 RKNN w8a8 模型。五路全部实测
（RKNN-toolkit2 2.5.0 = 2026-11-30 PyPI 最新版，target rk3588，
校准 `calib_clean/` 606×(1,18,560) 真实特征窗），全部封死：

**路径 1：ONNX QDQ 直转**（`load_onnx` + `build(do_quantization=False)`）

- 4 图变体（v1/v2/v3/fp32）× 2 工具链（2.5.0 / 2.2.1）= 8 次，同一错误：
  `Invalid w_par['dtype'] = float16 for .../Transpose_output_0!`
  （cal_bias 阶段，Cython 导入器，无源码可绕）。
- 与 Rockchip 官方 issue **airockchip/rknn-toolkit2#144 完全相同**
  （2.x 全系未修）；该 issue 作者确认 "The same model but in tflite
  also successfully converts"。
- 官方 2.5.0 文档 §2.2.5.4：声明支持的 QAT 接口仅 PyTorch FX
  （`prepare_qat_fx`）——手工 QDQ 图不匹配其 ONNX 导入器。

**路径 2：hybrid cfg 注入 QAT 参数**（`hybrid_quantization_step1` →
编辑 `.quantization.cfg` → `step2`）

- 自适应探测（100 迭代，`qat/probe_qat_cfg2.py`）：
  `full=0 minmax=0 skip=296`——**296 条激活量化条目全被锁**（连
  `ori_max` 都锁；minmax-only 降级亦无效）→ 注入为零，产物 ≡ 基线。

**路径 3：hybrid per-channel**（`quantized_method="channel"`）

- step1 成功但 cfg 1216 条目全 `qmethod: layer`、0 条向量 scale——
  channel 选项在 hybrid 流程中 no-op（文档 §2.2.1.3：激活恒 per-layer）。

**路径 4：auto_hybrid**（2.5.0 新特性，`build(do_quantization=True,
auto_hybrid=True)`，`auto_hybrid_cos_thresh` 0.98 / 0.90）

- 构建/部署成功（输出转 fp16；C++ 侧 `want_float=1` 自动转换，零改动），
  但板卡实测：chunk 1 enc 有限值（enc_cos=0.32 vs ORT 参考），
  **chunk 2 起 enc 全 NaN**（深层残差流 fp16 溢出，SSUB_NPU_DEBUG /
  SSUB_NPU_DUMP_ENC 取证）→ 解码静默无输出。cos<0.90 产物 306MB
  ≈ 近全 fp16，亦偏离 w8a8 基线。

**路径 5：TFLite 通道**（官方替代：issue #144 中 Rockchip 维护者回复
"建议直接提供原始 QAT 模型给 RKNN"，即 TFLite 形态）

- onnx2tf 1.29.10 + TF 2.19.0（venv，阿里云镜像）。修复 onnx2tf
  3 处 Dimension/int 混合 reshape（QuantizeLinear / DequantizeLinear /
  Softmax 处理器）+ 图侧 v6q/v6r 绕法（§9.1）。
- **封死根因**：onnx2tf 预处理（`onnx2tf.py` L714/L1187 estimated-graph
  写回 + onnxsim）**把权重 Q→DQ 折叠成 float32 常量** → 产物 TFLite =
  float 权重（w32a8），不满足 w8a8。
- 坑：onnx2tf 会把预处理图写回**输入文件路径**（污染 int8 QDQ 源；
  必须对副本运行）。

**负结果（板卡实测，证据链组成部分）**：

| 产物 | 配置 | 板卡结果 |
|---|---|---|
| Model A `encoder_qat_hybridA.rknn`（169.8MB） | QAT 权重 + RKNN PTQ per-layer 参数（hybrid step1/2） | 退化重复 `他正正正…/人人人人…`——仅权重侧 QAT 收益不足，**参数一致性是关键** |
| E2 `encoder_qat_autohybrid.rknn`（318.9MB） | QAT 权重 + cos<0.98 fp16 岛 | chunk 1 `</s>`，chunk 2 起 NaN → 无输出 |
| E3 `encoder_qat_autohybrid_t90.rknn`（306.3MB） | QAT 权重 + cos<0.90 fp16 岛 | 同 E2（SSUB_NPU_DEBUG 实测） |

### 9.3 板卡对照（实测，2026-11-30，0.wav）

正确参考：`昨天是monday, today is 礼拜二, the day after tomorrow 是星期三`

| 组 | 模型 | 0.wav 结果 |
|---|---|---|
| **NPU 拼接（交付）** | 26 块 NPU w8a8（front）+ 24 块 CPU ORT（tail）+ cif.onnx | 昨天是monday today 礼拜二对after tomorrow 是星期三 |
| CPU int8 | encoder.int8.onnx（全量 ORT int8） | 昨天是monday today is 零八二the day after tomorrow 是星期三 |
| NPU QAT 全模型（×3 变体） | 见 §9.2 负结果表 | 退化 / 无输出 |

NPU 拼接与 #5 部署一致性验收的 MATCH 状态一致，为三组中最佳。

### 9.4 结论与交付

- **QAT 训练与 QDQ 导出均成功**（管线逐级位级一致；2×A40 1300 步，
  val 4.188 / acc 0.1162）。
- **全 NPU w8a8 受 RKNN 2.5.0 工具链限制**（五路径封死，§9.2）——
  不是训练侧问题；Model A 负结果同时表明即使直转可行，"QAT 权重 +
  PTQ 参数"失配也会退化，QAT 参数须全程一致地保留。
- **交付采用拼接路线**（NPU 前段 w8a8 + CPU 尾部，板卡 MATCH 已验证）；
  不建议在 RKNN 2.5.0 上继续尝试 QAT 转换。
- **复活条件**：① Rockchip 修复 toolkit 的 ONNX-QAT 导入器（issue #144，
  可附本文复现包）；② 以 PyTorch FX 接口（`quantize_fx`）重做 QAT
  （官方支持路径，但 FX 对 Paraformer attention/FSMN/CIF 的算子支持需
  实测，成本高）；③ toolkit 修复后重跑路径 1，产物直接部署为
  `paraformer-encoder.rknn`（可移除 front/tail）。

## 10. 完整复现命令

```bash
# 0) 环境（已装好，见 §4）
python3.10 -m venv /home/data/minjie.yu/smartsubtitle-qat/venv
/home/data/minjie.yu/smartsubtitle-qat/venv/bin/pip install torch==2.4.0 torchaudio==2.4.0 --index-url https://download.pytorch.org/whl/cu121
/home/data/minjie.yu/smartsubtitle-qat/venv/bin/pip install funasr modelscope onnx onnxruntime numpy pyarrow

# 1) 权重（从 ONNX 恢复，脚本见 scripts/recover_parity_test.py）
#    无需再 clone 基座 model.pt（仅作参考保留）

# 2) 音频语料 (hf-mirror 镜像; AISHELL-1 按说话人 tar, LibriSpeech parquet)
#    解压为 16k 单声道 wav 目录

# 3) Data (the §5 command) → data/qat_data/{train,val}.jsonl
#    (includes one-time LibriSpeech FLAC extraction; idempotent)

# 4) QAT training (§7 adopted scheme: full ASR loss + deployment-consistent forward)
cd /home/data/minjie.yu/smartsubtitle-qat
torchrun --nproc_per_node 2 qat/qat_train.py \
  --base_dir modelscope/paraformer-large-online \
  --init_weights delivered_sdt.pt \
  --tokens <model>/tokens.txt \
  --enc_onnx <model>/encoder.onnx \
  --data_dir data/qat_data \
  --out_dir qat/qat_run \
  --batch_size 24 --lr 2e-4 --warmup_steps 2000 --max_epoch 2

# 5) QDQ ONNX 导出 + 元数据（§9.1）
venv/bin/python qat/export_onnx.py \
  --checkpoint qat/qat_run/model_best.pt \
  --init_weights delivered_sdt.pt \
  --out qat/qat_run/encoder_qat_qdq_meta_v4.onnx
venv/bin/python qat/inject_meta.py --src <导出图> --meta <元数据源> --out <带元数据图>
# 图加工管线（逐级保 w8a8 + 位级一致，脚本固定输入输出路径）:
venv/bin/python qat/fix_weight_dq.py && venv/bin/python qat/fix_weight_qdq.py \
  && venv/bin/python qat/fold_where.py          # v1 -> v4
# onnxsim (-> v5s); venv/bin/python qat/static_shapes.py (-> v6);
# venv/bin/python qat/squeeze_q_scale.py (-> v6q); venv/bin/python qat/bias_reshape.py (-> v6r)
# RKNN w8a8 转换: 五路径封死（§9.2）; 交付走拼接路线, 无需重跑
```

## 11. 已知风险与对策

| 风险 | 对策 |
|---|---|
| 蒸馏的误差补偿不足以让 w8a8 板端可用（范围过大、步长过粗） | 升级兜底：全 ASR loss（恢复 decoder + 双语标注）；或加范围约束项 / 分块渐进 QAT（先浅层后深层）/ 换 observer（EMA → percentile） |
| QAT 学生前向与部署前向存在实现级偏差 | 实现后先用 `recover_parity_test.py` 同款 cos 校验（目标 cos≈1.0）再开训；不达标先对齐前向 |
| 2×A40 上 50 块编码器 + 18 帧窗口的显存/吞吐 | 18 帧窗口很短，单卡可叠大 batch；DDP 2 卡；若显存富余可提高 batch 或加 epoch |
| 特征管线与板端不一致（QAT 白做） | `prepare_feats.py` 直接复用 `gen_calib.py` 的 `streaming_blocks`（主机位级验证过），并用现有 calib 样本做 cos 自检 |
| 英文子词 / 双语分布覆盖不足 | 蒸馏不依赖标注，只需覆盖激活分布；中英音频各占一半即可，不足再加量 |

**最终结果（2026-11-30）**：QAT 训练与导出成功（val 4.188，QDQ 图位级
一致）。"误差补偿不足以让 w8a8 板端可用"的风险以另一种形态兑现——不在
训练侧而在转换侧：RKNN 2.5.0 无法导入手工 QDQ 的 QAT 模型（五路径封死，
§9.2）；Model A 负结果另表明仅权重侧 QAT 无法弥补量化参数失配（§9.2）。

# MLX ZipVoice 的逐项优化实验

2026-10-14，Apple M4 / 24 GiB，macOS 15.6.1，Python 3.11.14，MLX 0.32.3。

已将主要神经网络浮点张量和显式运算改为 FP16，并测试各项优化。
INT4 权重保持压缩存储，矩阵乘法使用 MLX 原生量化算子，不展开完整 FP32 权重。
`fast` 组合 FP16、编译融合 Swoosh/BiasNorm、相对位置矩阵视图；
`low-memory` 在此基础上增加注意力概率矩阵的求值边界。

## 采用的组合

| 权重 / 方案 | 总进程峰值 | 长句热运行耗时 |
|---|---:|---:|
| INT4 / 原始移植，同轮基线 | 723.5 MiB | 1.990 秒 |
| INT4 / FP16 显式计算 | 602.8 MiB | 1.734 秒 |
| INT4 / fast，独立复测两次 | **497.7–501.8 MiB** | **1.469–1.478 秒** |
| INT4 / low-memory，独立复测两次 | **447.1–457.7 MiB** | **1.620–1.666 秒** |
| FP16 权重 / fast | **684.2 MiB** | **1.417 秒** |
| FP16 权重 / low-memory | **633.7 MiB** | **1.693 秒** |

INT4 fast 相对同轮基线减少约 31% 峰值内存、26% 耗时；low-memory 减少约
37–38% 峰值内存、16–19% 耗时。纯 FP16 权重比 INT4 多约 175 MiB 权重存储，
实测总进程峰值也相应增加。FP16 权重的速度优势在此次短样本中可见，不能据此
推断所有长度下的排序。

峰值是 macOS `lifetime_max_phys_footprint`，覆盖 Python、文本前处理、参考音频
特征提取、ZipVoice 和 Vocos，以及 Metal 分配；不含父进程和离线权重转换。
每种方案单独启动进程，GPU 测试串行执行。每进程先生成短句两次，再生成长句
三次；耗时取后两次长句的中位数。MLX 空闲缓存上限设为 0，Zipformer 逐层求值。
这些数字不是仅权重大小或 `mx.get_peak_memory()` 的读数。

所有方案沿用同一 5.88 秒参考录音和准确转录、中文短句/长句，4 步 Euler、
speed 1、t_shift 0.5、guidance 3、min_chars 10。长句分两块，生成 16.2347 秒
音频。改变步数、文本分块或参考录音的实验在下表单独标明。
原报告基线约 700 MiB；本轮带独立采样器的基线为 723.5 MiB，百分比只按本轮
对照计算。测试长度不是任何输入下的内存上限。

## 逐项试验

除原始移植外，各项以 FP16 显式计算为基线，权重均为 INT4。

| 试验 | 峰值 MiB | 长句秒 | 结果 |
|---|---:|---:|---|
| 原始移植，激活/归一化等仍显式展开 FP32 | 723.5 | 1.990 | 对照 |
| FP16 显式计算 | 602.8 | 1.734 | 采用 |
| 仅加 Swoosh / BiasNorm 编译融合 | 553.5 | 1.583 | 采用 |
| 仅加相对位置矩阵视图 | 545.7 | 1.534 | 采用 |
| 层内每个分支后求值 | 509.2 | 4.854 | 同步过多，未采用 |
| 注意力按 128 个 query 分块 | 433.5 | 7.988 | 重算过多，未采用 |
| 缓存位置编码、位置投影、时间/引导嵌入 | 592.3 | 1.752 | 收益有限，未采用 |
| Vocos 按 128 帧分块，29 帧 halo | 588.2 | 1.750 | 未改善主峰值，未采用 |
| 限制每段预计生成时长 6 秒 | 468.0 | 2.546 | 低内存，但分块改变语音上下文 |
| 去参考录音首尾静音，补偿预测时长 | 581.0 | 1.577 | 参考内容改变，作为独立实验 |
| 3 步采样 | 583.1 | 1.317 | 提速，生成结果改变 |
| 2 步采样 | 593.0 | 0.887 | 提速，生成结果改变 |
| 跨步残差缓存，阈值 0.15 | 587.0 | 1.349 | 提速，生成结果改变 |
| 跨步残差缓存，阈值 0.30 | 584.5 | 1.040 | 提速，生成结果改变 |

相对位置注意力原来通过补零、reshape、切片得到绝对位置 logits，产生大块临时
复制。现在用带偏移和步长的 `mx.as_strided` 表达同一个索引，省去这部分复制。
下游仍计算完整注意力，算法和采样步数保持一致。

注意力分块原型保存 Q/K/位置投影，每次只计算一个 query 块。但 Zipformer
将同一注意力概率用于非线性注意力和两处 self attention；这三处的 value
分别依赖之前的层内输出。当前原型为三个消费者分别重算 logits/softmax，且
每块求值，导致显著减速。它不是已经完成的融合 FlashAttention 内核。

固定缓存只缓存确定的位置/时间/引导数据，文本编码原本就在 ODE 循环外。
参考音频静音裁剪保留原转录对应的有声内容，551 帧降到 484 帧，即约
5.88 → 5.16 秒；没有把录音任意截成 2–3 秒并沿用完整转录。
6 秒分块实验使长句输出变成 389120 样本，其余实验为 389632 样本。

近似缓存只在单次采样内比较第一个 encoder 的相对 RMS 变化，复用后续
encoder 的残差。阈值 0.15 / 0.30 在本轮总计 32 次解码中复用 8 / 16 次。
初次误差统计的 FP16 平方发生溢出，已作废并改成先缩放再求 RMS，表中只包含
修正后有限误差值的重测结果。该代理指标尚未校准成语音质量指标。

## 精度与 FP16 的范围

FP16 路径不再为 Swoosh、BiasNorm、位置编码、时间嵌入、ODE 更新，以及
Vocos 的幅度/相位和 overlap-add 显式创建整块 FP32 中间张量。
BiasNorm 在平方前按最大绝对值缩放，避免 FP16 平方溢出。
MLX 的归约、softmax、LayerNorm 和矩阵算子可能在内核内部用更宽的累加器；
这不等于保留整块 FP32 激活缓冲。

仍有两个明确例外：参考音频的 CPU NumPy/SciPy 重采样及 mel/FFT 前处理保持
原来的 FP32；MLX 没有 complex32，声码器逆 FFT 必须使用 complex64，输出
随后立即转 FP16。初始随机噪声仍按原有方式生成后转 FP16，以保持相同随机
输入序列。参数加载/离线转换也不等同于推理中的激活存储。

固定同一噪声验证 INT4 和 FP16 两种权重的 `fp16`、`fast`、`low-memory`
共 6 个独立进程：文本条件、初始速度预测、完整四步采样、声码器输出，及
91 / 96 帧带 padding mask 的速度预测均为有限 FP16 张量。
**fast 和 low-memory 的这些张量均与对应 FP16 基线逐元素完全一致**。
另用独立索引核对 4 个 head、2 个 batch、长度 1/3/7/91/96 的相对位置布局。
INT4 短句和长句的 PCM16 也与 FP16 计算基线逐样本一致，包括组合方案复测。

这不能解释成与原 FP32 推理完全一致。与保存的原 PyTorch FP32 固定噪声
基准相比，FP16 权重及 FP16 计算的最终采样特征相对 RMSE 为 **1.69%**，
INT4 权重及 FP16 计算为 **27.23%**。量化质量问题仍需单独评估。
减少步数、跨步缓存、Vocos 分块等的 PCM 差异不能直接等同于可懂度下降；
本轮未做 ASR 或主观试听验收，因此没有把这些会改变输出的选项设为默认。

## 复现与使用

权重转换和环境安装沿用 [原内存报告](mlx-memory.md)；无需为本轮优化再次转换。
实验性 `Worker` 的半精度/量化模式现在默认使用 `fast` 和逐层求值。
可显式指定 `optimizations="low-memory"`；`fp32` 模式使用原始计算。
优化通过进程内安装实现，每个变体必须使用独立进程。
Go CLI 的默认 provider 仍是 PyTorch，本轮优化在 MLX 实验路径中。

```bash
# INT4 权重 + FP16 计算，完整推理和总进程峰值
OPENBLAS_NUM_THREADS=1 models/.mlx-venv/bin/python scripts/benchmark_mlx_memory.py \
  --modes int4 --preset fast --eval-boundary layer --cache-limit-mib 0 \
  --reference reference.wav --reference-text '参考音频的准确转录' \
  --output dist/mlx-fast

# 换成 --preset low-memory 测省内存方案；--modes fp16 测纯 FP16 权重
# 老报告复现用 --preset legacy（测量脚本保留 legacy 默认）

# 各项试验以独立进程串行执行；输出 WAV、run.log 与原始内存 JSON
OPENBLAS_NUM_THREADS=1 models/.mlx-venv/bin/python scripts/benchmark_mlx_optimizations.py \
  --reference reference.wav --reference-text '参考音频的准确转录'

# 已有 dist/mlx-parity/torch-golden.npz 时，验证固定输入的优化前后完全一致
OPENBLAS_NUM_THREADS=1 models/.mlx-venv/bin/python scripts/validate_mlx_optimizations.py
```

原始阶段数据、重复测量、PCM 对照和固定噪声验证汇总于
[mlx-optimization-results.json](mlx-optimization-results.json)。本机生成的音频分别
位于 `dist/mlx-optimization/`、`dist/mlx-optimization-repeat/` 和
`dist/mlx-optimization-fp16/`。

# k2 与 PyTorch fallback、MLX FP16 的对照

2026-10-14，Apple M4 / 24 GiB，macOS 15.6.1，Python 3.11.14。
使用独立 `models/.k2-venv`，生产 `models/.venv` 未安装 k2、未改变默认推理路径。
生产依赖与原实验一致：PyTorch / torchaudio 2.8.0、Vocos 0.1.0，
ZipVoice 源码固定于 `2f7326fbfe999a3ad179e3f1af82a424d4a62819`。
k2 为官方 wheel `1.24.4.dev20260625+cpu.torch2.8.0`，CPython 3.11 / macOS arm64。
wheel 内记录源码版本 `345828190ae12bc820643586b4250eb2df2d56f0`，Release 构建。

## 设备与实际调用

官方安装文档列出的 macOS 构建支持 CPU；本次先直接测试 Swoosh-L/R 的
FP32 / FP16 输入，再决定是否运行完整模型。
CPU 调用成功，FP16 输入的 `swoosh_*_forward` 输出仍为 FP32。
MPS 调用失败，`GetContext` 报 `device.type() == torch::kCUDA (mps vs. cuda)`。
因此本机没有可用的原生 k2 Swoosh / MPS 完整推理结果，未通过搬到 CPU 再搬回
GPU 的方式伪造原生加速，也没有将仅仅 `import k2` 当作加速成功。

完整 k2 测试统计真实 `swoosh_l_forward` / `swoosh_r_forward` 调用，五次生成
分别累计 1632 / 1280 次。fallback 对照通过 import hook 禁止导入 k2，
在同一独立环境中启动全新进程，实际触发上游的 PyTorch 回退路径。

源码中 `SwooshForward` 强制将输入转成连续 FP32，再在一个 C++ kernel 中计算
激活；它没有融合后面的线性矩阵乘法。`Eval` 的 CPU 分支逐元素循环，CUDA
分支才启动 GPU kernel。因此减少 PyTorch 临时张量分配，并不保证这个 CPU
实现比 PyTorch 的 CPU 算子更快。

参考：[官方安装文档](https://k2-fsa.github.io/k2/installation/from_source.html)、
[Swoosh 实现](https://github.com/k2-fsa/k2/blob/ec31d2c96e04665eadb276ebcfd436892f74b0aa/k2/python/csrc/torch/v2/autograd/swoosh.cu)、
[CPU/CUDA 调度](https://github.com/k2-fsa/k2/blob/ec31d2c96e04665eadb276ebcfd436892f74b0aa/k2/csrc/eval.h)、
[设备检查](https://github.com/k2-fsa/k2/blob/ec31d2c96e04665eadb276ebcfd436892f74b0aa/k2/csrc/torch_util.cu)。
截至本次查询，Apple MPS 支持 [PR #1349](https://github.com/k2-fsa/k2/pull/1349)
仍未合并；本报告不包含该实验分支的性能结论。

## 测量方法

沿用同一 5.88 秒参考录音、准确转录和中文短句/长句，4 个线程、4 步 Euler、
speed 1、min_chars 10。短句生成 3.68 秒，长句分两段生成 16.2347 秒。
每种后端、设备、精度在独立进程中串行运行，先生成短句两次，再生成长句三次。
热运行耗时取 `long_2` / `long_3` 中位数，包括参考特征提取、采样、声码器和
写 WAV；模型导入和加载另记。CPU FP16 是半精度权重加 autocast，保留上游
FP32 激活、求解器和 FFT 路径，与主要浮点张量都采用 FP16 的 MLX 路径不同。

CPU 同时报告 RSS 与 physical footprint，二者不相加。GPU 比较使用包含
设备分配的总进程 physical footprint，不能以 MPS 的 RSS 替代。
MPS fallback 保留默认缓存；MLX 对照使用缓存上限 0、逐层求值、融合与位置
视图，因此性能和内存差异是整套实现的差异，而非仅框架或 k2 开关的差异。

## 同轮结果

所有内存单位为 MiB。CPU 与 GPU 的内存统计列保留两种口径。

| 方案 | 峰值 RSS | 峰值 footprint | 热运行长句秒 |
|---|---:|---:|---:|
| PyTorch CPU FP32 / fallback | 1450.9 | 583.2 | 7.083 |
| PyTorch CPU FP32 / k2 | **1362.4** | **545.8** | **7.650** |
| PyTorch CPU FP16 / fallback | 1105.5 | 676.3 | 50.261 |
| PyTorch CPU FP16 / k2 | 1052.0 | 728.5 | 51.631 |
| PyTorch MPS FP32 / fallback | 488.8 | 2253.1 | 3.216 |
| PyTorch MPS FP16 / fallback | 845.8 | 2003.8 | 3.234 |
| MLX FP16 / fast | 549.9 | **678.8** | **1.494** |
| MLX FP16 / low-memory | 562.3 | **638.8** | **1.517** |

CPU FP32 的 k2 路径相比同轮 fallback，峰值 RSS 少 88.5 MiB（约 6.1%），
footprint 少 37.4 MiB（约 6.4%），热运行耗时反而多约 8%。CPU FP16
没有得到速度优势，k2 的 footprint 还高于 fallback；此次没有对后者做逐项
分配归因。上述 CPU 内存差异不代表 GPU 分配差异。

MLX FP16 fast 在本轮约为 CPU k2 FP32 的 **5.1 倍速度**，这包含了 Apple GPU
对 CPU 的硬件路径差异，不能推断成 MLX 胜过 NVIDIA CUDA 上的 k2。
本机 `torch.cuda.is_available()` 为 False，没有 CUDA 性能数据。
k2 的 macOS CPU wheel 无法与 Apple GPU 做同设备的原生 k2 对照。

上一轮 MLX FP16 fast / low-memory 为 684.2 / 633.7 MiB、1.417 / 1.693 秒；
本轮复测为 678.8 / 638.8 MiB、1.494 / 1.517 秒，速度存在波动。
PyTorch MPS 本轮 `long_2` / `long_3` 为 FP32 3.748 / 2.684 秒、FP16
3.329 / 3.138 秒，同样存在明显波动；原报告约 2.05 秒不替换为本轮更慢的
单一数字，也不能把不同轮次的数据当作严格同步对照。

## 数值保真与音质范围

使用已有原 PyTorch CPU FP32 的固定噪声、文本条件、参考 mel 和 padding
mask，比较完整四步采样，避免依赖不同实现的随机 seed 恰好生成相同噪声。

| 路径 | 文本条件相对 RMSE | 最终采样特征相对 RMSE |
|---|---:|---:|
| k2 CPU FP32 | 0.0000288% | **0.001296%** |
| k2 CPU FP16 权重 + autocast | 0.0707% | **1.180%** |
| MLX FP16 权重 + FP16 计算 | 0.0790% | **1.687%** |

k2 FP32 的整段声码器波形相对 RMSE 为 0.00746%，余弦相似度
0.9999999972；91 / 96 帧带掩码样本误差分别约 1.07e-6 / 9.15e-7。
端到端实际生成的长句 PCM16 相对 fallback 的 RMSE 为约 0.0154%，并非
逐样本完全一致。这些数据支持 k2 FP32 在已测输入上几乎保持原 FP32 输出。

CPU k2 FP16 并非完整 FP16 推理：最终 ODE 状态与声码器波形仍为 FP32。
其 1.180% 来自一组真实条件的采样，不能视为误差上界；91 / 96 帧的合成
随机输入掩码测试分别达到 26.4% / 29.3% 相对误差，显示半精度路径在其他
输入上的数值敏感性。综合数值敏感性与速度，这条 CPU FP16 路径仍保留为实验。

上述指标衡量数值接近程度，不能换算成主观音质、字错率或克隆音色相似度。
本轮未进行主观听感和 ASR 验收，因此结论是 **k2 FP32 数值更接近原模型，
MLX FP16 在这台 Mac 上的速度和 GPU 总峰值更有优势**。

原始阶段、设备探测、实际调用次数、精度对照和同轮 MLX 复测见
[k2-comparison-results.json](k2-comparison-results.json)。

## 复现

```bash
uv venv --python models/.venv/bin/python models/.k2-venv
uv pip sync --python models/.k2-venv/bin/python scripts/torch-requirements.txt
uv pip install --python models/.k2-venv/bin/python --no-deps \
  'https://huggingface.co/csukuangfj2/k2/resolve/main/macos/1.24.4.dev20260625/k2-1.24.4.dev20260625+cpu.torch2.8.0-cp311-cp311-macosx_11_0_arm64.whl'

OPENBLAS_NUM_THREADS=1 models/.k2-venv/bin/python scripts/benchmark_k2.py \
  --reference reference.wav --reference-text '参考音频的准确转录'

# 默认测试 CPU/MPS 与 FP32/FP16；只测 CPU FP32 可加 --devices cpu --precisions fp32
# 固定噪声和掩码长度对照，需要已有 dist/mlx-parity/torch-golden.npz
OPENBLAS_NUM_THREADS=1 models/.k2-venv/bin/python scripts/validate_k2.py
```

每个变体的 WAV、日志及 JSON 位于 `dist/k2-comparison/`；固定输入输出和误差
位于 `dist/k2-parity/`。MLX 方案的原始实测和验证见
[MLX 优化报告](mlx-optimizations.md)。

# ZipVoice MLX 推理移植评估

2026-10-14。目标是保留当前 ZipVoice-Distill 与 Vocos 权重及中文/英文语音能力，
替换 PyTorch 推理运行时。随后已完成实验性 MLX 完整语音引擎和权重转换，
实测结果见 [MLX 峰值内存报告](mlx-memory.md)。本页保留结构评估与矩阵
内核微基准；CLI 默认路径保持 PyTorch FP32。

## 判断

可行，值得作为 Apple Silicon 专用后端研究。MLX 在 Mac 上仍使用 Apple GPU
与 Metal，绕开的是 PyTorch MPS 后端，并非绕开 GPU。
MLX 有原生 packed 权重量化矩阵乘法、卷积、FFT 和缓存管理接口，移植推理所需
的主要基础算子已具备。见 [MLX](https://github.com/ml-explore/mlx)、
[quantized_matmul](https://ml-explore.github.io/mlx/build/html/python/_autosummary/mlx.core.quantized_matmul.html)、
[irfft](https://ml-explore.github.io/mlx/build/html/python/_autosummary/mlx.core.fft.irfft.html)。

## 本机矩阵微基准

Apple M4 / 24 GiB / macOS 15.6.1，MLX 0.32.3，PyTorch 2.8.0。
两个框架在独立进程、独立 Python 环境中运行，FP16 输入、随机权重。
权重转换和量化提前完成；每次执行均求值并等待 GPU 完成，预热 5 次，
取 3 组每组 10 次的中位数。包括调度与同步开销，不是纯 GPU shader 时间。
由于同步方式不同，不应直接与之前批量提交的微基准绝对耗时比较。
MLX 的 INT8 为 group32 affine；PyTorch INT8 为 per-row symmetric，
两者量化方案不同，本实验比较可用内核路径的速度，不比较数值精度。

| 输入 M / 输出 N / 输入 K | PyTorch INT8 | PyTorch INT4 | MLX INT8 | MLX INT4 |
|---|---:|---:|---:|---:|
| 1740 / 1152 / 512 | 1.001 ms | 4.230 ms | 1.094 ms | 1.066 ms |
| 1740 / 1024 / 512 | 0.953 ms | 3.852 ms | 0.971 ms | 0.986 ms |
| 1740 / 1920 / 512 | 1.478 ms | 6.836 ms | 1.524 ms | 1.488 ms |
| 1740 / 512 / 1920 | 1.389 ms | 6.319 ms | 1.520 ms | 1.517 ms |
| 1740 / 1536 / 512 | 1.239 ms | 5.483 ms | 1.292 ms | 1.282 ms |

这些尺寸来自此前实际 ZipVoice 请求。MLX INT4 在这组大矩阵上约比当前
PyTorch INT4 快 4–4.6 倍，接近 INT8；因此之前的 INT4 大矩阵减速并非
该模型不可避免的限制。但 MLX FP16 / INT8 没有表现出普遍速度优势，
不能据此承诺完整模型也加速相同比例。
原始数值见 [mlx-kernel-probe-results.json](mlx-kernel-probe-results.json)。

## 内存改善的可能性与限制

完整 MLX runtime 可以移除在线 PyTorch / torchaudio 开销，并采用 MLX 自己
的分配器，避免当前 PyTorch 路径实测出现的 1 GiB 大 heap 分配策略。
MLX 也有缓存，官方提供
[set_cache_limit](https://ml-explore.github.io/mlx/build/html/python/_autosummary/mlx.core.set_cache_limit.html)
限制空闲缓存，另可清理缓存；限制空闲缓存不等于限制必需的活跃张量。
MLX 的惰性求值要求在采样步骤、音频块边界合理求值并释放旧引用，
否则延迟执行图也可能保留不必要的中间结果。

权重存储仍在目前约 FP16 260 MiB / INT8 132 MiB / INT4 83 MiB 的量级；
新的 group size、scale/bias 存储、补零和分配对齐会改变具体值。
注意力的平方级中间矩阵不会因换框架而自动消失，也不能把权重大小当作
总进程峰值。后续完整测试中，INT4 默认缓存路径峰值约 3.4 GiB，逐层求值并
关闭空闲缓存后约 700 MiB，说明执行图与缓存策略都必须验证；详见完整报告。

## 移植范围与难点

1. 前处理：中文/英文 tokenizer、音频重采样、RMS 归一化与 Vocos mel 提取。
   转换后的 runtime 要避免间接导入 PyTorch；仅移植 decoder 不能达到这个目标。
2. Zipformer 文本编码器和 flow-matching decoder：Swoosh 激活、BiasNorm、
   相对位置注意力、自定义 NonlinAttention、上下采样、卷积和 bypass。
   推理版本可去掉训练专用的梯度、dropout 与 balancer 行为。
3. 时长条件和四步 Euler 采样：保持现有 mask、条件、guidance 与 time-shift 语义。
4. Vocos 与 ISTFT：核对卷积权重布局、FFT 归一化、窗函数、重叠相加、padding
   和裁剪。这里的细小差异可能表现为音频起始噪声或尾部伪影。
5. 离线权重转换：保留原始 safetensors 为基准，输出 MLX 原生 FP32/FP16/
   量化权重包，运行时直接加载，避免每次先加载一份 FP32 再量化。

Zipformer 的注意力概率会被 NonlinAttention、self_attn1、self_attn2 共享，
并带相对位置项；不能直接把它替换成普通 Flash Attention/SDPA。
初版应保持数学结构一致，再考虑缓存、分块或专用融合内核。

参考项目 [LuxTTS-mlx](https://github.com/jishnuvenugopal/LuxTTS-mlx) 已公开
基于 ZipVoice 架构的 MLX diffusion 与 vocoder 实现，但使用不同权重和
48 kHz 声码器，其依赖仍包含 torch/torchaudio。它适合作为实现参考，
不能直接认作当前 24 kHz ZipVoice-Distill 的无 PyTorch 替代品。

## 实施顺序

先做 FP32 的逐模块数值对照，再验证固定输入特征与固定初始噪声下的完整采样，
以及 Vocos 输出。不同框架相同随机 seed 不保证相同随机数组，因此应复用
明确保存的噪声和特征作为对照输入。然后验证中文/英文短句和长句、时长、
识别准确率与克隆音色，最后加入 FP16、INT8、INT4 与内存策略。
全流程再用同一参考、文本、输出长度、采样步数测总 footprint 与耗时，
保留 PyTorch 后端作为对照和兼容路径。

## 微基准复现

MLX 使用独立环境，未修改生产 `models/.venv`：

```bash
uv venv --python models/.venv/bin/python /tmp/isay-mlx-probe-20261014
uv pip install --python /tmp/isay-mlx-probe-20261014/bin/python 'mlx==0.32.3'
/tmp/isay-mlx-probe-20261014/bin/python scripts/benchmark_mlx_kernels.py mlx \
  --output dist/mlx-kernel-probe/mlx.json
models/.venv/bin/python scripts/benchmark_mlx_kernels.py torch \
  --output dist/mlx-kernel-probe/torch.json
```

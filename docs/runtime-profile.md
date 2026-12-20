# MPS 运行时内存与 INT4 性能分析

2026-10-14，Apple M4 / 24 GiB RAM，macOS 15.6.1，PyTorch 2.8.0。
结论：本实验的总内存主要受运行缓冲与 Metal heap 缓存影响；INT4 的减速主要
来自其原生 MPS 矩阵乘法内核与 ZipVoice 的输入形状不匹配。
这些实验没有改变 CLI 默认 FP32 推理路径。

## 测量方法

同一段 5.88 秒参考音频、相同中文长句、4 个推理步、4 个线程、speed 1，
生成 16.2347 秒音频，分为两块。每种模式独立启动进程，先预热短句和长句。
阶段计时在边界执行 GPU synchronize；另一次长句请求按目标 5 ms 间隔采样
原生进程 footprint、MPS 活跃张量与驱动分配。计数调用与线程调度可能延迟采样，
所以活跃张量采样峰值是下界，不是所有瞬时峰值的保证。
矩阵微基准提前准备输入与权重，取 3 组、每组 10 次执行的中位数，
不包含模型包装器中的类型转换、补零、bias 和量化初始化。

原始数据见 [runtime-profile-results.json](runtime-profile-results.json)。

## 内存分项

以下单位均为 MiB，统计对象是 Python worker，不含 Go 父进程。

| 指标 | INT8 | INT4 |
|---|---:|---:|
| 模型逻辑存储（之前量化实验） | 132.3 | 82.9 |
| 模型就绪时 MPS 张量分配 | 132.3 | 109.0 |
| 模型就绪时进程 footprint | 485.0 | 456.6 |
| 推理中 MPS 活跃张量采样峰值 | 317.4 | 262.3 |
| 推理中驱动分配采样峰值 | 1260.0 | 1230.8 |
| 推理中进程 footprint 采样峰值 | 1885.4 | 1843.6 |
| 请求结束后 MPS 活跃张量 | 134.6 | 111.3 |
| 请求结束后驱动分配 | 1258.8 | 1230.8 |
| 请求结束后进程 footprint | 1883.1 | 1843.6 |
| empty_cache 后驱动分配 | 170.8 | 150.8 |
| empty_cache 后等待 1 秒的进程 footprint | 794.8 | 757.5 |

这些指标彼此重叠，不能相加。驱动分配包含张量、缓存和 MPS/MPSGraph 分配，
见 [PyTorch 定义](https://docs.pytorch.org/docs/2.8/generated/torch.mps.driver_allocated_memory.html)。
逻辑存储也不等于底层实际分配，尤其 INT4 的对齐、打包和其他分配会增加占用。
本实验没有把进程剩余 footprint 精确拆分到 Python 对象和各个框架。

### 为什么只有几百 MiB 活跃张量，却接近 2 GiB 总占用

PyTorch 2.8 的 MPS 分配器在统一内存设备上，满足其大分配条件时会建立
**1 GiB 的 Metal heap**。实际分配日志记录了一个 **12.28 MiB 的 buffer**
触发新的 **1024 MiB heap**，随后其他 buffer 复用这个 heap。
这不是模型多加载了一份完整权重。
证据见 [日志摘录](mps-allocator-excerpt.txt) 和
[MPSAllocator.h](https://github.com/pytorch/pytorch/blob/v2.8.0/aten/src/ATen/mps/MPSAllocator.h)、
[MPSAllocator.mm](https://github.com/pytorch/pytorch/blob/v2.8.0/aten/src/ATen/mps/MPSAllocator.mm)。

推理还有与权重位宽无关的中间张量。捕获的一个注意力输出是
`[4, 1, 1740, 1740]` FP32，单个约 **46.2 MiB**；较短块为约 11.55 MiB。
注意力矩阵按总帧数的平方增长，而总帧数包含参考音频和生成音频。
上游部分激活显式转 FP32，MPS autocast 的 softmax 也保留 FP32。
此次 2566 次量化线性层调用中，2026 次输入来自 FP32 上游，随后转为 FP16。
因此 W4A16/W8A16 不能理解为全部激活都只有 4/8/16 bit。

### 缓存释放的系统读数有延迟

empty_cache 之后驱动计数立即下降约 1 GiB，但进程 footprint 的立即读数只小幅变化。
等待约 1 秒后，INT8 footprint 从 1883 MiB 降到 795 MiB，INT4 从 1844 MiB
降到 758 MiB。之前报告只观察了立即读数，低估了缓存释放对空闲占用的影响。
释放缓存降低请求后的占用，不能降低已经发生的历史峰值；下次较大请求仍可能
重新分配大 heap。是否每次清缓存需要在空闲内存与后续重新分配开销之间权衡。

另做分配器机制对照：同一短文本 speed 1 时生成 3.68 秒音频，驱动分配约
1240 MiB，累计峰值 footprint 1721 MiB，并出现 1 GiB heap；speed 1.5 时
生成 2.45 秒音频，驱动分配约 276 MiB，峰值 footprint 761 MiB，没有出现
该 heap。这是改变音频长度后的机制验证，不是相同输出的性能比较，也不表示
所有短句都能保证低于这个值。

## INT4 为什么慢

| 长句耗时 | INT8 | INT4 |
|---|---:|---:|
| 参考特征提取 | 0.003 秒 | 0.002 秒 |
| ZipVoice 模型（两个块合计） | 2.521 秒 | 4.989 秒 |
| Vocos 解码（两个块合计） | 0.042 秒 | 0.102 秒 |
| 总耗时 | 2.583 秒 | 5.105 秒 |

约 98% 的额外时间来自 ZipVoice。相同包装器、输入形状下，直接调用原生
矩阵算子也出现差距：输入 `M=1740, N=1024, K=512` 时，INT8 约
**0.666 ms**，INT4 约 **3.528 ms**；其他主要大矩阵上相差约 4–5.5 倍。
独立 INT4 进程中的重复微基准得到类似结果，排除了单次模型加载或音频 I/O
导致差距的解释。M=1 的小输入对照差距消失，部分测量 INT4 还更快。

具体原因可从当前版本的原生源码解释：

- INT8 对 `M >= 12` 采用大矩阵内核，沿 M/N/K 分块，使用共享内存和
  SIMD-group 矩阵乘加，让多行输入复用权重块。
- INT4 内核按每行的小输出块执行，解包 nibble，并逐组应用 scale/zero；
  当前路径没有采用 INT8 大矩阵内核的跨行分块方式。
- 本模型 **2502 / 2566 ≈ 97.5%** 次线性调用的 M 至少为 12，典型 M
  为数百到数千，而不是自回归单 token 推理常见的 M=1。
- 两者是低位宽权重存储，矩阵运算仍使用浮点计算。INT4 减少读取字节，并没有
  按位宽比例减少乘加次数；解包与 metadata 处理还会增加工作。

出处：
[Quantized.mm 的调度](https://github.com/pytorch/pytorch/blob/v2.8.0/aten/src/ATen/native/mps/operations/Quantized.mm)、
[Quantized.metal 的内核](https://github.com/pytorch/pytorch/blob/v2.8.0/aten/src/ATen/native/mps/kernels/Quantized.metal)。
这是 PyTorch 2.8 MPS 路径与该模型工作负载的结果，不能推广成 INT4 总是更慢。
未使用 GPU 性能计数器，因此没有进一步量化各个 shader 的硬件占用率。

## 优化方向

1. 内存优先调整参考音频长度和每块生成帧数，减少注意力矩阵，尝试避免触发大
   heap。当前按标点拆句加最小字符数，没有严格的最大帧数限制。
2. 空闲时清理 MPS 缓存，可以降低常驻占用；不能作为降低推理峰值的保证。
3. 现有 INT4 比 INT8 少约 42 MiB 运行时总占用，却让长句耗时翻倍，不适合
   因为位宽低就直接作为默认。要兼顾速度，需要适合大 M 的 INT4 矩阵内核，
   或按层/形状混用 FP16 与低位宽路径，并重新评估音质。
4. 注意力优化可能改善峰值，但上游包含相对位置和多处复用的自定义注意力权重，
   不能把替换为 SDPA/Flash Attention 当作直接开关。

## 复现

```bash
models/.venv/bin/python scripts/profile_quantization.py int8 \
  --reference reference.wav --reference-text '参考音频的准确转录'
models/.venv/bin/python scripts/profile_quantization.py int4 \
  --reference reference.wav --reference-text '参考音频的准确转录'

# 仅检查短句的分配器日志；日志写入 stderr
models/.venv/bin/python scripts/profile_quantization.py int8 --allocator-only \
  --reference reference.wav --reference-text '参考音频的准确转录'
```

脚本只在临时 worker 副本中插入实验量化与探针，结果默认位于
`dist/quantization-profile/<mode>/`；`--output` 可调整目录。

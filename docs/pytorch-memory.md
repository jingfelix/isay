# PyTorch 内存实测

2026-10-13 已将 isay 合成后端切换为原始 FP32 PyTorch ZipVoice-Distill + Vocos。
Go CLI 通过 JSON Lines 调用一个 Python worker；`serve` 会常驻这个进程，复用模型。
新版二进制不链接 sherpa-onnx / ONNX Runtime。旧 ONNX 模型文件保留在本机，
新版推理不加载它们。

## 环境和方法

- Apple M4，24 GiB 内存，macOS 15.6.1。
- Python 3.11.14，PyTorch / torchaudio 2.8.0，FP32，无 k2 / torch.compile。
- ZipVoice 上游代码固定在 `2f7326fbfe999a3ad179e3f1af82a424d4a62819`。
- 模型固定在 Hugging Face `889dd609a42f0de9cf9aac335eae42677becb1b9`；
  Vocos 固定在 `0feb3fdd929bcd6649e0e7c5a688cf7dd012ef21`。
- 权重约 520 MiB。4 个推理步，4 个线程，speed 1，min-chars 10。
- 同一份 5.88 秒、48 kHz、16-bit、单声道参考录音及准确转录。
- 短文本为“你好，这是由 isay 生成的一段语音。”；长文本为本次对话之前
  ONNX 实验使用的同一段内存测试文本，完整内容在原始 JSON 中。

每个设备启动一个全新的 Python 进程，依次记录运行时导入、模型就绪、短句第一次、
短句第二次、长句第一次、长句第二次。测量直接针对真实 worker，包含 Python、
PyTorch、权重、推理和声码器。Go 父进程不在表内；实际 daemon 测试中父进程
RSS 约 9 MiB。peak RSS / peak footprint 是该进程自启动以来的累计最高值，
不是减去模型常驻内存后的增量。

CPU 和 MPS 都生成了有效的 24 kHz、16-bit、单声道 WAV，短句 3.68 秒，长句
16.23 秒。音频格式、非空、有限数值和非静音检查通过；本次没有做主观音质评分。

## 测量结果

所有内存单位均为 MiB，1 MiB = 1024² bytes。

| 阶段 | CPU 峰值 RSS | CPU 峰值 footprint | MPS 峰值 RSS | MPS 峰值 footprint |
|---|---:|---:|---:|---:|
| Python / 推理模块导入后 | 306.7 | 237.1 | 287.8 | 229.2 |
| 模型就绪 | 468.6 | 370.6 | 415.5 | 909.8 |
| 短句第一次 | 1182.0 | 425.1 | 613.9 | 2113.9 |
| 短句第二次 | 1189.0 | 425.1 | 630.9 | 2131.0 |
| 长句第一次 | 1573.8 | 560.8 | 730.5 | 2234.7 |
| 长句第二次 | **1619.7** | **560.8** | **732.9** | **2236.7** |

这组工作负载下，CPU 峰值 RSS 为 **1.58 GiB**；MPS 的峰值 footprint 为
**2.18 GiB**。MPS 的 GPU / 驱动分配没有完整体现在 RSS 内，不能据 733 MiB
RSS 认为 MPS 总共只用了这么多内存。

模型刚加载后，CPU 当前 RSS / footprint 为 468.6 / 318.1 MiB；MPS 为
415.5 / 909.5 MiB。长句第二次完成后，CPU 当前 RSS / footprint 为
1619.7 / 378.2 MiB；MPS 为 732.9 / 2236.7 MiB。保留的运行时和设备缓存会让
常驻内存高于刚加载时的值。

| 阶段 | CPU 合成耗时 | MPS 合成耗时 |
|---|---:|---:|
| 短句第一次 | 2.70 秒 | 6.79 秒 |
| 短句第二次 | 2.51 秒 | 0.75 秒 |
| 长句第一次 | 6.84 秒 | 4.08 秒 |
| 长句第二次 | 6.98 秒 | 2.05 秒 |

耗时覆盖 worker 的参考音频处理、生成、声码器和保存，不包含 Python 导入和模型
加载。MPS 第一次需要额外准备运算，热启动明显更快；另一次全新进程复测的 MPS
短句为 1.76 / 1.59 秒、长句为 2.71 / 2.26 秒，说明首次耗时和短句延迟存在波动。

## 内存统计的区别

RSS 使用 `resource.getrusage(...).ru_maxrss` 和 macOS `proc_pid_rusage`。
它包含驻留的共享库页、文件映射页等。FP32 权重通过 safetensors / mmap 加载，
其中干净的文件页可以由系统回收；刚加载时也不一定已经触碰所有权重页。

physical footprint 来自 `rusage_info_v4.ri_phys_footprint`，峰值来自
`ri_lifetime_max_phys_footprint`。这是 macOS 对该进程的另一种内存计费口径，
对共享页、文件页和设备内存的处理与 RSS 不同。CPU 的 560.8 MiB footprint
不能当作全部驻留内存；同样，MPS 的 RSS 不能代替包含设备分配的 footprint。
两列需要一起看，不相加。

MPS 长句之后，PyTorch 当前张量约 522 MiB，驱动分配约 1642 MiB。
驱动值已经包含这些张量，还包括缓存和 MPS / MPSGraph 分配，两者也不能相加。
见 [PyTorch 的驱动内存定义](https://docs.pytorch.org/docs/2.8/generated/torch.mps.driver_allocated_memory.html)。

## 缓存实验

单独重复 MPS 测试后执行 `torch.mps.empty_cache()`：

| 指标 | 清理前 | 清理后 |
|---|---:|---:|
| MPS 驱动分配 | 1642.5 MiB | 602.5 MiB |
| 当前 RSS | 520.2 MiB | 520.2 MiB |
| 当前 footprint | 2247.0 MiB | 2239.0 MiB |

清理释放了约 1040 MiB 的未使用缓存计数，但立即读取的 macOS footprint 变化很小，
累计峰值也不会下降。后续 [运行时分析](runtime-profile.md) 发现系统读数有延迟：
量化实验中等待约 1 秒后，footprint 下降约 1 GiB。上表只描述立即读数，不能
据此判断空闲时缓存释放无效；后续较大请求仍可能重新分配这些内存。
生产 worker 保留缓存以便复用，脚本通过 `--release-cache` 可重复实验。
[empty_cache 官方说明](https://docs.pytorch.org/docs/2.8/generated/torch.mps.empty_cache.html)
仅承诺释放缓存分配器中未使用的缓存。

## 已采用的内存措施

- 模型在 meta 设备上构建，以 `load_state_dict(assign=True)` 装入 safetensors，
  避免先随机初始化另一份完整 FP32 权重；Vocos 权重也通过 mmap 加载。
  上游位置编码中未注册的 meta 缓存会清空，在真实输入设备上重建。
- 全部推理使用 `eval()` 和 `torch.inference_mode()`，不建立训练梯度图。
- 按标点和 `--min-chars` 分块，逐句生成、解码并写入 WAV，不保留整个文档的
  所有中间特征和设备波形。单个非常长的句子或参考音频仍会增加峰值。
- `serve` 复用同一模型，每次请求串行执行。取消请求会终止 Python worker，
  下一次请求重新加载，避免取消后仍有后台推理占用内存。

meta / mmap / assign 的用法参考
[PyTorch 的加载教程](https://docs.pytorch.org/tutorials/recipes/recipes/module_load_state_dict_tips.html)。

## 与之前 ONNX 实测的关系

同机此前 INT8 ONNX 的 CPU 长句峰值 RSS 约 1.00 GiB、footprint 约 0.86 GiB；
Core ML 长句 RSS 约 2.42 GiB、footprint 约 1.86 GiB。此次 PyTorch CPU 的 RSS
更高、footprint 更低；MPS 的 footprint 高于此前 Core ML。统计口径、内存映射、
量化、文本处理和输出长度存在差别：此前长句输出约 14 秒，此次为 16.23 秒。
这些样本不能证明 PyTorch 全面比 ONNX 省内存。

当前 `--provider auto` 在这台机器选择 MPS，适合复用模型后的速度优先场景。
`--provider cpu` 可避免 MPS / Metal 分配，但完整驻留内存仍须看 RSS。
FP16 补充实验见文末；后续 [INT8 / INT4 量化实验](pytorch-quantization.md)
已有独立结果。更长输入未在本次验证中启用。

## 复现和验证

```bash
make build
./bin/isay setup
models/.venv/bin/python scripts/benchmark_memory.py \
  --reference reference.wav \
  --reference-text '参考音频的准确转录' \
  --output dist/memory-benchmark

# 额外观察 MPS 缓存释放
models/.venv/bin/python scripts/benchmark_memory.py \
  --devices mps --release-cache \
  --reference reference.wav \
  --reference-text '参考音频的准确转录' \
  --output dist/memory-benchmark-cache
```

便于审阅的原始字节计数与参数存于
[pytorch-memory-results.json](pytorch-memory-results.json)。本机完整结果、日志和
输出 WAV 在忽略的 `dist/memory-benchmark/`、`dist/memory-benchmark-cache/`。

验证包括 Go / Python 单元测试、Go race 检查和 vet；CPU 与 MPS 真实合成；
实际 CPU daemon 连续请求复用同一个 PID、无效 WAV 错误后继续合成、失败时保护
原输出，以及关闭后清理 socket 和 Python 子进程。没有触发麦克风录音或扬声器播放。


## FP16 补充实验（2026-10-14）

在同一台 M4 / 24 GiB 上，用相同参考录音、文本、4 步和4线程分别启动新的进程。
仅在临时 worker 副本中改变精度，生产 CLI 的默认 FP32 未改变。

| 模式 | 权重占用 | 模型就绪时当前 footprint | 短句阶段峰值 footprint | 长句阶段峰值 footprint |
|---|---:|---:|---:|---:|
| FP32 权重与计算 | 519.7 MiB | 0.90 GiB | 2.09 GiB | **2.21 GiB** |
| FP32 权重 + FP16 autocast | 519.7 MiB | 0.90 GiB | 2.40 GiB | **2.55 GiB** |
| FP16 权重 + FP16 autocast | 259.8 MiB | 0.60 GiB | 1.85 GiB | **1.97 GiB** |

表中峰值是包含加载和推理的累计 macOS physical footprint，覆盖 Python / PyTorch
及 Metal 设备分配，不含约 9 MiB 的 Go 父进程。短句和长句各推理两次，输出分别
为 3.68 秒和 16.23 秒。第三种模式中，全部模型参数已确认为 torch.float16，
权重恰好减半；总峰值只降低约 **11%**。MPS 驱动分配在长句后由 FP32 的
1.60 GiB 降至第三种模式的 1.35 GiB。

这里的 FP16 是混合精度计算：上游显式 FP32 的非线性、噪声/求解器及其他操作
保留原实现。Vocos 最后一层的输出转回 FP32，再构造 complex64 系数并执行逆 FFT，
其 ISTFT 窗也保留 FP32。不能把这些结果称为所有算子均以 FP16 运行。

开启 autocast 而保留 FP32 权重时，测到驱动分配约 1.91 GiB，反而高于 FP32。
autocast 引入的转换及缓存可能抵消部分中间数据的节省；本实验没有逐项归因，
但结果表明单独开启 autocast 不保证降低内存。权重转为 FP16 后节约的主要是
约 260 MiB 的权重，其他运行时、缓冲与缓存仍然占据大部分 footprint。

三种模式的长句第二次合成分别耗时 2.41 / 2.58 / 2.63 秒，在这组样本中没有
测到 FP16 的速度优势。所有音频均通过非空、有限数值和非静音检查；未做主观
听感、识别准确率或声音相似度评测，不能据此保证音质一致。

原始数据见 [pytorch-fp16-results.json](pytorch-fp16-results.json)。本机输出音频、
实验脚本副本和每种模式的原始数据位于 `dist/fp16-experiment/`。

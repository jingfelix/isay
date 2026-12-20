# PyTorch MPS INT8 / INT4 实验

2026-10-14 在 Apple M4 / 24 GiB、macOS 15.6.1、PyTorch 2.8.0 上验证了
W8A16 和 W4A16。两种模式都成功使用 MPS 生成真实语音 WAV。

这是一套独立、可复现的实验，没有改变 isay CLI 的默认 FP32 后端。当前评估
证明推理能执行、音频非空且数值有效，没有证明量化后的清晰度或克隆音色符合要求。

## 实现与覆盖

`scripts/quantized_linear.py` 使用已安装 PyTorch 的原生 MPS 算子：

- INT8：`torch._weight_int8pack_mm`，每输出通道对称量化，FP16 输入与输出。
- INT4：`torch._convert_weight_to_int4pack` + `torch._weight_int4pack_mm`，
  每 32 个输入权重一组的仿射量化，FP16 scale / zero，FP16 输入与输出。
- 输入、输出维度按原生算子约束补零，计算后裁去额外输出。INT4 两个 4-bit
  值先打包到一个 byte，再转换为原生算子的 packed layout。
- 量化前的完整 FP32 权重不会在每次 forward 中重新展开或常驻 GPU。
- 除普通 `Linear` 外，也适配了 ZipVoice 的 `ActivationDropoutAndLinear`，
  保留其 Swoosh 激活，并使用量化线性算子替换末尾的矩阵乘法。

ZipVoice 和 Vocos 合计转换了 **289 个普通线性层、100 个自定义融合线性层**，
压缩 **135,150,336 / 136,233,318 ≈ 99.2%** 的原始参数。卷积、embedding、
偏置及少量其他参数保留 FP16，非线性和上游显式 FP32 操作保留原实现。
Vocos 最后线性层输出转回 FP32，之后用 complex64 系数和 FP32 窗执行逆 FFT。
这里是权重量化，不能称为所有算子和中间数据都采用 INT8 / INT4。

之前检查到 MPS 缺少通用 `aten::_int_mm`，这不等于缺少 INT8 权重专用算子。
这次直接验证了 `_weight_int8pack_mm` 能在 MPS 上工作，无 CPU 推理回退。
原生实现和测试见
[PyTorch 2.8 MPS Quantized.mm](https://github.com/pytorch/pytorch/blob/v2.8.0/aten/src/ATen/native/mps/operations/Quantized.mm)
和 [对应测试](https://github.com/pytorch/pytorch/blob/v2.8.0/test/test_mps.py)。

## 相同输入的测量结果

参考音频仍是 5.88 秒 mono PCM16 / 48 kHz；目标为同一组中文短句和长句。
4 个推理步、4 个线程、speed 1、min-chars 10。每个量化模式独立启动进程，
短句和长句各合成两次，输出分别为 3.68 秒和 16.23 秒。
量化初始化后 synchronize / empty_cache，清除打包时的未使用临时缓存。

| 模式 | 权重相关存储 | 总峰值 physical footprint | 长句第二次合成 |
|---|---:|---:|---:|
| FP32 对照 | 519.7 MiB | 2.21 GiB | 2.41 秒 |
| FP16 权重 + 混合精度对照 | 259.8 MiB | 1.97 GiB | 2.63 秒 |
| INT8 权重 + FP16 混合精度 | **132.3 MiB** | **1.85 GiB** | **2.71 秒** |
| INT4 权重 + FP16 混合精度 | **82.9 MiB** | **1.83 GiB** | **5.36 秒** |

量化存储数值是模型 parameters + buffers 的逻辑字节总和，包含 packed 权重、
补零、量化 metadata、偏置和其他未量化张量；不是磁盘上原始 checkpoint 的大小。
浮点对照统计参数，少量浮点 buffer 未计入其权重列。底层 GPU 分配还有对齐等开销：
模型刚就绪时，INT8 / INT4 的 MPS 张量分配分别为约 132.3 / 109.0 MiB。

峰值包括 Python / PyTorch 和 MPS / Metal，从进程启动累计统计；不包括约
9 MiB 的 Go 父进程。计量方式与 [内存报告](pytorch-memory.md) 一致。
浮点对照来自当天的相同输入实验；时延是样本测量，不是稳定性能承诺。

INT8 和 INT4 都显著压缩权重，但总峰值相较 FP32 分别只减少约 16% / 17%。
两种量化的总峰值只差约 **26 MiB**；INT4 长句耗时接近 INT8 的两倍。
初始化时的当前 footprint 分别约 495 / 464 MiB，推理后则分别约 1891 /
1862 MiB。运行缓冲和缓存仍然占据大部分内存。

进一步的 [运行时内存与 INT4 性能分析](runtime-profile.md) 记录了活跃张量、
1 GiB Metal heap 的实际分配日志、延迟缓存释放效果，以及对应输入形状的
原生算子微基准，解释了总内存变化小和 INT4 减速的原因。

## 验证与限制

原生算子的独立矩阵检查覆盖了 2D 权重、3D 输入和不满足对齐约束的尺寸。
在随机小矩阵上，INT8 相对 RMSE 约 0.5–0.6%，INT4 约 7–8%。
所有实际输出的格式、长度、有限值和非静音检查通过。

没有做主观听感、ASR 准确率、声音相似度评测或校准训练。尤其是覆盖几乎全部
线性权重的 INT4，需要评估哪些敏感层应保留更高精度。更低的位宽不保证速度更快，
该实验目前也不支持把 MPS 总内存压到权重文件的大小。

使用的是 PyTorch 2.8 私有算子；其他版本的行为需要重新验证。实验只支持 MPS
推理，未实现 CPU / CUDA 分支，也未导出供生产 CLI 直接加载的量化 checkpoint。

## 复现

```bash
# 原生 packed 算子形状与补零检查
models/.venv/bin/python scripts/quantized_linear.py

models/.venv/bin/python scripts/benchmark_quantization.py int8 \
  --reference reference.wav \
  --reference-text '参考音频的准确转录'

models/.venv/bin/python scripts/benchmark_quantization.py int4 \
  --reference reference.wav \
  --reference-text '参考音频的准确转录'
```

脚本在临时 worker 副本中替换模型加载后的设备放置步骤，并检查目标表达式唯一，
防止 loader 改动后静默跳过量化。无需安装 TorchAO 或修改 Python 环境。
输出和日志可放在 `dist/quantization-experiment/`；`--output` 可改目录。
审阅用原始数据见 [pytorch-quantization-results.json](pytorch-quantization-results.json)。

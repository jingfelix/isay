# 完整 MLX ZipVoice 推理的峰值内存

2026-10-14，Apple M4 / 24 GiB，macOS 15.6.1，Python 3.11.14，MLX 0.32.3。

已完成实验性 ZipVoice-Distill + 24 kHz Vocos 的 MLX 移植和离线权重转换，
运行进程包含文本前处理、参考音频重采样/mel 提取、四步 Euler 采样与声码器，
没有导入 torch 或 torchaudio。不是仅测一个矩阵算子。
CLI 的默认 PyTorch 后端没有改动。

后续已逐项测试 FP16 计算、算子融合、相对位置视图等优化，INT4 的快速方案
峰值约 498–502 MiB，省内存方案约 447–458 MiB，详见
[MLX 优化报告](mlx-optimizations.md)。下面保留原始移植（`--preset legacy`）的测量，
便于区分优化前后的结果。

结论：逐层求值并关闭空闲缓存时，当前长句 **INT4 总进程峰值约 700 MiB**，
INT8 约 771 MiB，FP16 约 877 MiB。直接使用默认缓存及按 ODE 步求值的
移植路径，INT4 则达到约 3.4 GiB；换框架本身不保证降低峰值。

## 相同输入下的结果

沿用此前 5.88 秒 mono PCM16 / 48 kHz 参考录音、同一准确转录及中文文本。
4 个推理步、speed 1、t_shift 0.5、guidance 3、min_chars 10。
短句生成 3.68 秒音频，长句分两块生成 16.2347 秒，共 389632 个样本，
与之前 PyTorch 测量一致。每种模式使用全新进程，短句、长句各重复两次。

以下峰值为 **macOS 整个 Python 进程的 physical footprint**，包含运行时与
Metal 内存，按启动以来的历史峰值读取。不是权重大小，也不是仅 MLX 的
张量计数；不含 Go 父进程。离线转换在另一个进程完成，不计入运行峰值。

### 逐层求值、禁用空闲缓存

| 模式 | 模型逻辑存储 | 短句阶段峰值 | 长句阶段峰值 | 长句第二次耗时 |
|---|---:|---:|---:|---:|
| FP16 | 259.8 MiB | 677.8 MiB | **876.7 MiB** | 1.760 秒 |
| INT8 / W8A16 | 147.4 MiB | 566.6 MiB | **770.8 MiB** | 1.857 秒 |
| INT4 / W4A16 | 82.8 MiB | 496.3 MiB | **699.5 MiB** | 1.836 秒 |

长句的 MLX 活跃张量分配器峰值分别约 619.6、512.2、447.4 MiB。
它只统计活跃分配，与上表总进程峰值不能相加，也不能替代总峰值。
清缓存后等待 1 秒，三个进程当前 footprint 分别约 518.8、411.2、340.0 MiB。
最终清理代码后又独立复测 INT4，峰值 701.7 MiB，与首次 699.5 MiB 一致。

### 为什么 83 MiB 权重仍对应约 700 MiB 峰值

后续在全新 INT4、逐层求值、无缓存进程中检查加载阶段与每块采样/解码阶段。
以下是各阶段的进程总 footprint，不能相加：

| 阶段 | 当前 footprint |
|---|---:|
| 导入 Python/MLX/NumPy/SciPy 等运行库后 | 130.1 MiB |
| 模型就绪后 | 222.2 MiB |
| 首次中文分词后 | 282.9 MiB |
| 完成长句、空闲时 | 338.3 MiB |

该进程历史峰值为 695.9 MiB，接近此前 699.5–701.7 MiB。
只加载词典、未执行神经网络时，第一次中文分词就增加约 60.7 MiB，
说明进程常驻开销还包含 jieba 词典和 Python 对象。
推理后的其他增长包含框架、Metal 初始化及主机分配，本实验未逐项精确归属。

按阶段重置 MLX 峰值计数后，大块 ZipVoice 采样的活跃分配峰值为
447.4 MiB，Vocos 解码为 229.6 MiB；不能把这两个不同时段的峰值相加。
模型等常驻 MLX 分配约 84.9 MiB，因此大块采样额外活跃分配约 362.5 MiB。
这个峰值不是空闲缓存，缓存计数保持为 0；也不是载入另一份完整 FP32 权重。

实际注意力输出最大形状为 `[4, 1, 1740, 1740]`、FP16，逻辑大小约
23.1 MiB。对应相对位置 score 为 `[4, 1, 1740, 3479]`，逻辑大小约
46.2 MiB。代码还执行 padding、相对位置重排、加法、mask、softmax，
同时有前馈、卷积和残差分支，存在多份工作缓冲与格式转换。
逻辑张量可能共享底层存储，不能把每个 `.nbytes` 简单相加当成实际峰值。
逐层求值只限制层之间的图生命周期，没有消除一层内部的这些中间分配。

本实现的 INT4 是权重量化，激活仍是 FP16，部分运算内部为 FP32；
位宽不会自动把注意力矩阵或临时缓冲也压到 4 bit。
进一步减少峰值应针对注意力中间缓冲及每块总帧数；减少常驻占用则应检查
分词库与运行时依赖。原始分项数据见
[mlx-memory-breakdown-results.json](mlx-memory-breakdown-results.json)。

### 逐层求值、缓存目标 128 MiB

| 模式 | 两轮测量的长句峰值 | 单独复测的长句第二次耗时 |
|---|---:|---:|
| FP32 | 1375–1380 MiB | 2.176 秒 |
| FP16 | 997–1011 MiB | 1.763 秒 |
| INT8 | 873–889 MiB | 1.773 秒 |
| INT4 | 813–816 MiB | 1.793 秒 |

第一轮部分量化时段与数值对照进程重叠，因此耗时采用之后独立进程复测的数据。
MLX 的缓存限制是回收策略，实际缓存读数会略超出目标，不是严格总内存上限。
关闭缓存的这组长句耗时并没有出现很大的代价，但不同请求形状与使用频率下的
结果仍需测量；这些都是样本耗时，不是稳定性能保证。

### 按 ODE 步求值、默认缓存

| 模式 | 长句总峰值 | 长句第二次耗时 |
|---|---:|---:|
| FP32 | 5435 MiB | 1.858 秒 |
| FP16 | 3803 MiB | 1.481 秒 |
| INT8 | 3535 MiB | 1.638 秒 |
| INT4 | 3485 MiB | 1.557 秒 |

该路径虽然每个 ODE 步都会求值，但仍先构建整个 Zipformer 的延迟执行图。
一个步里的各层中间结果加上无约束缓存会大幅增加峰值。逐层求值让分配器更早
复用缓冲；限制或关闭空闲缓存则避免历史请求的大量缓冲继续保留。
长句第二次结束时，默认路径的 INT4 空闲缓存计数约 3123 MiB。

## 数值验证与量化覆盖

原始 ZipVoice 890 个张量、Vocos 81 个必要张量全部严格匹配名称和形状加载。
Vocos 的 mel 前处理专用 checkpoint buffer 不属于解码模型，改由独立前处理
实现；卷积权重从 Torch 的 O/I/K 布局离线转换到 MLX 的 O/K/I。
保留当前 ZipVoice 的 Euler 更新公式，修正参考 LuxTTS MLX 实现的采样差异。

对照使用固定保存的初始噪声和 PyTorch CPU 特征，不依赖不同框架的随机 seed
产生相同噪声。FP32 与 PyTorch 的对照结果：

- 重采样相对 RMSE 约 1.0e-7；参考 mel 特征约 2.3e-6。
- 文本编码约 4.1e-7，完整四步采样特征约 1.0e-5。
- 声码器波形相对 RMSE 约 2.1e-4，余弦相似度约 0.99999998。
- 中文、英文、数字混合的 5 组 tokenizer 结果完全一致；奇数/偶数长度和
  padding mask 的 decoder 检查通过。

逐层求值和缓存策略变化前后，四种模式长句输出的 **PCM16 样本完全一致**；
关闭缓存的 FP16、INT8、INT4 也与保留缓存的对应输出完全一致。

INT8/INT4 转换 289 个普通 Linear 和 100 个融合激活线性层，覆盖
135150336 个原始权重元素，与之前 MPS 实验的线性权重覆盖相同。
MLX 两种位宽都使用 group32 affine，而此前 MPS INT8 使用 per-row symmetric，
因此 INT8 metadata 更多，存储约 147 MiB 而非此前 132 MiB，量化误差也不相同。
不量化 embedding 与卷积；低位宽线性层输入/输出为 FP16，归一化、部分激活
内部和 FFT 保留 FP32 运算。

FP16 四步采样相对 FP32 的特征 RMSE 约 1.9%，INT8 约 8.2%，INT4 约 27.2%。
这里验证了移植正确性、有限值、音频长度和非静音输出，没有完成 ASR 准确率、
主观听感或克隆音色评估，不能把量化误差等同于可接受的音质。
因此 FP16 是适合先做完整音质验收的路径，INT4 仍属于内存实验。

## 转换产物与复现

当前原生 checkpoint 位于 `models/mlx-zipvoice/{fp32,fp16,int8,int4}/`，
每种模式包含 `zipvoice.safetensors`、`vocos.safetensors` 和转换 metadata。
INT4 两个文件合计约 83 MiB，可直接加载 packed 权重；运行时不必先加载
完整 FP32 权重再量化。模型和 Python 环境目录由现有 `.gitignore` 排除。

已配置独立 `models/.mlx-venv`。新机器复现时：

```bash
uv venv --python models/.venv/bin/python models/.mlx-venv
uv pip sync --python models/.mlx-venv/bin/python scripts/mlx-requirements.txt \
  --require-hashes -f https://k2-fsa.github.io/icefall/piper_phonemize.html

# 仅这一步离线读取原始 Vocos .bin 需要已有的 Torch 环境
models/.venv/bin/python scripts/extract_mlx_weights.py
models/.mlx-venv/bin/python scripts/convert_mlx_weights.py fp16
models/.mlx-venv/bin/python scripts/convert_mlx_weights.py int8
models/.mlx-venv/bin/python scripts/convert_mlx_weights.py int4

# 完整推理：与表格相同的逐层求值、无空闲缓存配置
OPENBLAS_NUM_THREADS=1 models/.mlx-venv/bin/python scripts/benchmark_mlx_memory.py \
  --modes fp16,int8,int4 --eval-boundary layer --cache-limit-mib 0 \
  --reference reference.wav --reference-text '参考音频的准确转录' \
  --output dist/mlx-memory-no-cache
```

移植参考代码的版本、许可证及修改说明见 `scripts/mlx_zipvoice/NOTICE`。
原始测量、checkpoint/参考录音 SHA256 和数值对照见
[mlx-memory-results.json](mlx-memory-results.json)。测量脚本使用
`proc_pid_rusage` 的原生历史峰值，并额外以目标 10 ms 间隔采样；
采样到的瞬时值仍可能漏掉更短的峰值。这里只验证了单请求、单进程、M4 上的
这组输入，更长的单块音频和并发请求仍可能提高峰值。

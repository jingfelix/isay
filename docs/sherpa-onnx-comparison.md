# sherpa-onnx 与 MLX 的本机对照

2026-10-14，Apple M4 / 24 GiB，macOS 15.6.1。
保留的原版 Go 二进制重新跑了 CPU / Core ML provider，没有替换当前 CLI。
二进制由提交 `b2c6d26f1b785ee1934be9bccfa17f691508331e` 构建，
`vcs.modified=false`，使用 sherpa-onnx-go 1.13.4。模型为原来下载的
`sherpa-onnx-zipvoice-distill-int8-zh-en-emilia` 与 `vocos_24khz.onnx`。

## 实测结果

同一 5.88 秒参考录音、准确转录、中文短句/长句，4 步、4 线程、speed 1、
min_chars 10。每种 sherpa provider 启动独立常驻 daemon，短句两次、长句
三次，热运行取 `long_2` / `long_3` 中位数。GPU 测试依次执行，没有并行。
同时补测 MLX FP32：空闲缓存上限 0、逐层求值，以及相对位置视图和注意力
概率的求值边界。FP32 方案没有使用 FP16 转换或半精度算子融合。

| 方案 | 峰值 footprint MiB | 热运行长句秒 | 输出音频秒 | 热运行 RTF |
|---|---:|---:|---:|---:|
| sherpa-onnx INT8 / CPU | **878.0** | **3.439** | 13.96–14.13 | **0.2448** |
| sherpa-onnx INT8 / Core ML | **1880.8** | **3.944** | 13.67–14.26 | **0.2828** |
| MLX FP32 / 逐层求值、无缓存 | 1249.8 | 2.355 | 16.23 | 0.1450 |
| MLX FP32 / 加位置视图与注意力求值 | **1061.1** | **2.261** | 16.23 | **0.1392** |
| MLX FP16 / fast | **678.8** | **1.494** | 16.23 | **0.0920** |
| MLX FP16 / low-memory | **638.8** | **1.517** | 16.23 | **0.0934** |

RTF 为合成耗时 / 输出音频时长，越低越好。MLX FP16 fast 的端到端耗时
相对 sherpa CPU / Core ML 为约 2.30 / 2.64 倍速度；按 RTF 折算为
约 2.66 / 3.07 倍。FP16 fast 的 footprint 分别少约 23% / 64%。
本机此次 Core ML 的耗时与内存都高于 CPU provider，不能仅凭 provider 名称
认为整张网络已获得 Apple GPU 加速。本轮没有记录 ORT 各节点的实际执行设备。

FP32 视图方案相对同轮 MLX FP32 基线少约 189 MiB，耗时小幅减少；短句和
长句的 PCM16 均逐样本完全一致。它相对 sherpa CPU 使用更多峰值内存，但
此次端到端合成更快，保留浮点权重与计算。

内存是 TTS 进程自身的 macOS 历史峰值 physical footprint。sherpa 包含
Go / C++ / ONNX Runtime，MLX 包含 Python / 文本前处理 / MLX / Metal。
测量用的 Python 父进程不计入 sherpa 数值；MLX 的 Go 父进程未接入实验。
两者均包含本方案的推理运行时，但进程边界不同，不能理解成只比较 GPU 张量。
sherpa RSS 峰值以 10 ms 采样，约 CPU 1212 MiB / Core ML 2903 MiB；它们
不等同于 native 历史最大 RSS，footprint 峰值则来自系统原生累计计数。

## 配置差异与精度边界

这是实际部署方案的比较，尚不是完全统一条件的单算子或同权重后端比较。
旧 sherpa 配置的 debug dump 与 1.13.4 源码确认了以下差异：

- sherpa 使用官方 INT8 encoder / decoder 与浮点 Vocos，三个 ONNX 文件
  合计 **175.8 MiB**；MLX FP16 权重约 **259.8 MiB**，FP32 约 **519.7 MiB**。
  更小的模型文件没有自动得到更低的运行峰值。
- sherpa 默认 `guidance_scale=1`；当前 PyTorch / MLX 路径为 3。
- sherpa 每次请求默认 `silence_scale=0.2`，生成后缩短静音；MLX 保持原波形，
  没有相同后处理。输出时长不同包含这项影响，不能全部归因于分词或量化。
- sherpa 使用 native lexicon / espeak 前端和 kaldi-native-fbank 特征；MLX
  移植原 Emilia 前端及参考重采样/mel 逻辑。随机噪声也未在两方案间固定。
- sherpa 热运行输出长度每次变化，不能直接对 WAV 做逐样本量化误差比较。

这些差异使 RTF 也只能作为当前方案的吞吐参考：后处理缩短的音频不是模型
实际处理帧数的严格度量。同样，不能据此把所有速度差异归因于 MLX 或精度。
上游实现见 [sherpa-onnx 1.13.4 ZipVoice 推理源码](https://github.com/k2-fsa/sherpa-onnx/blob/v1.13.4/sherpa-onnx/csrc/offline-tts-zipvoice-impl.h)。

对本仓库保存的原 PyTorch CPU FP32 固定噪声基准，MLX FP32 的采样特征
相对误差约 **0.001%**，MLX FP16 约 **1.69%**。本次 FP32 视图与基线
端到端 PCM 完全一致，未新增误差。sherpa INT8 尚未在统一 guidance、噪声、
token / mel 输入及声码器条件下做数值对照，没有可直接比较的误差数字。
本轮也没有 ASR、主观听感或克隆音色验收。

因此，现有结果支持 MLX FP16 在本机的速度和内存优势；FP32 则提供更接近
原始模型的数值结果。sherpa 的工程优势是现有 C++ / Go 原生部署路径，
而当前 MLX 重写仍通过实验脚本运行、尚未接入 Go CLI。

## 复现与原始数据

需要原 sherpa-onnx 二进制，不能传入已经改成 PyTorch 的当前 CLI。
可从上述提交在独立目录构建，或使用保留的旧二进制。

```bash
OPENBLAS_NUM_THREADS=1 models/.mlx-venv/bin/python scripts/benchmark_sherpa_onnx.py \
  --binary /path/to/original-isay \
  --reference reference.wav --reference-text '参考音频的准确转录'

OPENBLAS_NUM_THREADS=1 models/.mlx-venv/bin/python scripts/benchmark_mlx_optimizations.py \
  --mode fp32 --variants legacy --output dist/mlx-onnx-comparison \
  --reference reference.wav --reference-text '参考音频的准确转录'

OPENBLAS_NUM_THREADS=1 models/.mlx-venv/bin/python scripts/benchmark_mlx_optimizations.py \
  --mode fp32 --variants fp32_view \
  --options '{"relative_view":true,"eval_attention":true}' \
  --output dist/mlx-onnx-comparison \
  --reference reference.wav --reference-text '参考音频的准确转录'
```

原始字节计数、模型/二进制哈希、版本、请求和比较结果见
[sherpa-onnx-comparison-results.json](sherpa-onnx-comparison-results.json)。
本机 WAV 和日志位于 `dist/sherpa-onnx-comparison/`，FP32 补测位于
`dist/mlx-onnx-comparison/`。FP16 原始数据沿用紧接此前的
`dist/mlx-k2-comparison/`，与本次 sherpa / FP32 测试仍为不同独立进程。

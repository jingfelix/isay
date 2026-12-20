# isay

`isay` 是一个用 Swift 编写的本地零样本声音克隆 CLI。它用
[ZipVoice-Distill](https://github.com/k2-fsa/ZipVoice) 和 Vocos 声码器，根据一段
参考 WAV 及其准确转录，生成用相似音色朗读目标文本的 WAV 文件。

模型通过 [MLX](https://github.com/ml-explore/mlx-swift) 在 Apple GPU 上以半精度运行。
运行时不需要 Python；模型安装后不需要联网。

## 环境要求

- Apple Silicon Mac，macOS 14 或更新版本（不支持 Intel Mac 和 CUDA）
- 构建需要 Xcode 26（MLX 的 Metal 着色器不能用 `swift build` 编译）

## 构建和安装模型

```bash
make build
./bin/isay setup
```

构建产物是 `bin/isay` 和 `bin/mlx.metallib`。移动程序时，两个文件要放在同一目录。

`setup` 下载固定版本的原始权重和英文音素数据并校验 SHA-256，转换后得到约 278 MiB 的文件：

```text
models/isay/
├── model-fp16.safetensors   ZipVoice-Distill 和 Vocos 的 FP16 权重
├── tokens.txt
└── espeak-ng-data/          英文音素数据
```

下载的原始文件约 540 MiB，转换后自动删除。如果模型目录里还有旧版 isay 下载的原始
权重，`setup` 会直接使用，不再下载。`setup --force` 重新下载并转换。可以用
`--model-dir` 或 `ISAY_MODEL_DIR` 改变模型目录。

## 录制参考 WAV

使用 macOS 默认麦克风开始录音，按 Enter 或 Ctrl-C 停止：

```bash
./bin/isay record -o reference.wav
```

也可以指定固定时长：

```bash
./bin/isay record -o reference.wav --duration 10s
```

默认输出 48 kHz、16-bit、单声道 PCM WAV，适合作为 ZipVoice 的参考音频。可用
参数包括：

- `--sample-rate 24000`：修改采样率，允许 8–192 kHz。
- `--channels 2`：录制立体声；声音克隆建议保留默认单声道。
- `--force`：原子替换已经存在的目标文件。

isay 使用 macOS 原生 AVFoundation，不依赖 ffmpeg 或 SoX。首次录音时系统可能
询问麦克风权限；如果权限被拒绝，请在“系统设置 → 隐私与安全性 → 麦克风”中
允许 isay 或启动它的终端访问麦克风。录音先写入目标目录内的临时 WAV，成功
结束并验证文件头后才会替换目标文件。

录制时请同时记下准确转录，之后可以直接合成：

```bash
./bin/isay \
  -r reference.wav \
  --reference-text '刚才录音中实际说出的内容' \
  -p \
  '需要合成的文本'
```

## 使用

可以省略 `synthesize` 子命令：

```bash
./bin/isay \
  --reference reference.wav \
  --reference-text '这是一段测试语音，用来测试 TTS 模型的生成效果' \
  --output output.wav \
  '你好，这是由 isay 生成的一段语音。'
```

也可以显式使用子命令和 `--text`：

```bash
./bin/isay synthesize \
  -r reference.wav \
  --reference-text '参考音频的准确转录' \
  -o output.wav \
  --text '要合成的文本'
```

用 `-p` 直接通过默认扬声器播放。`-p -o output.wav` 同时播放和保存；只用 `-p` 时，
播放结束后自动删除临时 WAV。

参考转录必须与 WAV 中实际说出的内容一致，否则声音克隆质量会明显下降。参考 WAV 应为
非空的单声道文件，采样率不限。

常用调节项（完整列表见 `./bin/isay help`）：

- `--steps 4`：flow-matching 步数，增加步数通常以速度换质量。
- `--speed 1.0`：语速。
- `--min-chars 10`：每个句子分块的最少字符数。
- `--seed 42`：随机种子。相同的输入和种子得到相同的音频。

旧版的 `--provider auto|mps` 仍可使用；`cpu` 和 `cuda` 会报错。`--threads` 和 `--debug`
不再起作用。

## 常驻模型服务

每次单独运行只需不到 0.1 秒加载模型，通常不需要常驻服务。连续生成很多短句时，可以用它
省去这部分时间：

```bash
./bin/isay serve
```

服务监听 `~/Library/Caches/isay/isay.sock`。之后照常使用 `isay`，连接成功就由服务生成，
否则在本地加载模型。按 Ctrl-C 停止服务，socket 会自动删除。也可以使用：

- `--no-daemon`：不使用常驻服务。
- `--socket PATH` 或 `ISAY_SOCKET`：指定另一个 socket。

升级前启动的旧版服务需要先停止；新旧协议不会互相复用。

## 内存和速度

Apple M4，同一段 5.9 秒参考录音，4 步，生成 16.2 秒音频：

| | 旧版（PyTorch FP32，MPS） | 当前版本 |
|---|---:|---:|
| 进程内存峰值 | 2219 MiB | 141–149 MiB |
| 常驻服务空闲时的内存 | 2219 MiB | 75–79 MiB |
| 模型已加载时的生成时间 | 1.97 s | 0.89 s |
| 单独运行整条命令 | 4.9 s | 0.95 s |

内存指 physical footprint，即“活动监视器”里显示的内存。权重文件约 260 MiB，由 GPU 直接
读取磁盘映射，不计入上表：这些页面属于系统文件缓存，内存紧张时系统可以随时回收。峰值
中约 45 MiB 是 Metal 驱动的固定开销。峰值有时会短暂高出几十 MiB，因为系统回收已释放的
GPU 内存有延迟（测到的最高值是 225 MiB）。

峰值随单句长度增长，不随全文长度增长。超过约 43 秒（含参考录音）的长句会在逗号等停顿处
分段生成；149 秒音频的峰值为 272 MiB。新版本首次运行时系统要编译着色器，会多花一两秒。

在相同随机噪声下，输出与 FP32 全精度版的长度完全相同，对数梅尔谱的均方根差异为
0.3–1.0 dB。复现测量：

```bash
make bench
./bin/isay-bench measure --reference reference.wav --reference-text '参考音频的准确转录'
```

## 开发

```bash
make test    # 单元测试
make bench   # 构建开发工具 bin/isay-bench
```

`isay-bench` 用于测量内存和速度、导出文本前端的结果，以及与 PyTorch 参考张量比较数值。
文本前端与 Python 原版的逐符号对照（需要 `scripts/mlx-requirements.txt` 的环境）：

```bash
models/.mlx-venv/bin/python scripts/compare_text.py
```

`scripts/` 中其余 Python 脚本和 `docs/` 中的其他报告，是选定当前方案之前的 PyTorch、
MLX 和 sherpa-onnx 实验记录，isay 运行时不使用它们。PyTorch 脚本的依赖锁定在
`scripts/torch-requirements.txt`。

中文分词、拼音和数字读法来自 [swift-chinese-g2p](https://github.com/jingfelix/swift-chinese-g2p)（MIT）。
英文音素来自 [espeak-ng](https://github.com/espeak-ng/espeak-ng-spm)，它采用 GPL-3.0 许可证并静态链接，
分发编译好的 isay 时需要遵守该许可证。

上游参考：

- [ZipVoice 源码和推理说明](https://github.com/k2-fsa/ZipVoice)
- [ZipVoice-Distill 权重](https://huggingface.co/k2-fsa/ZipVoice/tree/main/zipvoice_distill)
- [Vocos 权重](https://huggingface.co/charactr/vocos-mel-24khz)

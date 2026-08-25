# isay

`isay` 是一个用 Go 编写的本地零样本声音克隆 CLI。它基于
[sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) 和中英双语 ZipVoice，输入一段
参考 WAV 及其准确转录，生成使用相似音色朗读目标文本的 WAV 文件。

语音合成完全在本机完成，模型下载后不需要联网。

## 环境要求

- macOS（优先支持 Apple Silicon，也支持 Intel）
- Go 1.23 或更新版本
- 可用的 C 编译器（安装 Xcode Command Line Tools 即可）

官方 Go binding 使用 CGO。macOS 默认 `--provider auto`，会优先使用 ONNX
Runtime 的 Core ML execution provider，让 Core ML 按模型算子和设备能力调度到
Apple Neural Engine、GPU 或 CPU；如果 Core ML 无法初始化，则自动回退到 CPU。

## 构建和下载模型

```bash
make build
./bin/isay setup
```

模型会下载到 `models/`：

```text
models/
├── sherpa-onnx-zipvoice-distill-int8-zh-en-emilia/
│   ├── encoder.int8.onnx
│   ├── decoder.int8.onnx
│   ├── tokens.txt
│   ├── lexicon.txt
│   └── espeak-ng-data/
└── vocos_24khz.onnx
```

大模型已由 `.gitignore` 排除，仓库只跟踪 `models/.gitkeep`。可通过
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

## 常驻模型服务

每次单独运行 CLI 都需要加载 ZipVoice、vocoder 和 Core ML，短文本的模型加载
时间可能比合成时间还长。可以在一个终端启动常驻服务：

```bash
./bin/isay serve
# 或者
make serve
```

服务加载一次模型后监听 Unix Socket。macOS 默认位置是：

```text
~/Library/Caches/isay/isay.sock
```

之后照常在其他终端使用 `isay`，不需要增加参数。CLI 会先检查 socket：连接成功
就把请求交给常驻服务；socket 不存在或连接失败则自动在当前进程加载本地模型。
CLI 不会自动启动 daemon。

```bash
./bin/isay \
  -r reference.wav \
  --reference-text '参考音频的准确转录' \
  -o output.wav \
  '这次请求会复用常驻模型。'
```

按 Ctrl-C 停止 `isay serve`，socket 会自动删除。也可以使用：

- `--no-daemon`：强制本地加载，不检查 socket。
- `--socket PATH` 或 `ISAY_SOCKET`：指定另一个 socket。
- `isay serve --provider cpu`：指定 daemon 使用的 provider。

连接 daemon 时，`--steps`、`--speed` 和 `--min-chars` 等生成参数仍然逐请求生效；
provider、线程数和模型目录由 `isay serve` 启动参数决定。本机测试中，常驻模型的
两次完整 CLI 请求分别耗时 1.33 秒和 1.18 秒；本地冷启动对照为 4.45 秒。

## 使用

可以省略 `synthesize` 子命令：

```bash
./bin/isay \
  --reference '/Users/jingfelix/Downloads/Record-_online-voice-recorder.com_.wav' \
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

不保存文件、直接通过 macOS 默认扬声器播放：

```bash
./bin/isay \
  -r reference.wav \
  --reference-text '参考音频的准确转录' \
  -p \
  '要朗读的文本'
```

`-p -o output.wav` 可以同时播放和保存。只使用 `-p` 时，isay 会在播放结束后
自动删除生成过程中使用的临时 WAV。

参考转录必须与 WAV 中实际说出的内容一致，否则声音克隆质量会明显下降。参考
WAV 应为非空的单声道 PCM WAV；采样率不必是 24 kHz，sherpa-onnx 会自动重采样。

查看所有参数：

```bash
./bin/isay help
```

常用调节项：

- `--provider auto|coreml|cpu|cuda`：选择本地生成或 daemon 启动时的 provider。
- `-p, --play`：通过 macOS 默认扬声器播放。
- `--steps 4`：ZipVoice flow-matching 步数，增加步数通常以速度换质量。
- `--speed 1.0`：语速。
- `--threads 4`：推理线程数。
- `--min-chars 10`：每个句子分块的最少字符数。
- `--debug`：输出 sherpa-onnx 模型和 provider 调试信息。

## 开发

```bash
make test
make build
```

上游参考：

- [ZipVoice JavaScript 示例](https://k2-fsa.github.io/sherpa/onnx/javascript-api/examples/tts_zipvoice.html)
- [sherpa-onnx ZipVoice 文档](https://k2-fsa.github.io/sherpa/onnx/tts/zipvoice.html)
- [sherpa-onnx Go API 示例](https://github.com/k2-fsa/sherpa-onnx/tree/master/go-api-examples/zero-shot-zipvoice-tts)

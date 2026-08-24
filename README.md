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

- `--provider auto|coreml|cpu|cuda`：选择执行 provider。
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

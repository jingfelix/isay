# isay

在 Mac 上本地运行的声音克隆命令行工具：给它一段几秒钟的录音和录音里说的话，它就能用相似的
音色朗读任意中英文文本。

- **完全本地**：模型安装好以后不需要联网，也不需要 Python。
- **快**：在 M4 上生成 16 秒语音约需 0.9 秒。
- **省内存**：进程峰值约 145 MiB，另有约 260 MiB 的权重从磁盘映射，系统可以随时回收。

使用 [ZipVoice-Distill](https://github.com/k2-fsa/ZipVoice) 模型和 Vocos 声码器，用 Swift 编写，
通过 [MLX](https://github.com/ml-explore/mlx-swift) 在 Apple GPU 上运行。

请只克隆自己的声音，或已经得到本人同意的声音。

## 快速开始

需要 Apple Silicon Mac、macOS 14 以上和 Xcode 26。

```bash
git clone https://github.com/jingfelix/isay.git
cd isay
make build            # 第一次约需 2 分钟
./bin/isay setup      # 下载约 540 MiB，转换后占用约 278 MiB
```

录一段自己的声音，读一句话，按 Enter 停止：

```bash
./bin/isay record -o reference.wav
```

用这段声音朗读新的文本：

```bash
./bin/isay -r reference.wav --reference-text '刚才录音里说的话' -p '你好，这是由 isay 生成的语音。'
```

`--reference-text` 要和录音内容逐字一致，否则音色会明显变差。

## 使用

### 合成

| 选项 | 作用 |
|---|---|
| `-r`, `--reference FILE` | 参考录音，单声道 WAV，采样率不限（必填） |
| `--reference-text TEXT` | 参考录音的准确文字（必填） |
| `-p`, `--play` | 生成后直接播放 |
| `-o`, `--output FILE` | 保存为 WAV，会覆盖同名文件；没有 `-p` 时默认是 `output.wav` |
| `--speed 1.0` | 语速 |
| `--steps 4` | 采样步数，增加步数通常以速度换质量 |
| `--seed 42` | 随机种子；不满意时换一个数字，种子相同则结果相同 |
| `--min-chars 10` | 短于这个字数的句子会和后面的句子合并 |

`-p` 和 `-o` 可以同时使用。完整列表见 `./bin/isay help`。

文本按句末标点分段生成。连同参考录音超过约 43 秒的长句会在逗号等停顿处再分；完全没有停顿、
连同参考录音超过约 82 秒的句子会报错，加上标点即可。

### 录音

默认用系统麦克风录成 48 kHz、16-bit 单声道 WAV，按 Enter 或 Ctrl-C 停止。

- `--duration 10s`：到时间自动停止。
- `--force`：替换已有文件。
- `--sample-rate`、`--channels`：修改采样率和声道数。克隆声音需要单声道。

第一次录音时系统会询问麦克风权限。如果之前拒绝过，在“系统设置 → 隐私与安全性 → 麦克风”里允许
isay 或你使用的终端。

### 在任意目录使用

```bash
ln -s "$PWD/bin/isay" ~/.local/bin/isay      # 或 PATH 中的其他目录
echo "export ISAY_MODEL_DIR='$PWD/models'" >> ~/.zshrc
```

isay 默认在当前目录的 `models/` 里找模型，所以需要设置 `ISAY_MODEL_DIR`，或每次加上
`--model-dir`。如果要移动程序，`bin/isay` 和 `bin/mlx.metallib` 必须放在一起。

### 常驻服务

加载模型不到 0.1 秒，一般不需要常驻。要连续生成很多短句时，可以另开一个终端运行：

```bash
./bin/isay serve
```

之后照常使用 `isay`，它会自动连接服务，连不上就在本地生成。`--no-daemon` 可以跳过服务，
`--socket` 或 `ISAY_SOCKET` 可以换一个 socket 路径。按 Ctrl-C 停止。

## 内存和速度

Apple M4，5.9 秒参考录音，4 步，生成 16.2 秒音频。对比的是本项目以前的 PyTorch 版本：

| | PyTorch FP32 | 当前版本 |
|---|---:|---:|
| 进程内存峰值 | 2219 MiB | 约 145 MiB |
| 映射的权重文件 | 已计入上一行 | 约 260 MiB |
| 常驻服务空闲时 | 2219 MiB | 约 77 MiB |
| 生成时间（模型已加载） | 1.97 s | 0.89 s |
| 单独运行整条命令 | 4.9 s | 0.95 s |

- 进程内存指“活动监视器”里显示的数值。映射的权重属于系统文件缓存，不计入其中，但生成时会占用
  物理内存，所以实际用量约为两者之和。
- 峰值取决于最长的一句，而不是全文长度；生成 149 秒音频时为 272 MiB。系统回收 GPU 内存有延迟，
  峰值偶尔会高出几十 MiB。
- 连续高负载运行，或其他程序也在使用 GPU 时，速度会变慢。
- 每次重新构建后第一次运行要编译着色器，会多花一两秒。

精度为 FP16。使用相同的随机噪声时，5 段测试音频的长度与 FP32 版本完全相同，对数梅尔谱的均方根
差异为 0.3–1.0 dB。

## 开发

```bash
make test     # 单元测试
make bench    # 构建开发工具 bin/isay-bench
./bin/isay-bench measure --reference reference.wav --reference-text '录音里说的话'
```

MLX 的 Metal 着色器不能用 `swift build` 编译，所以构建使用 `xcodebuild`。

`scripts/compare_text.py` 把文本处理的结果与 ZipVoice 的 Python 版逐条对照，需要
`scripts/mlx-requirements.txt` 中的依赖。`docs/` 和其余 Python 脚本是选定当前方案之前的 PyTorch、
MLX 和 sherpa-onnx 实验记录，isay 运行时不使用它们。

## 致谢和许可证

- 模型：[ZipVoice](https://github.com/k2-fsa/ZipVoice)、
  [Vocos](https://huggingface.co/charactr/vocos-mel-24khz)
- 中文分词、拼音和数字读法：[swift-chinese-g2p](https://github.com/jingfelix/swift-chinese-g2p)（MIT）
- 英文音素：[espeak-ng](https://github.com/espeak-ng/espeak-ng-spm)（GPL-3.0）。它会静态链接进
  isay，分发编译好的程序时需要遵守该许可证。

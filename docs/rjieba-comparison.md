# rjieba 与当前 MLX 中文前端对比

2026-10-14，在 Apple M4 / 24 GiB 上使用相同 Python 3.11.14、MLX 0.32.3
和 ZipVoice-Distill FP16 fast 配置比较 jieba 0.42.1 与 rjieba 0.2.1。
原始数据见 [rjieba-comparison-results.json](rjieba-comparison-results.json)，
复现脚本为 [benchmark_rjieba.py](../scripts/benchmark_rjieba.py)。

## 结果

| 项目 | jieba | rjieba |
|---|---:|---:|
| 分词器导入和初始化的进程 footprint 增量 | 66–67 MiB | 28–30 MiB |
| 新进程导入及首次分词 | 209–223 ms | 86–100 ms |
| 纯分词平均每条文本耗时，中位数 | 16.60 μs | 2.02 μs |
| 全部文本前端平均每条文本耗时，中位数 | 245 μs | 225 μs |
| 完成 MLX 合成后的空闲 footprint，两轮 | 538 / 521 MiB | 494 / 487 MiB |
| 整个实验的进程峰值 footprint，两轮 | 697 / 681 MiB | 650 / 646 MiB |
| 排除首次长句后的长句合成耗时，中位数 | 1429.5 ms | 1409 ms |

分词器增量从同一子进程的 Python 就绪阶段算起，包含模块导入和完整默认词典。
完整前端包括中英文文本规范化、分词、拼音/音素转换、token ID 映射。
纯分词快约 8.2 倍，完整前端约快 8%，整个 MLX 合成没有足够证据证明稳定提速。
同轮空闲进程少占约 34–44 MiB，整个实验峰值少约 35–47 MiB。
这些总量会受主机分配器、Metal 初始化和测量顺序影响，不能简单当作固定收益。

这里先初始化词典、跑前端测试，再加载 MLX 模型，因此加载阶段已经含词典；
不能直接与先加载模型、第一次请求才初始化 jieba 的历史启动数据混用。
jieba 已有磁盘词典缓存，首次初始化时间包含缓存读取，未清除系统文件缓存。

## 为什么原来的词典占用大

当前默认 jieba dict.txt 是 5,071,852 字节（约 4.84 MiB），共 349,046 行。
jieba 在 Python 字典中存放词频，并为每个词补充前缀条目，最终 FREQ 有
498,113 个键。哈希表、字符串和去重整数对象的逻辑大小合计约 53.1 MiB；
加上分配器等开销，首次初始化的进程 footprint 增量约 61 MiB。
模型自己的 tokens.txt 只有 360 行、2,570 字节。

rjieba 是 [jieba-rs 的 Python 绑定](https://github.com/messense/rjieba-py)，
词典在原生实现中保存，避免为每个词及前缀创建 Python 对象；
返回分词结果时才产生对应的 Python 字符串。当前 wheel 在模块导入时就
初始化默认实例，故首次分词本身很快，比较时必须把导入时间也算进去。

## 兼容性与验证范围

- 40 条文本覆盖日常中文、多音字、变调、数字、电话、中英混合及标点。
- 一条电话文本的原始切分不同：jieba 拆开 010、连字符、号码，
  rjieba 保留为一个片段；经过当前规范化和拼音流程后，两者输入模型的
  音素及 token ID 相同。
- 全部 40 条文本的音素及 token ID 一致。
- 每个后端运行两个全新进程，交替启动顺序；每进程执行两个短句和三个长句，
  固定每个请求的随机种子为 42，对应的 10 对 WAV 文件逐字节一致。
- 默认词典、HMM 未登录词处理不保证对任意输入完全等价，以上是当前测试范围。

这是独立评估，尚未修改推理前端或正式依赖。测试时只在子进程注入含 cut
和 default_logger 的兼容模块，防止同时加载原始 jieba。完整 Rust 子进程中
未加载原始 jieba 模块和词典。

## 复现

在仓库根目录执行，参考音频为此前同一段 5.88 秒录音：

```sh
uv pip install --python models/.mlx-venv/bin/python \
  --target /tmp/isay-rjieba-eval-20261014 rjieba==0.2.1
OPENBLAS_NUM_THREADS=1 models/.mlx-venv/bin/python scripts/benchmark_rjieba.py \
  --rjieba-path /tmp/isay-rjieba-eval-20261014 --repeats 2 --inference \
  --reference 'reference.wav'
```

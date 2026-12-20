# MLX 推理进程的依赖导入开销

2026-10-14，在现有 MLX 虚拟环境的全新 Python 3.11.14 进程中，
逐个导入推理依赖并读取 macOS physical footprint。没有加载模型或执行合成。
原始记录见 [mlx-import-memory-results.json](mlx-import-memory-results.json)。

各阶段先 gc.collect()；OPENBLAS_NUM_THREADS=1。增量依赖导入顺序，
包括该模块新引入的间接依赖，不能解释为各库独立进程的固有大小。
本进程没有导入 Torch。

| 阶段 | footprint 增量 | 当前总 footprint |
|---|---:|---:|
| Python 和测量辅助代码 | 基线 10.9 MiB | 10.9 MiB |
| mlx.core | 5.3 MiB | 16.1 MiB |
| NumPy | 8.7 MiB | 24.8 MiB |
| SoundFile | 1.0 MiB | 25.8 MiB |
| scipy.signal 及其间接依赖 | 50.5 MiB | 76.3 MiB |
| mlx.nn | 0.8 MiB | 77.1 MiB |
| safetensors | 0.05 MiB | 77.2 MiB |
| jieba 模块，尚未初始化词典 | 4.5 MiB | 81.6 MiB |
| pypinyin | 45.5 MiB | 127.1 MiB |
| cn2an | 3.1 MiB | 130.2 MiB |
| inflect | 12.1 MiB | 142.4 MiB |
| piper_phonemize | 0.1 MiB | 142.5 MiB |
| 项目 worker 模块及剩余依赖 | 0.06 MiB | 142.5 MiB |
| jieba 默认词典初始化 | 57.5 MiB | 200.0 MiB |

此前隔离测量 jieba 首次分词增量为 60.7 MiB，与本次约 57.5 MiB 同量级；
差异包含导入顺序、分配器以及首次分词是否也执行。

## 主要来源

- 音频前处理只使用 SciPy 的 correlate 和 rfft，但导入 scipy.signal 会
  连带引入滤波器设计、峰值检测等功能，以及统计、优化、线性代数等依赖。
  它们在当前进程中建立模块、函数、类型和原生库状态。
- pypinyin 默认加载 41,923 个单字条目和 47,111 个词语条目。JSON 被展开为
  Python 字典、字符串和嵌套列表；constants.py 默认还浅复制两个词典的
  哈希表。浅复制共享底层词条对象，并非复制两份完整词条数据。
- inflect 和 cn2an 支持英文数字、复数变化以及中文数字规范化；
  不是神经网络计算的一部分。
- jieba 的词典初始化另占约 60 MiB，原因与 rjieba 对比报告一致。

不能把历史 FP16 空闲 footprint 约 522 MiB 减去逻辑权重约 260 MiB，
就将剩余约 262 MiB 全部称为“运行库”。它包含以上依赖与词典，
模型 Python 对象，以及首次推理后的框架/Metal/主机分配。
约 50–60 MiB 的后续常驻增长尚未逐项精确归属，也不能全部认定为 Metal。
MLX 空闲张量缓存已经关闭，这不代表 Python 分配器和驱动的所有内存都会返回系统。

这部分常驻成本可以通过精简前处理依赖和紧凑词典存储进一步优化；
本次仅进行分项测量，未修改运行依赖或推理结果。

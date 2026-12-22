# L4 上的 cuBLAS FP32 + Top-K 与手写 Fusion

[返回实验索引](../README.md)

[逐点加速比](speedup.md) · [各 k 切换点](crossovers.csv) · [双方延迟与吞吐](summary.csv)

**在 30 个 k 上，cuBLAS 的持续反超点从 100K 的 B=16 提前到 1M 的 B=2。**

![在 30 个 k 上，cuBLAS 的持续反超点从 100K 的 B=16 提前到 1M 的 B=2。](speedup.svg)

蓝线横跨 1× 表示不同 k 的胜者不同。100K、B=2 时，只有 k=1023 的 P50 由 cuBLAS 领先。N=1M、B=2 时，30 个 k 的 P50 加速比都超过 1.6×。这里的 Fusion 每块只处理一条查询，新版对照见[下一轮实验](../l4-ncu/README.md)。

## 实验设置

- 单张 NVIDIA L4，CUDA 13.2，cuBLAS 13.4.1.3，sm_89，单 lane。D=128，N 为 100K 与 1M。30 个 k 采样点，实际 batch 为 1、2、4、8、16、32。
- Fusion 在局部选择内核中用 FP32 FMA 直接评分。cuBLAS 通过 cublasGemmEx 执行列主序 [N,D] × [D,B] 乘法，使用 CUBLAS_COMPUTE_32F_PEDANTIC 和 CUBLAS_PEDANTIC_MATH。输出 [N,B] FP32 分数矩阵，本批有效数据为 4NB 字节，实际缓冲区按最大批量 32 预分配，N=1M、B=32 时约 122 MiB。两条路径分别持有独立的常驻索引副本。
- 同一测点使用相同选择器。按上述 batch 顺序，k 达到 19、20、20、18、16、16 时使用普通 radix 归并，更小的 k 用 repeated。这是沿用上轮 100K 的分界，未针对 1M 或 cuBLAS 另调优。服务默认配置未变。
- 固定种子 42，向量元素为 −8 到 8 的整数，内积在 FP32 可精确表示。每个配置计时前检查 CPU 参考分数和行号，另用零向量检查同分顺序。一般浮点输入可能因累加顺序产生差异。
- 统计同步 Engine::run，包括查询传输、打分、选择、结果回传和 CPU 结果构造。索引初始化、显存分配、RPC 和调度排队不计入。每轮独立计算最近秩 P50、P95 和总查询数除以总耗时得到的 QPS，再分别取三轮中位数。1M 每轮 20 次，P95 取第 19 个排序样本，尾延迟精度有限。
- 加速比为 Fusion 延迟除以 cuBLAS 延迟。first_p50 是 P50 首次领先的已测 batch，sustained_p50 要求之后也领先，sustained_both 同时要求 P95 领先，sustained_both_5pct 要求两种延迟的加速比均超过 1.05。未测的中间 batch 无法定位精确边界。

## 计时顺序与复现

100K 逐次交错时出现明显顺序效应。例如 k=10、B=1，三轮 Fusion 的 P50 分别为 289、163、286 µs，cuBLAS 为 200、303、176 µs。保留 interleave100k.csv 作为诊断数据，主表使用每轮各路径单独预热 5 次、连续计时 50 次、轮间对调先后的 warm100k.csv。1M 主表使用逐次交错的 compare1m.csv，每轮 20 次，另在 3 个代表 k 上检查独立预热方式。每种模式在正确性检查后还各有 3 次预热。

在仓库根目录执行以下命令。

```sh
make build/sweep
build/sweep 100000 128 40 interleave > build/interleave100k.csv
build/sweep 100000 128 50 compare > build/warm100k.csv
build/sweep 1000000 128 20 interleave > build/compare1m.csv
build/sweep 1000000 128 20 compare spot > build/spot1m.csv
python3 tests/summarize_gemm.py build/warm100k.csv build/compare1m.csv
```

## 结论与复测

30 个 k 上，100K 从 B=16 开始持续领先，1M 从 B=2 开始持续领先。100K、k=1023 时，cuBLAS 在 B=2 的 P50 领先未能延续到 B=4。1M 独立预热的 P50 加速比如下，切换点与交错测试一致，绝对加速比受实验顺序影响。

| k | B=1 | B=2 | B=4 | B=8 | B=16 | B=32 |
|---:|---:|---:|---:|---:|---:|---:|
|10|0.970|1.760|3.037|5.047|7.797|10.486|
|32|0.977|1.705|2.739|4.201|5.917|7.370|
|1024|0.991|1.686|2.648|3.840|4.937|5.818|

Fusion 的评分块覆盖一个 query 和 256 或 1024 行，维度方向顺序累加。N=1M、B=32、D=128 的数据库逻辑读取量为 16.384 GB，后续采集的实际 DRAM 流量见 [Nsight Compute 计数器](../l4-ncu/kernels.csv)。该实验不代表跨 query 复用的二维分块 Fusion 的性能。

## 重绘图表

在仓库根目录运行 `python3 tests/plot_early.py`。脚本使用 Python 标准库，从前三轮 CSV 重新生成 SVG，无需 GPU。

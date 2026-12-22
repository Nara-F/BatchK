# BatchK 实验索引

[主 README 四规模复测](l4-overview/README.md) · [分派规则](l4-overview/policy.svg) · [内核耗时](l4-overview/kernels.svg) · [144 点耗时差](l4-overview/scale.svg)

按实验顺序阅读。前两轮 CUDA 对照使用单张 L4、D=128 和单流常驻索引。B 表示本次调用实际包含的查询数，`BLOCK_B` 表示一个 CUDA 线程块同时处理的查询数。**前两轮的 Fusion 每块只处理一条查询。切换点仅适用于当轮实现。**

| 顺序 | 实验问题 | 主要发现 | 查数据 |
|---|---|---|---|
| 01 | [k 增大时何时改用基数排序？](l4-k/README.md) | N=100K 时，B 为 1、2、4、8、16、32 的建议起点依次为 k=19、20、20、18、16、16。共享内存归并没有统一的优势区间。 | [全量扫描](l4-k/summary.csv) · [临界区复测](l4-k/refined.csv) |
| 02 | [cuBLAS FP32 + Top-K 何时超过原始 Fusion？](l4-gemm/README.md) | 30 个 k 测点上，P50 和 P95 持续领先的首个已测 B 在 100K 为 16，在 1M 为 2。 | [加速比矩阵](l4-gemm/speedup.md) · [切换点](l4-gemm/crossovers.csv) · [逐点指标](l4-gemm/summary.csv) |
| 03 | [大索引上的差距来自哪里？增大 BLOCK_B 能改善多少？](l4-ncu/README.md) | 1M、B=32、k=10 的[自动调度复核](l4-ncu/README.md#自动调度复核)中，P50 从 65.38 ms 降到 2.37 ms，同轮 cuBLAS 为 6.09 ms。100K 有边缘回退。 | [Nsight Compute 计数器](l4-ncu/kernels.csv) |
| 04 | [CuTe GEMM 尾部应多久输出一次 Top-K？](l4-cutlass/README.md) | k≤256 改用 warp 内选择后，dual 的 P50 低于 single 的测点由 16/72 增至 44/72，其中 42 个为五条路径中最快。 | 第二版 [100K](l4-cutlass/warp100000.csv) · [1M](l4-cutlass/warp1000000.csv) |
| 05 | [规模变化后，哪些路径能重复领先？](l4-scale/README.md) | 10K、100K、1M 分别有 16/36、19/36、16/18 点三轮 P50 同胜。1M 仅测 B≤4，2.5M 单轮中 dual 领先 23/36 点。 | [图表](l4-scale/README.md#各规模整批-p50) · [路径汇总](l4-scale/summary.csv) · [逐点选择](l4-scale/choices.csv) |
| 06 | [FAISS、跨轮复测与 Roofline](l4-followup/README.md) | B=32、k=128 时三个规模的 dual 均领先。2.5M、k=1024、B=32 时 FAISS 更快，dual 节省 1322 MiB。 | [汇总](l4-followup/summary.csv) · [计数器](l4-followup/counters.csv) · [逐轮胜者](l4-followup/winners.csv) |
| 07 | [新版 adaptive 在新规模上表现如何？](l4-adaptive/README.md) | 175 个新配置中，Adaptive、single、dual 分别有 154、153、107 点在最快固定路径的 10% 以内。 | [规则](../../src/cuda_engine.hpp) · [覆盖率](l4-adaptive/coverage.svg) · [选择分布](l4-adaptive/grid.svg) · [逐点数据](l4-adaptive/summary.csv) |

## 如何解读

- **切换的是不同环节。** 第 01 轮固定评分方式，改变局部选择和归并。第 02 轮在每个测点为双方指定相同的选择器，改变评分和分数存储方式。第 03 轮继续改变 Fusion 内部的计算组织，原始 Fusion 和新版本应分别列出。
- **先核对分子和分母。** 第 01 轮的加速比为 repeated 延迟除以 radix 延迟。第 02 轮为原始 Fusion 延迟除以 cuBLAS 路径延迟。例如 N=1M、B=32、k=10 时，P50 从 65.39 ms 降到 5.57 ms，交错测试为 11.74×，独立预热复测为 10.49×。两种顺序下结论一致，倍数有差异。
- **切换点受采样限制。** 第 01 轮要求两组测量在临界区内从候选 k 到 20 均领先。第 02 轮要求从候选 B 到 32 的所有已测档位均领先。100K 的 B=8 与 16 之间没有测点，无法精确定位中间的交叉位置。
- **计时范围影响比较。** 前两轮按整批同步调用计时，延迟单位为 µs，吞吐为每秒查询数。硬件计数器用于解释具体内核，端到端收益以关闭分析器的同轮对照为准。

更早的 [Python 常驻检索与混合负载](l4.json) 和 [C++ gRPC 回环服务](runtime.json) 分别记录不同输入、请求调度和计时范围。有关版本及复现命令见[项目说明](../../README.md)。

## 后续报告记录方式

**后续每轮性能实验固定保留 cuBLAS FP32 + Top-K 对照组。** 使用同轮、同数据、同精度和相同计时范围，报告基线的 P50、P95、QPS 及相对加速比。新增优化前版本作对照时仍需保留 cuBLAS。

每轮在独立目录保存说明、逐轮记录和汇总表，在上表追加一行。保留历史实现名称和基线，避免后续修改默认策略后混淆结果。

1. 写明问题、代码版本或快照、GPU、驱动、CUDA 和库版本，以及相对上一轮改变的变量。
2. 记录 N、D、k、实际 B、分块形状、精度、输入分布、随机种子、校验方法及失败点。
3. 写清预热、运行顺序、重复次数、统计方法、计时边界和加速比方向。分析器实测值注明内核、单位、缓存控制及重放次数。
4. 给出可复现命令、原始数据链接、汇总方法、反例和未测区间。若修正标签或替换受干扰的数据，保留说明及复测依据。区分实验建议与实际启用的默认策略。

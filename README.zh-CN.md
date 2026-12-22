# BatchK｜GPU 精确向量检索与 Top-K 算子优化

[English](README.md) | 简体中文

BatchK 研究单卡 GPU 上的精确内积检索，测量索引规模和批量变化时，数据库访存、中间分数矩阵及并行 Top-K 选择如何影响延迟。

## NVIDIA L4 核心结果

D=128，FP32，B=32。每格为 **k=128 时的整批 P50（ms） / k=1024 时的进程显存采样峰值（MiB）**。两项使用不同 k，分开测量。BatchK 延迟取三个独立轮次的中位数。FAISS GPU FlatIP 每个规模运行一轮，每点计时 30 次。两端都从主机输入计到主机结果返回，包含各自 C++ 和 Python 调用开销。

| N | Original Fusion | cuBLAS + Top-K | Multi | CuTe single | CuTe dual | FAISS GPU |
|---:|---:|---:|---:|---:|---:|---:|
| 100K | 1.581 / 280 | 1.000 / 302 | 0.910 / 280 | 0.573 / 280 | **0.518 / 252** | 0.570 / 1784 |
| 1M | 65.769 / 1050 | 9.245 / 1182 | 8.415 / 1050 | 5.699 / 1050 | **4.839 / 774** | 5.812 / 2228 |
| 2.5M | 175.662 / 2330 | 23.208 / 2644 | 21.166 / 2330 | 14.328 / 2330 | **12.726 / 1644** | 14.386 / 2966 |

k=1024 时延迟排序发生变化。2.5M 下 FAISS 用时 18.433 ms，dual 用时 25.594 ms，节省 1322 MiB。k=10、B=32 时，1M 和 2.5M 的三轮 BatchK 测试均由 multi 领先。[旧版 adaptive](docs/results/l4-followup/README.md)（`b4e4d56`）在 N=37,003、k=512、B=7 时耗时达到 cuBLAS 的 1.98 倍。

[当前可选策略](src/cuda_engine.hpp)在 N≤50,000 且 k>256 时使用 cuBLAS FP32 + Top-K，覆盖上述回归点。[六路径验证](docs/results/l4-adaptive/README.md)将这一已知规模和五个新规模分开评估。175 个新配置中，Adaptive、single、dual 分别有 154、153、107 点落在最快固定路径的 10% 以内。Adaptive 最差为 1.567 倍。服务仍默认使用多查询 Fusion。

[测量方法与显存权衡图](docs/results/l4-followup/README.md) · [P50、P95 和 QPS](docs/results/l4-followup/summary.csv) · [逐轮胜者](docs/results/l4-followup/winners.csv) · [实验索引](docs/results/README.md)

## GPU 优化演进

1. **多查询共享数据库读取。** 1M、B=32、k=10 下，每块处理 16 条查询，让相邻查询组复用同一行带，[DRAM 读取](docs/results/l4-ncu/README.md)从 19.03 GB 降至 576 MB。BLOCK_B 增至 32 后，每线程寄存器从 80 增至 144，活跃 warp 占比从 49.62% 降至 16.63%。B=1…32 时理想融合强度为 0.5 至 16 FLOP/字节，低于 L4 的 FP32 Roofline 交点 101。k=128、B=32 时，cuBLAS 后的独立选择内核已需 5.26 ms，评分仅需 2.46 ms。
2. **按 k 选择算法。** 小 k 可逐轮归约最大值。[早期扫描](docs/results/l4-k/README.md)中切换到基数排序的临界点依批量落在 k=16–20。CuTe 在 k≤32 时使用 warp 内选择，33–256 使用双调排序与归并，257–1024 使用 CUB BlockRadixSort。固定基数排序算法和分块后，六组配置中 k 从 256 增至 257 的首核时间变化都不到 2%。
3. **融合计算尾部。** single 每块输出候选，dual 默认累计四步再输出，两者都省去完整 N×B 分数矩阵的写回与重读。1M、B=32、k=128 时首核均约 3.4 ms，后续归并分别为 0.91 和 0.20 ms。[消融与计数器](docs/results/l4-followup/README.md)覆盖 2、4、8 步。

## 服务与混合负载

[C++ 回环服务](src/server.cpp)默认用 multi 验证批量检索。在线请求优先，同类按截止时间排序。在线批次未满时最多等待 50 µs。等待队列上限为 64，满时拒绝新请求。**持续在线负载下，离线任务有饥饿风险。** 早期双 lane 闭环测试达到 9,905 RPC/s。独立的 Python 开环 EDF 实验在每秒 3,000 个在线请求下，离线吞吐中位数为 33,414 QPS。两者都包含调度等开销。[部署、CPU 输入格式与历史数据](docs/serving-reference.md)

## 构建与复现

使用 Linux、GNU Make 4.3+、GCC、包含 cuBLAS 和 CUDA Profiler API 开发头文件的 CUDA 13.2、CUTLASS 4.2.1 及 L4（sm_89）。服务另需 libgrpc++-dev、libprotobuf-dev、protobuf-compiler-grpc、protobuf-compiler 和 pkg-config。在仓库根目录执行以下命令。

```sh
make check
export CUTLASS_HOME=/path/to/cutlass-4.2.1
make build/sweep build/cuda_test build/l4_lanes serving
build/cuda_test cutlass
build/sweep 100000 128 20 cutlass 0 32
build/sweep 37003 128 20 validate 0 32
bash tests/service.sh 2 32 2 50051 10
bash tests/service.sh 2 32 2 50051 1024
# Nsight Compute 需要 GPU 性能计数器权限
bash tests/l4_profile.sh
```

[完整复现顺序](docs/results/l4-followup/README.md) · [范围与交接](docs/TODO.md)。CUDA 引擎上限为 N=16M、B=32、k=1024。CuTe 要求 D=128。计算分数相同时按行号升序排列。接近并列时 FP32 累加顺序可能改变名次。

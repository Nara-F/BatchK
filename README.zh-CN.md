# BatchK｜GPU 精确向量检索与自适应 Top-K

[English](README.md) | 简体中文

BatchK 在单张 GPU 上对常驻索引做穷举内积检索，为每条查询返回分数最高的 k 行。**Adaptive 按索引行数 N、返回数量 k 和本次实际批量 B 选择计算路径**，同一引擎可处理满批和尾批。当前策略针对 NVIDIA L4、FP32、D=128，支持 k=10–1024、B=1–32。

## 1 · 用一个引擎处理不同批量

构建时启用 CUTLASS，创建引擎时指定 Adaptive。下面把批量上限设为 32。即使最后一批只有 4 条查询，[选择器](src/cuda_engine.hpp)也会按实际的 4 条选路，无需重建索引或在线试跑。

```cpp
batchk::Config cfg;
cfg.k = 128;
cfg.batch = 32;
auto engine = batchk::cuda_engine(db, cfg, batchk::Selection::automatic,
                                 batchk::Scoring::adaptive);
```

## 2 · 从单查询融合到自适应选路

### 省掉分数矩阵，为什么反而更慢？

最初的 **original** 让每个线程块负责一条查询和一段索引，边算内积边保留局部 Top-K，最后归并候选。[首轮实验](docs/results/l4-k/README.md)先解决了块内怎么选的问题。随着 k 增大，反复取最大值越来越贵，改用基数排序开始占优。

接下来我们想知道，一次算完整批内积能快多少。于是加入 **cuBLAS + Top-K** 作为对照，用 FP32 矩阵乘法写出完整的 N×B 分数矩阵，再单独选 Top-K。即使多了一次写回和读取，[第二轮实测](docs/results/l4-gemm/README.md)在 1M、B=32、k=10 时仍从 original 的 65.39 ms 降到 5.57 ms，相差 **11.74 倍**。

### 同一段索引，能让多条查询共用吗？

[Nsight](docs/results/l4-ncu/README.md) 显示，原始内核在这个配置下读了 19.03 GB，L2 命中率只有 0.43%。先调整线程块的排列顺序，让相邻查询尽量读取同一段索引，读取量就降到了 622 MB。再让一个线程块同时处理 16 条查询，得到 **multi**。这一步把读取量进一步降至 576 MB，整批 P50 从 7.26 ms 降到 2.36 ms。后来的跨规模复测中，k=10、B=32 在 1M 和 2.5M 上仍由 multi 连赢三轮。

### 每算完一段，都要写出候选吗？

下一轮用 CuTe 把内积分块计算和局部 Top-K 放进同一个内核。**single** 每处理一段就写出一份候选。**dual** 默认在块内连续处理四段，先合成一份再写出，跨块归并的列表数约为原来的四分之一。[第四轮对比](docs/results/l4-cutlass/README.md)中，dual 在 72 个配置里拿到 42 个最低 P50，single 拿到 18 个。

[后续剖析](docs/results/l4-followup/README.md)解释了 dual 的收益。1M、k=128、B=32 时，两者首核都约为 3.4 ms，后续归并却从 0.911 ms 降至 0.200 ms。cuBLAS 的矩阵乘法只需 2.457 ms，后续选择与归并还要 5.461 ms。

![第六轮 Nsight 记录中的首核和后续内核耗时](docs/results/l4-overview/kernels.svg)

图中为 GPU 内核用时之和。multi-4 固定每块四条查询，cuBLAS 首核只做矩阵乘法。下节测量的是主机发起到结果返回的整批时间。

### 为什么保留多条路径？

dual 合并更多工作后，可并行调度的块也变少了。以 N=37,003 为例，k 从 256 增到 257 时，每块覆盖的行数从 1,024 增至 4,096，行方向只剩 10 个块。[规模实验](docs/results/l4-scale/README.md)中，k=512 时，10K 的六档批量均由 cuBLAS 连赢三轮，到 100K 却全部落后。

因此 Adaptive 以 **dual** 为主，小索引主要用 **single**，N≤50K 且 k>256 时用 **cuBLAS**，k=10 时优先考虑 **multi**。50K 是根据实验选取的经验分界。**original** 留作对照，不参与自动选路。服务示例仍默认使用 multi。

![按 N、k 和实际 B 选择 multi、single、dual 或 cuBLAS](docs/results/l4-overview/policy.svg)

每个 k 区间内从左到右是 B=1–4、5–23、24–32，连续相同的路径合并显示。例如，N=100K、k=512 时，B=4 走 multi，B=8 走 dual，B=32 走 single。引擎初始化时按所有可达批量预留临时空间，切换路径时复用同一索引。

## 3 · 各规模实测

**同一工作负载下的整批 P50（ms）**。L4，D=128，k=128，B=32，单 lane。每个规模独立跑三轮，每轮预热 5 次、计时 20 次，表中取三轮 P50 的中位数。Adaptive 列为单独实测。

| N | Adaptive | dual | single | multi | cuBLAS + Top-K | original |
|---:|---:|---:|---:|---:|---:|---:|
| 10K | **0.141** | 0.144 | 0.138 | 0.239 | 0.176 | 0.247 |
| 100K | **0.516** | 0.511 | 0.583 | 0.915 | 0.994 | 1.543 |
| 1M | **4.694** | 4.870 | 5.590 | 8.391 | 9.259 | 65.800 |
| 2.5M | **12.498** | 12.630 | 14.011 | 21.184 | 23.163 | 175.715 |

**全网格**。四个规模各测 36 点。在 **140/144** 个配置中，Adaptive 的耗时不超过最快固定路径的 1.10 倍。从 10K 到 2.5M 依次有 34、36、34、36 个。跨配置耗时比中位数为 1.005，P95 为 1.074。最大耗时比为 1.202，出现在 N=1M、k=512、B=8。

![四个规模下 Adaptive 相对五条固定路径中最快者的耗时差](docs/results/l4-overview/scale.svg)

每格是 Adaptive 延迟除以该点五条固定路径的最小延迟，再减 1。各路径独立计时，负值可能来自测量波动。上图使用制定规则时见过的规模。[独立验证](docs/results/l4-adaptive/README.md)的五个新规模上，Adaptive、single、dual 分别有 154、153、107 个点落在 10% 以内（共 175 点）。Adaptive 与 single 的覆盖率接近。N=70,001、k=257、B=7 时，Adaptive 选 dual，耗时为最快路径 multi 的 1.567 倍。

[复测方法与重绘](docs/results/l4-overview/README.md) · [144 点数据](docs/results/l4-overview/summary.csv) · [FAISS 与显存对照](docs/results/l4-followup/README.md) · [全部实验](docs/results/README.md)

## 服务与混合负载

[C++ 回环服务](src/server.cpp)默认用 multi 验证批量检索。在线请求优先，同类按截止时间排序。在线批次未满时最多等待 50 µs。等待队列上限为 64，满时拒绝新请求。**持续在线负载下，离线任务有饥饿风险。** 早期双 lane 闭环测试达到 9,905 RPC/s。独立的 Python 开环 EDF 实验在每秒 3,000 个在线请求下，离线吞吐中位数为 33,414 QPS。两者都包含调度等开销。[部署、CPU 输入格式与历史数据](docs/serving-reference.md)

## 构建与复现

使用 Linux、GNU Make 4.3+、GCC、包含 cuBLAS 和 CUDA Profiler API 开发头文件的 CUDA 13.2、CUTLASS 4.2.1 及 L4（sm_89）。服务另需 libgrpc++-dev、libprotobuf-dev、protobuf-compiler-grpc、protobuf-compiler 和 pkg-config。在仓库根目录执行以下命令。

```sh
make check
export CUTLASS_HOME=/path/to/cutlass-4.2.1
make build/sweep build/cuda_test build/l4_lanes serving
build/cuda_test cutlass
build/sweep 100000 128 20 scale 0 32
build/sweep 37003 128 20 validate 0 32
bash tests/service.sh 2 32 2 50051 10
bash tests/service.sh 2 32 2 50051 1024
# Nsight Compute 需要 GPU 性能计数器权限
bash tests/l4_profile.sh
```

[完整复现顺序](docs/results/l4-followup/README.md) · [范围与交接](docs/TODO.md)。CUDA 引擎上限为 N=16M、B=32、k=1024。CuTe 要求 D=128。计算分数相同时按行号升序排列。接近并列时 FP32 累加顺序可能改变名次。

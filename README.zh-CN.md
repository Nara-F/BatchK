# BatchK｜GPU 精确向量检索与自适应 Top-K

[English](README.md) | 简体中文

BatchK 在单张 GPU 上对常驻索引做穷举内积检索，为每条查询返回分数最高的 k 行。**Adaptive 按索引行数 N、返回数量 k 和本次实际批量 B 选择计算路径**，同一引擎可处理满批和尾批。当前策略针对 NVIDIA L4、FP32、D=128，支持 k=10–1024、B=1–32。

## 1 · Adaptive 如何选路

[选择器](src/cuda_engine.hpp)使用固定阈值，不需要在线试跑。默认走 **dual**，小索引和 k=10 有专门的分支。构建时启用 CUTLASS，调用方显式选择 Adaptive。服务示例仍默认使用 multi。

```cpp
batchk::Config cfg;
cfg.k = 128;
cfg.batch = 32;
auto engine = batchk::cuda_engine(db, cfg, batchk::Selection::automatic,
                                 batchk::Scoring::adaptive);
```

![按 N、k 和实际 B 选择 multi、single、dual 或 cuBLAS](docs/results/l4-overview/policy.svg)

每个 k 区间内从左到右是 B=1–4、5–23、24–32，连续相同的路径合并显示。例如，N=100K、k=512 时，B=4 走 multi，B=8 走 dual，B=32 走 single。引擎初始化时按所有可达批量预留临时空间，切换路径时复用同一索引。

## 2 · 为什么这样选

**大索引用 dual 减少归并。** single 和 dual 都把内积与局部 Top-K 融合，避免写回完整 N×B 分数矩阵。single 每段输出一份候选，dual 默认累积四段再输出。1M、k=128、B=32 的 [Nsight 实验](docs/results/l4-followup/README.md)中，两者首核均约 3.4 ms，后续归并从 0.911 ms 降到 0.200 ms。cuBLAS 的 GEMM 只用 2.457 ms，后续选择与归并却要 5.461 ms。

![第六轮 Nsight 记录中的首核和后续内核耗时](docs/results/l4-overview/kernels.svg)

图中为 GPU 内核用时之和。multi-4 固定每块四条查询，cuBLAS 首核只做 GEMM。下节测量的是主机发起到结果返回的整批时间。

**小索引需要足够多的并行块。** k 从 256 增到 257 时，dual 每块覆盖的行数从 1,024 增至 4,096。N=37,003 时，行方向只剩 10 个块。[规模实验](docs/results/l4-scale/README.md)中，10K、k=512 的六档批量均由 cuBLAS 连赢三轮。到 100K，cuBLAS 在同六档均落后。因此 N≤50K 且 k>256 直接走 cuBLAS，较小 k 主要用 single。50K 是经验分界。

**k=10 优先复用数据库读取。** [多查询融合实验](docs/results/l4-ncu/README.md)中，1M、B=32 时，把每块一条查询改为 16 条，首核 DRAM 读取从 19.03 GB 降至 576 MB。[跨规模复测](docs/results/l4-followup/README.md)中，1M、2.5M 的该配置均由 multi 连赢三轮。因此 k=10 在 N<500K 或 B≥24 时走 multi，其余走 dual。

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

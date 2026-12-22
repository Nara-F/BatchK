# BatchK

[English](README.md) | 简体中文

面向单张 GPU 的精确内积向量检索与自适应 Top-K 引擎。BatchK 扫描常驻显存的 FP32 索引，为每条查询返回分数最高的 `k` 行。其 **Adaptive** 分派器按索引行数 `N`、返回数量 `k` 和本次实际批量 `B` 选择计算路径，同一引擎实例即可处理满批与尾批，无需在线试跑或重建索引。

当前分派策略针对 **NVIDIA L4（`sm_89`）、FP32、`D=128`、`k=10–1024`、`B=1–32`**。

## 快速开始

构建时启用 CUTLASS，创建引擎时指定 `Scoring::adaptive`。下面把批量上限设为 32；如果最后一批只有 4 条查询，[选择器](src/cuda_engine.hpp)会按实际的 `B=4` 选择执行路径。

```cpp
batchk::Config cfg;
cfg.k = 128;
cfg.batch = 32;
auto engine = batchk::cuda_engine(db, cfg, batchk::Selection::automatic,
                                 batchk::Scoring::adaptive);
```

## 五个方案与实验演进

BatchK 的多条路径并非预先设计好的五种实现，而是随着每一轮实验暴露的瓶颈逐步引入。

### 1. `original`：单查询融合基线

最初的内核让每个线程块负责一条查询和一段索引，边算内积边维护局部 Top-K，最后跨块归并候选列表。[首轮实验](docs/results/l4-k/README.md)先针对块内选择做了扫描：随着 `k` 增大，反复取最大值逐渐变慢，基数排序开始占优。

### 2. `cuBLAS + Top-K`：整批矩阵乘法对照

为衡量一次算完整批内积的上限，[第二轮实验](docs/results/l4-gemm/README.md)引入未融合对照：先用 FP32 cuBLAS GEMM 写出完整的 `N × B` 分数矩阵，再用独立内核挑选 Top-K。即使多了一次写回和读取，在 `N=1M, B=32, k=10` 下整批 P50 仍从 **65.39 ms**（`original`）降至 **5.57 ms**，加速 **11.74×**。

### 3. `multi`：多查询复用索引

[Nsight Compute](docs/results/l4-ncu/README.md) 剖析显示，`original` 在 `N=1M, B=32, k=10` 下产生了 **19.03 GB** 的 DRAM 读取，L2 命中率只有 **0.43%**。先调整线程块排列让相邻查询尽量访问同一段索引后，读取量降至 **622 MB**。进一步让**一个线程块同时处理 16 条查询**得到 `multi`，读取量降至 **576 MB**，整批 P50 从 **7.26 ms** 降至 **2.36 ms**。后续跨规模复测中，`k=10, B=32` 在 1M 和 2.5M 上仍由 `multi` 连赢三轮。

### 4. `single` 与 `dual`：CuTe 分块 GEMM + 局部 Top-K 融合

[第四轮实验](docs/results/l4-cutlass/README.md)使用 CuTe 把分块矩阵乘法和局部 Top-K 放进同一内核，并对比了两种输出候选的频率：

- **`single`**：每处理完一个分块就写出一份候选列表。
- **`dual`**：默认在块内连续处理四个分块，先做局部合并再写出，跨块归并的列表数约为原来的四分之一。

在 72 个测点中，`dual` 拿到 **42 个**最低 P50，`single` 拿到 **18 个**。[后续剖析](docs/results/l4-followup/README.md)在 `N=1M, k=128, B=32` 下定位了收益来源：两者首核都约为 **3.4 ms**，后续归并却从 **0.911 ms**（`single`）降到 **0.200 ms**（`dual`）。同测点下，cuBLAS 矩阵乘法只需 **2.457 ms**，但后续选择与归并耗费 **5.461 ms**。

![第六轮 Nsight 记录中的首核和后续内核耗时](docs/results/l4-overview/kernels.svg)

*图为第六轮 Nsight 记录的 GPU 内核用时之和。`multi-4` 固定每块四条查询，`cuBLAS` 首核仅做矩阵乘法。下节测量的是主机发起到结果返回的整批延迟。*

### 5. `Adaptive`：按 `(N, k, B)` 动态选路

没有任何单一路径在所有配置下都最快。块内合并更多工作会减少并行块数：以 `N=37,003` 为例，`k` 从 256 增至 257 时，`dual` 每块覆盖的行数从 1,024 增至 4,096，行方向只剩 10 个块。[规模实验](docs/results/l4-scale/README.md)中，`k=512` 时 `cuBLAS` 在 10K 的六档批量均连赢三轮，到 100K 却全部落后。

| 路径 | 核心做法 | Adaptive 中的定位 |
|---|---|---|
| `original` | 每块 1 条查询，边算边选 | 仅作基准对照 |
| `cuBLAS + Top-K` | 完整 `N × B` FP32 GEMM + 独立 Top-K | `N ≤ 50K` 且 `k > 256`（经验分界） |
| `multi` | 每块 16 条查询共用索引读取 | `k=10` 及部分小 `B` 场景优先 |
| `single` | CuTe 分块 GEMM + Top-K，逐块输出 | 小索引上占优 |
| `dual` | CuTe 分块 GEMM + Top-K，四块合并输出 | 大索引默认主力 |

引擎初始化时按所有可达批量预留临时显存，切换路径时复用同一索引。服务示例仍默认使用 `multi`。

![按 N、k 和实际 B 选择 multi、single、dual 或 cuBLAS](docs/results/l4-overview/policy.svg)

*每个 `k` 区间内从左到右为 `B=1–4`、`5–23`、`24–32`，相邻相同的路径合并显示。例如 `N=100K, k=512` 时，`B=4` 走 `multi`，`B=8` 走 `dual`，`B=32` 走 `single`。*

## 实测结果

### 各规模整批 P50

单位为 **ms**（`L4, D=128, k=128, B=32`，单 lane）。每个规模在三个独立进程中运行，每点预热 5 次、计时 20 次，表中取三轮 P50 的中位数；Adaptive 列为单独实测。

| N | Adaptive | dual | single | multi | cuBLAS + Top-K | original |
|---:|---:|---:|---:|---:|---:|---:|
| 10K | **0.141** | 0.144 | 0.138 | 0.239 | 0.176 | 0.247 |
| 100K | **0.516** | 0.511 | 0.583 | 0.915 | 0.994 | 1.543 |
| 1M | **4.694** | 4.870 | 5.590 | 8.391 | 9.259 | 65.800 |
| 2.5M | **12.498** | 12.630 | 14.011 | 21.184 | 23.163 | 175.715 |

### 全网格覆盖与独立验证

四个规模各测 36 点（共 **144 点**）。在 **140/144** 个配置中，Adaptive 耗时不超过最快固定路径的 1.10 倍（`10K: 34`，`100K: 36`，`1M: 34`，`2.5M: 36`）。跨配置耗时比中位数为 **1.005**，P95 为 **1.074**，最大值为 **1.202×**（`N=1M, k=512, B=8`）。

![四个规模下 Adaptive 相对五条固定路径中最快者的耗时差](docs/results/l4-overview/scale.svg)

*每格为 `(Adaptive 延迟 / 最快固定路径延迟) - 1`。各路径独立计时，负值可能来自测量波动。*

以上四个规模参与了规则制定。在[五个未参与调参的验证规模](docs/results/l4-adaptive/README.md)（共 175 点）上，Adaptive 与 `single` 的 10% 覆盖率接近（分别为 **154** 和 **153** 点，`dual` 为 **107** 点）。最大回退点在 `N=70,001, k=257, B=7`，Adaptive 选了 `dual`，耗时为最快路径 `multi` 的 **1.567×**。

[复测方法与重绘](docs/results/l4-overview/README.md) · [144 点数据（CSV）](docs/results/l4-overview/summary.csv) · [FAISS 与显存对照](docs/results/l4-followup/README.md) · [全部实验](docs/results/README.md)

## 服务与混合负载

[C++ 回环服务](src/server.cpp)默认使用 `multi` 验证批量检索。在线请求优先，同类内按截止时间排序；在线批次未满时最多等待 50 µs，等待队列上限为 64，满时拒绝新请求。**持续在线负载下，离线任务存在饥饿风险。**

早期双 lane 闭环测试达到 **9,905 RPC/s**；独立的 Python 开环 EDF 实验在每秒 3,000 个在线请求下，离线吞吐中位数为 **33,414 QPS**。两者都包含调度开销，不代表裸内核延迟。部署、CPU 输入格式与历史数据见 [docs/serving-reference.md](docs/serving-reference.md)。

## 构建与复现

### 环境依赖

- Linux、GNU Make 4.3+、GCC
- CUDA 13.2（含 cuBLAS 与 CUDA Profiler API 开发头文件）、CUTLASS 4.2.1、NVIDIA L4（`sm_89`）
- 服务另需：`libgrpc++-dev`、`libprotobuf-dev`、`protobuf-compiler-grpc`、`protobuf-compiler`、`pkg-config`

### 常用命令

在仓库根目录执行：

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

[完整复现顺序](docs/results/l4-followup/README.md) · [范围与交接](docs/TODO.md)

## 限制与说明

- CUDA 引擎上限：`N ≤ 16M`、`B ≤ 32`、`k ≤ 1024`。
- CuTe 内核要求 `D = 128`。
- 计算分数相同时按行号升序排列；接近并列时，FP32 累加顺序可能影响名次。

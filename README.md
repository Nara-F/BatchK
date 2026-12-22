# BatchK

English | [简体中文](README.zh-CN.md)

Exact inner-product vector search on a single GPU with adaptive Top-K path selection. BatchK scans a GPU-resident FP32 index and returns the `k` highest inner products for each query in a batch. Its **Adaptive** dispatcher selects a search kernel for each call from index size `N`, result count `k`, and actual batch size `B`, allowing one engine instance to handle both full and partial batches without online benchmarking or index rebuilds.

The current dispatch policy targets **NVIDIA L4 (`sm_89`), FP32, `D=128`, `k=10–1024`, and `B=1–32`**.

## Quick Start

Build with CUTLASS and request `Scoring::adaptive` when constructing the engine. Below, `cfg.batch` sets the maximum batch size to 32. If a trailing batch contains only 4 queries, the [selector](src/cuda_engine.hpp) uses `B=4` to pick the execution path.

```cpp
batchk::Config cfg;
cfg.k = 128;
cfg.batch = 32;
auto engine = batchk::cuda_engine(db, cfg, batchk::Selection::automatic,
                                 batchk::Scoring::adaptive);
```

## Search Paths and Evolution

BatchK did not start with five fixed kernels. Each path was introduced to address a bottleneck measured in the preceding experiment.

### 1. `original` — Single-Query Fused Baseline

The initial kernel assigns each thread block one query and a slice of the index, computes inner products, tracks a local Top-K in place, and merges candidate lists across blocks. The [first sweep](docs/results/l4-k/README.md) focused on local selection inside the block: as `k` grows, radix sorting overtakes repeated maximum reductions.

### 2. `cuBLAS + Top-K` — Batched Matrix-Multiply Reference

To establish an upper bound for scoring an entire batch at once, the [second experiment](docs/results/l4-gemm/README.md) added an unfused baseline using FP32 cuBLAS GEMM to materialize the full `N × B` score matrix, followed by a separate Top-K selection kernel. Despite writing and reading back all scores, it cut latency at `N=1M, B=32, k=10` from **65.39 ms** (`original`) to **5.57 ms** — an **11.74× speedup**.

### 3. `multi` — Multi-Query Index Reuse

[Nsight Compute](docs/results/l4-ncu/README.md) traced the slow `original` run at `N=1M, B=32, k=10` to **19.03 GB** of DRAM reads and a **0.43%** L2 hit rate. Reordering the grid so adjacent queries scan the same index slice reduced DRAM reads to **622 MB**. Packing **16 queries into one thread block** produced `multi`, lowering reads further to **576 MB** and batch P50 from **7.26 ms** to **2.36 ms**. In later cross-scale tests at `k=10, B=32`, `multi` remained the winner across all three rounds at both 1M and 2.5M.

### 4. `single` and `dual` — CuTe Fused Tiled GEMM + Top-K

The [fourth experiment](docs/results/l4-cutlass/README.md) used CuTe to fuse tiled matrix multiplication with local Top-K inside a single kernel:

- **`single`** emits a candidate list after each tile.
- **`dual`** processes four tiles per block by default and merges their candidates locally before emitting one list, leaving roughly one quarter as many lists for the cross-block merge.

In the 72-point sweep, `dual` achieved the lowest P50 at **42 points** and `single` at **18**. [Follow-up profiling](docs/results/l4-followup/README.md) at `N=1M, k=128, B=32` showed where the gain came from: both first kernels took about **3.4 ms**, while subsequent merges dropped from **0.911 ms** (`single`) to **0.200 ms** (`dual`). Over the same point, cuBLAS GEMM took **2.457 ms**, followed by **5.461 ms** for selection and merging.

![First kernel and remaining GPU kernels from the round six Nsight captures](docs/results/l4-overview/kernels.svg)

*Summed GPU kernel times from round six Nsight captures. `multi-4` fixes four queries per block; the first `cuBLAS` kernel performs matrix multiplication only. The next section reports end-to-end host call latency.*

### 5. `Adaptive` — Dispatch Across `(N, k, B)`

No single path wins across every shape. Coarser work per block reduces the number of independent blocks available on smaller indexes: at `N=37,003`, raising `k` from 256 to 257 increases rows per block in `dual` from 1,024 to 4,096, leaving only 10 blocks along the row dimension. In the [scale experiments](docs/results/l4-scale/README.md) at `k=512`, `cuBLAS` won all three rounds across all six batch sizes at 10K, then fell behind at all six batch sizes at 100K.

| Path | Core idea | Role in Adaptive |
|---|---|---|
| `original` | 1 query/block, fused score + local Top-K | Benchmark baseline only |
| `cuBLAS + Top-K` | Full `N × B` FP32 GEMM + separate Top-K | Selected for `N ≤ 50K` and `k > 256` (interpolated cutoff) |
| `multi` | 16 queries/block sharing index reads | Frequently selected at `k=10` (and small-`B` cases) |
| `single` | CuTe tiled GEMM + Top-K, emit per tile | Favored on smaller indexes |
| `dual` | CuTe tiled GEMM + Top-K, 4-tile local merge | General default on larger indexes |

The engine allocates scratch space for all reachable batch sizes at construction time and shares the resident index across all paths. The serving example still defaults to `multi`.

![Dispatch by N, k and actual B across multi, single, dual and cuBLAS](docs/results/l4-overview/policy.svg)

*Within each `k` group, columns correspond to `B=1–4`, `5–23`, and `24–32`. Adjacent identical choices share a cell. For example, at `N=100K, k=512`, `B=4` uses `multi`, `B=8` uses `dual`, and `B=32` uses `single`.*

## Benchmarks

### Latency by Index Size

Batch P50 in **milliseconds** at a common operating point (`L4, D=128, k=128, B=32`, single lane). Each size ran in three independent processes with 5 warm-ups and 20 timed calls per point; entries are the median of the three P50s. Adaptive was timed separately.

| N | Adaptive | dual | single | multi | cuBLAS + Top-K | original |
|---:|---:|---:|---:|---:|---:|---:|
| 10K | **0.141** | 0.144 | 0.138 | 0.239 | 0.176 | 0.247 |
| 100K | **0.516** | 0.511 | 0.583 | 0.915 | 0.994 | 1.543 |
| 1M | **4.694** | 4.870 | 5.590 | 8.391 | 9.259 | 65.800 |
| 2.5M | **12.498** | 12.630 | 14.011 | 21.184 | 23.163 | 175.715 |

### Full-Grid Coverage and Validation

Across 36 configurations per size (**144 points total**), Adaptive finished within 10% of the fastest fixed path in **140/144** cases (`10K: 34`, `100K: 36`, `1M: 34`, `2.5M: 36`). The median latency ratio to the best fixed path was **1.005**, P95 was **1.074**, and the worst ratio was **1.202×** (`N=1M, k=512, B=8`).

![Adaptive latency gap to the fastest of five fixed paths across four sizes](docs/results/l4-overview/scale.svg)

*Each cell shows `(Adaptive / fastest fixed path) - 1`. Negative values can arise from independent timing variation.*

The four sizes above informed the policy. On [five held-out validation sizes](docs/results/l4-adaptive/README.md) (175 points), Adaptive and `single` had similar 10% coverage (**154** and **153** points, compared with **107** for `dual`). The largest miss occurred at `N=70,001, k=257, B=7`, where Adaptive chose `dual` and took **1.567×** the time of `multi`.

[Protocol and plot scripts](docs/results/l4-overview/README.md) · [All 144 points (CSV)](docs/results/l4-overview/summary.csv) · [FAISS and memory comparisons](docs/results/l4-followup/README.md) · [Experiment index](docs/results/README.md)

## Serving and Mixed Workloads

The [C++ loopback service](src/server.cpp) exercises batched search using `multi` by default. Online requests have strict priority with earliest-deadline-first ordering within each class. Underfilled online batches wait up to 50 µs, and the queue rejects requests beyond 64 waiting items. **Offline work can starve under sustained online load.**

Earlier closed-loop throughput reached **9,905 RPC/s** with two lanes. A separate Python open-loop EDF experiment reached median **33,414 offline QPS** at 3,000 online arrivals/s. Neither workload measures standalone kernel latency. See [docs/serving-reference.md](docs/serving-reference.md) for deployment details, CPU input format, and historical runs.

## Build and Reproduce

### Requirements

- Linux, GNU Make 4.3+, GCC
- CUDA 13.2 (with cuBLAS and CUDA Profiler API headers), CUTLASS 4.2.1, NVIDIA L4 (`sm_89`)
- For serving: `libgrpc++-dev`, `libprotobuf-dev`, `protobuf-compiler-grpc`, `protobuf-compiler`, `pkg-config`

### Commands

Run from the repository root:

```sh
make check
export CUTLASS_HOME=/path/to/cutlass-4.2.1
make build/sweep build/cuda_test build/l4_lanes serving
build/cuda_test cutlass
build/sweep 100000 128 20 scale 0 32
build/sweep 37003 128 20 validate 0 32
bash tests/service.sh 2 32 2 50051 10
bash tests/service.sh 2 32 2 50051 1024
# Requires GPU performance counter access
bash tests/l4_profile.sh
```

[Full reproduction sequence](docs/results/l4-followup/README.md) · [Scope and handoff](docs/TODO.md)

## Limits and Notes

- CUDA engine limits: `N ≤ 16M`, `B ≤ 32`, `k ≤ 1024`.
- CuTe kernels require `D = 128`.
- Equal computed scores are ordered by ascending row ID; FP32 accumulation order can affect near ties.

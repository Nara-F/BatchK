# BatchK — Exact GPU Vector Search and Adaptive Top-K

English | [简体中文](README.zh-CN.md)

BatchK scans a GPU-resident index and returns the k highest inner products for each query. **Adaptive chooses a path for each call using index size N, result count k and actual batch size B.** The same engine handles full and partial batches. The current policy targets NVIDIA L4, FP32 and D=128, with k=10–1024 and B=1–32.

## 1 · How Adaptive selects a path

The [selector](src/cuda_engine.hpp) uses fixed thresholds with no online benchmarking. **Dual** covers the general case, with exceptions for small indexes and k=10. Build with CUTLASS and request Adaptive explicitly. The serving example still defaults to multi.

```cpp
batchk::Config cfg;
cfg.k = 128;
cfg.batch = 32;
auto engine = batchk::cuda_engine(db, cfg, batchk::Selection::automatic,
                                 batchk::Scoring::adaptive);
```

![Dispatch by N, k and actual B across multi, single, dual and cuBLAS](docs/results/l4-overview/policy.svg)

Within each k group, the columns represent B=1–4, 5–23 and 24–32. Adjacent identical choices share a cell. For example, at N=100K and k=512, B=4 uses multi, B=8 uses dual and B=32 uses single. The engine sizes scratch space for all reachable batch sizes at construction and shares the index across paths.

## 2 · Why these paths

**Dual reduces merge work on large indexes.** Both single and dual fuse scoring with local Top-K to avoid writing a full N×B score matrix. Single emits candidates after each step. Dual accumulates four steps by default. In the [Nsight experiment](docs/results/l4-followup/README.md) at 1M, k=128 and B=32, both first kernels took about 3.4 ms. Dual cut subsequent merges from 0.911 to 0.200 ms. The cuBLAS GEMM took only 2.457 ms, followed by 5.461 ms for selection and merging.

![First kernel and remaining GPU kernels from the round six Nsight captures](docs/results/l4-overview/kernels.svg)

These are summed GPU kernel times. Multi-4 uses four queries per block. The first cuBLAS kernel performs GEMM alone. The next section times the full host call through result delivery.

**Small indexes need enough parallel blocks.** Moving from k=256 to 257 increases the rows covered by each dual block from 1,024 to 4,096. At N=37,003 this leaves just ten blocks along the row dimension. In the [scale experiments](docs/results/l4-scale/README.md) at k=512, cuBLAS won all three rounds at all six batch sizes for 10K and fell behind at all six for 100K. Adaptive therefore uses cuBLAS above k=256 for N≤50K and mostly single for smaller k. The 50K cutoff is an interpolation.

**Multi shares index reads for k=10.** At 1M and B=32, [grouping 16 queries per block](docs/results/l4-ncu/README.md) reduced first-kernel DRAM reads from 19.03 GB to 576 MB compared with one query per block. Multi also won [three rounds](docs/results/l4-followup/README.md) at both 1M and 2.5M for this batch size and k. For k=10, Adaptive uses multi when N&lt;500K or B≥24 and dual otherwise.

## 3 · Measured results by index size

**Batch P50 in milliseconds at a common operating point.** L4, D=128, k=128, B=32, one lane. Each size ran in three independent processes with five warm-ups and 20 timed calls per point. Each entry is the median of three P50s. Adaptive was timed separately.

| N | Adaptive | dual | single | multi | cuBLAS + Top-K | original |
|---:|---:|---:|---:|---:|---:|---:|
| 10K | **0.141** | 0.144 | 0.138 | 0.239 | 0.176 | 0.247 |
| 100K | **0.516** | 0.511 | 0.583 | 0.915 | 0.994 | 1.543 |
| 1M | **4.694** | 4.870 | 5.590 | 8.391 | 9.259 | 65.800 |
| 2.5M | **12.498** | 12.630 | 14.011 | 21.184 | 23.163 | 175.715 |

**Full grid.** Across 36 configurations per size, Adaptive finished within 10% of the fastest fixed path in **140/144** cases. Counts from 10K to 2.5M were 34, 36, 34 and 36. The median ratio across configurations was 1.005 and P95 was 1.074. The largest ratio was 1.202× at N=1M, k=512, B=8.

![Adaptive latency gap to the fastest of five fixed paths across four sizes](docs/results/l4-overview/scale.svg)

Each cell shows Adaptive latency divided by the lowest fixed latency at that point, minus one. Negative gaps can arise from independent timing variation. These sizes informed the policy. On [five separate validation sizes](docs/results/l4-adaptive/README.md), Adaptive and single had similar coverage, with 154 and 153 of 175 points within 10%, compared with 107 for dual. At N=70,001, k=257 and B=7, Adaptive chose dual and took 1.567× the time of multi, the fastest path.

[Protocol and figure generation](docs/results/l4-overview/README.md) · [All 144 points](docs/results/l4-overview/summary.csv) · [FAISS and memory comparisons](docs/results/l4-followup/README.md) · [Experiment index](docs/results/README.md)

## Serving and mixed workloads

The [C++ loopback service](src/server.cpp) exercises batched search with multi by default. Online work takes priority, with earliest deadline first within each class. Underfilled online batches wait up to 50 µs. The queue holds 64 waiting requests and rejects overflow. **Offline work can starve under sustained online load.** Earlier closed-loop throughput reached 9,905 RPC/s with two lanes. The separate Python open-loop EDF experiment reached median 33,414 offline QPS at 3,000 online arrivals/s. Neither workload measures standalone kernel latency. [Deployment, CPU format and historical runs](docs/serving-reference.md)

## Build and reproduce

Linux, GNU Make 4.3+, GCC, CUDA 13.2 with cuBLAS and CUDA Profiler API headers, CUTLASS 4.2.1 and an L4 (sm_89). Serving also needs libgrpc++-dev, libprotobuf-dev, protobuf-compiler-grpc, protobuf-compiler and pkg-config. Run from the repository root.

```sh
make check
export CUTLASS_HOME=/path/to/cutlass-4.2.1
make build/sweep build/cuda_test build/l4_lanes serving
build/cuda_test cutlass
build/sweep 100000 128 20 scale 0 32
build/sweep 37003 128 20 validate 0 32
bash tests/service.sh 2 32 2 50051 10
bash tests/service.sh 2 32 2 50051 1024
# Nsight Compute with GPU performance counter access
bash tests/l4_profile.sh
```

[Full reproduction sequence](docs/results/l4-followup/README.md) · [Scope and handoff](docs/TODO.md). The CUDA engine caps N at 16M, B at 32 and k at 1024. CuTe requires D=128. Equal computed scores use ascending row IDs. FP32 accumulation order can affect near ties.

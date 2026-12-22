# BatchK — GPU Exact Vector Search & Top-K Optimization

English | [简体中文](README.zh-CN.md)

BatchK studies exhaustive inner-product retrieval on one GPU. It measures how database traffic, a full score matrix and parallel Top-K selection affect latency as the index and query batch grow.

## Results on NVIDIA L4

D=128, FP32, B=32. Each cell shows **batch P50 in ms at k=128 / sampled process peak in MiB at k=1024**. The two measurements use separate runs and different k. BatchK latency is the median of three independent rounds. FAISS GPU FlatIP has one run per size with 30 timed searches. Both use host inputs and outputs, with different C++ and Python call overheads.

| N | Original Fusion | cuBLAS + Top-K | Multi | CuTe single | CuTe dual | FAISS GPU |
|---:|---:|---:|---:|---:|---:|---:|
| 100K | 1.581 / 280 | 1.000 / 302 | 0.910 / 280 | 0.573 / 280 | **0.518 / 252** | 0.570 / 1784 |
| 1M | 65.769 / 1050 | 9.245 / 1182 | 8.415 / 1050 | 5.699 / 1050 | **4.839 / 774** | 5.812 / 2228 |
| 2.5M | 175.662 / 2330 | 23.208 / 2644 | 21.166 / 2330 | 14.328 / 2330 | **12.726 / 1644** | 14.386 / 2966 |

At k=1024 the latency ranking changes. At 2.5M, FAISS takes 18.433 ms and dual takes 25.594 ms while saving 1322 MiB. At k=10, multi wins all three BatchK rounds at B=32 on 1M and 2.5M. The [previous adaptive policy](docs/results/l4-followup/README.md) (`b4e4d56`) took 1.98× the cuBLAS time at N=37,003, k=512, B=7.

The [current opt-in policy](src/cuda_engine.hpp) selects cuBLAS FP32 + Top-K for N≤50,000 and k>256, including that regression case. The [six-path validation](docs/results/l4-adaptive/README.md) separates this known size from five new index sizes. Across 175 new configurations, Adaptive was within 10% of the fastest fixed path in 154 cases, single in 153 and dual in 107. The worst Adaptive ratio was 1.567×. The server still defaults to multi-query Fusion.

[Measurement details and Pareto chart](docs/results/l4-followup/README.md) · [P50, P95 and QPS](docs/results/l4-followup/summary.csv) · [Round winners](docs/results/l4-followup/winners.csv) · [Experiment index](docs/results/README.md)

## GPU optimization

1. **Reuse database loads across queries.** At 1M, B=32, k=10, grouping 16 queries and scheduling adjacent groups on the same stripe cut [DRAM reads](docs/results/l4-ncu/README.md) from 19.03 GB to 576 MB. Increasing BLOCK_B to 32 raised registers per thread from 80 to 144 and reduced active warp occupancy from 49.62% to 16.63%. Ideal fused intensity rises from 0.5 to 16 FLOP/byte for B=1…32, below the L4 FP32 roofline knee of 101. At k=128, B=32, the separate selection kernel after cuBLAS already takes 5.26 ms versus 2.46 ms for scoring.
2. **Choose by k.** Repeated maximum reduction handles small lists. The [original sweep](docs/results/l4-k/README.md) places the radix crossover around k=16–20 depending on B. CuTe uses warp selection through 32, bitonic sorting and merging through 256, then CUB BlockRadixSort through 1024. Holding the radix algorithm and tile fixed, increasing k from 256 to 257 changes first-kernel time by less than 2% in the six tested configurations.
3. **Fuse the epilogue.** Single emits candidates per tile. Dual combines four steps before emitting. Both avoid the full N×B score write and reread. At 1M, B=32, k=128 their profiled first kernels both take about 3.4 ms. Subsequent merges take 0.91 and 0.20 ms respectively. [Ablations and counters](docs/results/l4-followup/README.md) cover 2, 4 and 8 steps.

## Serving and mixed workloads

The [C++ loopback service](src/server.cpp) exercises batched search with multi by default. Online work takes priority, with earliest deadline first within each class. Underfilled online batches wait up to 50 µs. The queue holds 64 waiting requests and rejects overflow. **Offline work can starve under sustained online load.** Earlier closed-loop throughput reached 9,905 RPC/s with two lanes. The separate Python open-loop EDF experiment reached median 33,414 offline QPS at 3,000 online arrivals/s. Neither workload measures standalone kernel latency. [Deployment, CPU format and historical runs](docs/serving-reference.md)

## Build and reproduce

Linux, GNU Make 4.3+, GCC, CUDA 13.2 with cuBLAS and CUDA Profiler API headers, CUTLASS 4.2.1 and an L4 (sm_89). Serving also needs libgrpc++-dev, libprotobuf-dev, protobuf-compiler-grpc, protobuf-compiler and pkg-config. Run from the repository root.

```sh
make check
export CUTLASS_HOME=/path/to/cutlass-4.2.1
make build/sweep build/cuda_test build/l4_lanes serving
build/cuda_test cutlass
build/sweep 100000 128 20 cutlass 0 32
build/sweep 37003 128 20 validate 0 32
bash tests/service.sh 2 32 2 50051 10
bash tests/service.sh 2 32 2 50051 1024
# Nsight Compute with GPU performance counter access
bash tests/l4_profile.sh
```

[Full reproduction sequence](docs/results/l4-followup/README.md) · [Scope and handoff](docs/TODO.md). The CUDA engine caps N at 16M, B at 32 and k at 1024. CuTe requires D=128. Equal computed scores use ascending row IDs. FP32 accumulation order can affect near ties.

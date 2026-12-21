# BatchK

BatchK runs exhaustive inner-product Top-K retrieval and measures how much offline work a single GPU can finish while serving online queries.

[L4 experiment reports and figures](docs/results/README.md) · [Scale study](docs/results/l4-scale/README.md) · [Next steps](docs/TODO.md)

## C++ CUDA serving

A resident GPU index serves exact inner-product Top-K (default 10) over unary gRPC. The C++ path has its own CUDA kernels and does not depend on Python for serving. The Python experiments below remain a separate reference workload.

On Linux with GNU Make 4.3+, GCC, CUDA Toolkit 13.2 including cuBLAS and CUDA Profiler API development files, and the Debian packages `libgrpc++-dev libprotobuf-dev protobuf-compiler-grpc protobuf-compiler pkg-config`, run the following from the repository root. Set `CUDA_HOME` to the toolkit root and `ARCH` to your GPU target (default `sm_89` for L4).

```sh
make check
make serving
build/cuda_test
bash tests/service.sh
```

For a minimal interactive demo, start a local server in one terminal.

```sh
printf '10 2\n1 0\n0 1\n2 1\n3 2\n4 3\n5 4\n6 5\n7 6\n8 7\n9 8\n' > build/demo.db
build/server build/demo.db 2 32 50051
```

In another terminal run `build/client '1 0'` to get row 9 with score 9 first, followed by rows 8 through 2, then 0 and 1. Run `build/client '1 0' 16 625` for 10,000 loopback calls. Stop with Ctrl-C. The text format is N D followed by N rows of D finite floats. Supported sizes are 10–16,000,000 rows and 1–2,048 columns subject to available memory. The CLI arguments after the database select worker lanes (1–16), maximum batch (1–32) and port. The client takes a quoted query followed by optional thread count, calls per thread and port.

The [protobuf API](src/search.proto) accepts a vector and background flag. Use a gRPC deadline (server cap 30 s). The plaintext endpoint binds to loopback only. Synchronous RPC handlers wait on C++ futures with a bounded gRPC thread budget. In-process callers can submit asynchronously to [Runtime](src/runtime.hpp). The server admits up to 64 waiting requests plus running batches. Online requests precede background work, with earliest deadline first within each class. Workers hold underfilled online batches for up to 50 µs, skip the hold near expiry, and fill unused slots from queued background work. Overload returns RESOURCE_EXHAUSTED. Expired work is skipped before dispatch or discarded after execution. Running kernels cannot be preempted. Background work can starve under sustained online saturation.

The read-only database is transposed once. At k=10 a CUDA block scores 256 rows, retains ten winners, and a second kernel merges stripes. Accumulation is FP32 FMA with ascending row IDs for ties. Close scores may differ from the CPU double reference. Each lane owns a nonblocking stream, completion event, pinned staging buffers and fixed device scratch. Completion gates reuse. No device-wide barrier or per-batch CUDA allocation is needed in steady state. The service assumes one visible GPU and returns INTERNAL on execution failure. Restart after a fatal device error.

### Varying k

Append k after the server port and the expected count after the client port.
Each server uses one k for all requests, with 10 ≤ k ≤ min(N, 1024).
For example, with at least 1024 rows use `build/server data.db 1 32 50051 1024`.
The wire format is unchanged.

The provisional default above 10 sorts 1024 scores per block using CUB radix
sort and merges pairs of sorted lists, keeping k at each level. Each output
rank uses a binary search. This avoids repeated scans of all stripe winners.
The original repeated selection is limited to k ≤ 256 by its stripe width.
The [L4 sweep](docs/results/l4-k/README.md) reports workload-specific crossover points. The service still uses the provisional default.

```sh
make build/sweep
build/sweep 100000 128 100 > build/sweep.csv
# After make serving
bash tests/service.sh 2 32 2 50051 1024
```

The sweep checks integer-valued queries against the CPU reference and checks
all-zero ties before timing. It reports single-lane batch latency and aggregate
queries/s including transfers and host result construction, excluding RPC and
queueing. Compare p50 and p95 at the same batch and k across repeated runs.

### FP32 scoring comparison

The [L4 comparison](docs/results/l4-gemm/README.md) measures the fused path
against cuBLAS with the same Top-K selector per point. Use
`build/sweep 100000 128 50 compare` for independently warmed scoring paths.
The factory accepts `Scoring::cublas` for GEMM or `Scoring::fused` for the
original one-query kernel. The server defaults to `Scoring::tiled` with
automatic query grouping for D=128. Single queries and other dimensions
keep the original path. A fifth argument overrides BLOCK_B for benchmarks.

### Multi-query Fusion

See the [experiment index](docs/results/README.md) and [L4 hardware counters](docs/results/l4-ncu/README.md).
The new path uses warp integer reductions (target sm_80 or newer). Each
thread block stages a group of queries in shared memory, reuses each loaded
database value across that group and retains local winners per query.
The fastest-varying grid coordinate selects the query group so neighboring
blocks can reuse the same stripe through L2. The original sweep and
`compare` modes still measure the original kernels.

```sh
make build/cuda_test build/sweep
build/cuda_test
build/sweep 1000000 128 20 tiles
build/sweep 1000000 128 30 tiles verify
```

In these two modes the block_b column encodes -2 for automatic grouping,
-1 for cuBLAS, 0 for original Fusion, and positive numbers for forced groups.
The engine API itself uses zero for automatic grouping.

### CUTLASS single and dual tiling

Optional experiments use the CUTLASS 4.2.1 CuTe FP32 SIMT GEMM primitive
and a custom in-kernel Top-K epilogue. Set CUTLASS_HOME to the unpacked
CUTLASS source root. The regular build does not require CUTLASS.

```sh
export CUTLASS_HOME=/path/to/cutlass-4.2.1
make -j2 build/sweep build/cuda_test
build/cuda_test cutlass
for n in 100000 1000000; do
    build/sweep "$n" 128 20 cutlass > "build/warp$n.csv"
done
```

Use `Scoring::cutlass` for one output prefix per GEMM tile or
`Scoring::cutlass_dual` to merge up to four consecutive tiles on chip.
Both require D=128 and Selection::automatic. The benchmark includes
original Fusion, cuBLAS FP32 + Top-K and Multi-Query Fusion for comparison.
See the [measurements](docs/results/l4-cutlass/README.md). Neither
experiment changes the server default.

### Scale tests and optional L4 dispatch

`cuda_index(db)` uploads a column-major database with at most 32 MiB of
host transpose scratch. Use the returned shared index with
`cuda_engine(index, cfg, Selection::automatic, Scoring::adaptive)` to enable
the experimental D=128 policy in a CUTLASS build. The selector in
[src/cuda_engine.hpp](src/cuda_engine.hpp) uses the actual batch length.
Each lane reserves scratch for its largest reachable combination. The default
server continues to use multi-query Fusion. The 16M size limit assumes the
database and scratch fit. Large indexes were tested with one lane only.

```sh
make CUTLASS_HOME=/path/to/cutlass-4.2.1 build/sweep build/cuda_test
build/cuda_test cutlass
# Arguments after the mode select the starting rotation and max batch.
build/sweep 100000 128 50 adaptive 0 32
build/sweep 2500000 128 20 cutlass 0 32
# Stress subset: k = 10, 128, 256, 1024
build/sweep 16000000 128 10 cutlass 0 32 stress
```

Rebuild the scale figures and tables from the checked-in CSVs with
`python3 tests/summarize_scale.py` and rsvg-convert. See the
[measurement notes](docs/results/l4-scale/README.md) for timing scope.

### Loopback results on one NVIDIA L4

Each configuration was run three times on revision `1b8bf16`, with a new process each time and rotating test order. The table reports the median of the three per-run measurements. The batch column is the configured maximum. With 16 synchronous clients the effective batch cannot exceed 16.

| CUDA lanes | Max batch | Successful RPC/s | Client p50 (µs) | Client p99 (µs) |
|---:|---:|---:|---:|---:|
| 1 | 1 | 5,344 | 2,039 | 3,215 |
| 1 | 32 | 9,799 | 1,574 | 2,494 |
| 2 | 32 | 9,905 | 1,549 | 2,507 |

All 90,000 timed calls succeeded. Batching on one lane increased median throughput by 83.4% over one-at-a-time dispatch. A second lane added 1.1% over single-lane batching and did not improve median p99. Use one batched lane for simplicity on this workload. The demo selects two to exercise concurrent execution.

The workload uses 100,000 rows of dimension 128, one repeated query and a shared channel. Sixteen threads each issue 625 calls, with every fourth thread marked background. Each run checks a malformed request and a known answer before timing. QPS includes thread startup. Client latency covers the synchronous RPC through receipt of the reply. The distribution combines both priorities. A closed loop throttles arrivals when the server slows down, so these percentiles cannot be compared directly with the Python open-loop deadline experiment.

```sh
for r in 0 1 2; do bash tests/ablation.sh "$r"; done
# Separate diagnostic run with Nsight Systems on PATH
bash tests/profile.sh
```

The unprofiled service runs and [per-run data](docs/results/runtime.json) are separate from the Nsight Systems 2026.3.2 trace. The CUDA test builds three indexes in sequence, each using two streams. Across 20 kernel launches, three cross-stream kernel pairs overlapped for 28.704, 20.863 and 9.536 µs. One device-to-host copy overlapped a kernel on the other stream for 1.216 µs. These values come from intersecting CUDA activity intervals in the SQLite export. Overlap depends on scheduling. A trace establishes concurrency in this run, without attributing a speedup to overlap alone.

## Python baseline L4 results

On one NVIDIA L4, deadline-aware batching sustained **33,189–33,623 offline queries/s** at 3,000 scheduled online queries/s. All three mixed runs met both limits (p99 ≤1,216 µs and timeouts ≤1%). Each run had 10,000 online arrivals. The workload uses generated vectors and a repeated held-out arrival trace. These figures describe this operating point only.

| Mixed policy | Online p99 (µs), runs 1–3 | Timeouts per 10,000 | Median offline QPS | Runs within budget |
|---|---|---|---:|---:|
| Single | 874 / 888 / 900 | 0 / 24 / 35 | 176 | 3/3 |
| Fixed | 1,334 / 1,322 / 1,324 | 1,457 / 1,207 / 1,617 | 45,644 | 0/3 |
| EDF | 1,180 / 1,172 / 1,184 | 21 / 25 / 16 | 33,414 | 3/3 |

EDF is the preferred mixed policy here. Single left little room for background work and fixed missed the online deadline too often. EDF had as little as 32 µs p99 headroom. Recalibrate on a new machine. For bursts of eight without background traffic, single missed over 62% of deadlines in every run. Both batching policies stayed within budget.

| Resident search | Batch 1 (µs) | Batch 8 (µs) | Batch 32 (µs) | Largest observed reserved delta (MiB) |
|---|---:|---:|---:|---:|
| cuBLAS + selection | 163.5 | 285.1 | 470.9 | 80 |
| Tiled + merge | 1,517.5 | 1,481.1 | 1,492.8 | 64 |
| Faiss GPU FlatIP | 274.2 | 397.9 | 476.5 | 1,598 |

Cells show medians of three run medians. Full scoring was faster than tiled search at every tested batch size. Tiling reduced the retained allocation but required seven scoring passes and repeated merges. Faiss reserves scratch space by default. At batch 32 the full path and Faiss were close. No general speed advantage is inferred.

[Per-run records](docs/results/runtime.json) and the [manifest](docs/results.json) cover revision `1b8bf16`. The Python code is unchanged from the [original calibration and results](docs/results/l4.json) at `c90d37e`. The new runs reuse its frozen deadline. In steady online-only traffic the first single-dispatch run was an outlier (27,668 µs p99 vs 589 and 581 µs). It is retained in the records. The cause is unknown.

## Quick start

The C++17 CPU reference accumulates float inputs in double precision and orders equal scores by ascending row ID.

Run `make check` with GNU Make and a C++17 compiler. The suite includes 100 seeded comparisons against integer scores and full sorting. No GPU is required for these checks. Python 3.9+ runs the scheduler tests.

## CPU search

After `make check`, pipe N, dimension, K and block length followed by the query and N rows into the CLI.

```sh
printf '4 2 3 2\n1 1\n1 1\n-2 5\n1 1\n2 -3\n' | build/batchk
```

Expected zero-based row IDs and scores

```text
1 3
0 2
2 2
```

The database stays in memory. The search retains only the current block and O(K) merge storage. Blocks shorter than K are valid.

## L4 experiment

Use Linux x86-64, Python 3.11, an NVIDIA driver supporting CUDA 12.9 and an idle GPU. Run from the repository root.

```sh
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
lib=$VIRTUAL_ENV/lib/python3.11/site-packages/nvidia
export LD_LIBRARY_PATH=$lib/cuda_runtime/lib:$lib/cuda_nvrtc/lib:$lib/cublas/lib
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NVIDIA_TF32_OVERRIDE=0
bash src/smoke.sh
python src/replay.py
# Freeze twice the calibrated p99 before collecting held-out results.
for r in 0 1 2; do bash src/round.sh 1216 "$r"; done
```

The last command reproduces the original budget in microseconds. For a new calibration substitute its printed budget. Each process generates the same float32 Gaussian database (seed 8401, 100000 × 128, K=10). The smoke test uses 37 × 7 with duplicates, a zero query and blocks of three. GPU comparisons use float64 exhaustive scores and a per-row dot-product error allowance. Faiss may choose any boundary tie. The custom CUDA reduction orders equal scores by ID, selects ten per 1024-row stripe, then merges winners. Tiled search also merges across 16384-row blocks.

Each backend gets a fresh process. The database and queries are GPU resident for search timing. Each batch size gets verification, five warmups and 50 synchronized wall-clock samples including Python dispatch and selection. Memory deltas after each batch include retained workspace, context growth and Faiss scratch reservations. These snapshots can miss transient peaks.

Replay uses the full cuBLAS path and a single synchronous dispatcher. Query IDs cycle through disjoint banks of 4096 online and offline vectors. A seeded open-loop schedule injects 3000 online requests/s with 0–49 µs jitter, individually or in groups of eight. Mixed adds a permanent offline backlog to steady arrivals. Calibration uses seed 41 and held-out arrivals use 2701. Each trace has 10000 arrivals. Policy order rotates by round.

* Single serves online first, one query per dispatch.
* Fixed fills 32 slots online first, waiting up to 400 µs when underfilled.
* EDF uses FIFO for equal relative deadlines. It allows up to 32, 8 or 1 total slots for background filling at remaining slack ≥800, ≥500 or below 500 µs respectively, preserving all selected online work. Idle dispatches take eight background queries.

Latency starts at scheduled arrival and ends after host result copies. Late results count as timeouts and remain in p99. Queues drain without rejection or eviction. A run violates the budget above 1% failures or p99 above the deadline. Offline throughput counts only results returned by the final arrival plus 333 µs. Lag includes time until the dispatcher notices arrivals. Queue and batch hold partition subsequent waiting. Copy totals include host packing and both transfers. Execution totals include dispatch and synchronization. This in-process benchmark excludes network and client costs.

The initial tuning run (seed 2401, revision 0e09b36) missed the mixed deadline on 201/10000 EDF requests. Mean dispatch cost including copies was about 638 µs, already above the original 600 µs full-batch threshold. The 800 and 500 µs thresholds leave headroom for host overhead and variance. These are L4-specific heuristics, without a hard latency guarantee.

## Separate memory check

On the original Python revision `c90d37e`, a fresh installation passed the smoke test. In a separate profiling pass, sampled process peaks were 266 MiB for cuBLAS, 250 MiB for tiled search and 1,784 MiB for Faiss (74, 96 and 91 samples respectively). These include CUDA context and library allocations. A 10 ms polling interval can miss short spikes. Exclude profiling runs from latency comparisons.

From a second shell on an otherwise idle GPU, run the following while executing `bash src/bench.sh`. Group samples by process ID in launch order and take the maximum per PID.

```sh
nvidia-smi --query-compute-apps=pid,used_gpu_memory --format=csv,noheader,nounits --loop-ms=10
```

"""L4 FlatIP control. Set NVIDIA_TF32_OVERRIDE=0 before starting Python."""
import argparse
import os
import time
import numpy as np
import faiss

parser = argparse.ArgumentParser()
parser.add_argument('n', type=int)
parser.add_argument('runs', type=int)
parser.add_argument("--memory", action="store_true", help="only B=32, k=1024")
args = parser.parse_args()
if os.getenv('NVIDIA_TF32_OVERRIDE') != '0':
    parser.error('set NVIDIA_TF32_OVERRIDE=0')
rng = np.random.RandomState(42)
# Match the raw std::mt19937 words and modulo in tests/sweep.cpp.
def rows(n):
    a = rng.randint(0, 2**32, (n, 128), dtype=np.uint32)
    return (a % 17).astype(np.float32) - 8

db = rows(args.n)
db[-1] = db[0]
q = rows(32)
res = faiss.StandardGpuResources()
cfg = faiss.GpuIndexFlatConfig()
cfg.useFloat16 = False
idx = faiss.GpuIndexFlatIP(res, 128, cfg)
idx.add(db)
truth = db @ q.T
truth.partition(args.n - 1024, axis=0)
truth = np.sort(truth[-1024:], axis=0)[::-1].T.copy()
print('n,d,k,batch,mode,runs,p50_us,p95_us,qps')
for k in (10, 32, 128, 256, 512, 1024):
    for b in (1, 2, 4, 8, 16, 32):
        if args.memory and (k != 1024 or b != 32):
            continue
        batch = q[:b]
        scores, ids = idx.search(batch, k)
        assert np.array_equal(scores, truth[:b, :k])
        assert np.all((ids >= 0) & (ids < args.n))
        for query, row, values in zip(batch, ids, scores):
            assert len(set(row)) == k and np.array_equal(db[row] @ query, values)
        for _ in range(5):
            idx.search(batch, k)
        times = []
        for _ in range(args.runs):
            start = time.perf_counter_ns()
            idx.search(batch, k)
            times.append((time.perf_counter_ns() - start) / 1000)
        times.sort()
        print(args.n, 128, k, b, 'faiss', args.runs, times[(args.runs-1)//2],
              times[(95*args.runs-1)//100], 1e6*b*args.runs/sum(times), sep=',', flush=True)

"""Resident float32 exact IP backends. Run each benchmark in a fresh process."""
import argparse
import json
import time
import numpy as np
import cupy as cp

# Each block selects from one stripe. A second pass merges stripe winners.
select = cp.RawKernel(r'''
extern "C" __global__ void select_k(const float *x, const long long *ids,
        float *out, long long *idx, int n, int width, int k, int offset, int merge) {
    __shared__ float s[256];
    __shared__ long long i[256];
    int t = threadIdx.x, q = blockIdx.y, start = blockIdx.x * width;
    int dst = (q * gridDim.x + blockIdx.x) * k;
    float prev = __int_as_float(0x7f800000);
    long long last = -1;
    for (int r=0; r<k; ++r) {
        float best = -__int_as_float(0x7f800000);
        long long id = 0x7fffffffffffffffLL;
        for (int j=start+t; j<min(n,start+width); j+=256) {
            float v=x[q*n+j];
            long long a=merge ? ids[q*n+j] : offset+j;
            if ((v<prev || (v==prev && a>last)) &&
                (v>best || (v==best && a<id))) { best=v; id=a; }
        }
        s[t]=best; i[t]=id;
        __syncthreads();
        for (int d=128; d; d/=2) {
            if (t<d && (s[t+d]>s[t] || (s[t+d]==s[t] && i[t+d]<i[t]))) {
                s[t]=s[t+d]; i[t]=i[t+d];
            }
            __syncthreads();
        }
        prev=s[0]; last=i[0];
        if (!t) { out[dst+r]=prev; idx[dst+r]=last; }
        __syncthreads();
    }
}
''', 'select_k')


def winners(x, k, offset=0, ids=None):
    b, n = x.shape
    width = 1024 if ids is None else n
    parts = (n+width-1)//width
    scores = cp.empty((b, parts*k), cp.float32)
    rows = cp.empty(scores.shape, cp.int64)
    select((parts,b), (256,), (x, x if ids is None else ids, scores, rows,
           *map(np.int32, (n,width,k,offset,ids is not None))))
    return scores, rows


def backend(name, db, k, block):
    if name not in ('faiss','cublas','tiled') or not 0<k<=len(db) or block<=0:
        raise ValueError('invalid backend or shape')
    if name == 'faiss':
        import faiss
        resources = faiss.StandardGpuResources()
        resources.setDefaultNullStreamAllDevices()
        index = faiss.GpuIndexFlatIP(resources, db.shape[1])
        index.add(db)

        def search(q):
            d = cp.empty((len(q), k), cp.float32)
            i = cp.empty(d.shape, cp.int64)
            index.search_c(len(q), faiss.cast_integer_to_float_ptr(q.data.ptr), k,
                           faiss.cast_integer_to_float_ptr(d.data.ptr),
                           faiss.cast_integer_to_idx_t_ptr(i.data.ptr))
            return d, i
        return search
    matrix = cp.asarray(db)
    step = block if name == 'tiled' else len(db)

    def search(q):
        best = None
        for start in range(0, len(db), step):
            scores = q @ matrix[start:start+step].T
            pair = winners(scores, k, start)
            del scores
            if best is not None:
                pair = tuple(cp.concatenate(items, axis=1) for items in zip(best, pair))
            best = winners(pair[0], k, ids=pair[1])
        return best
    return search


def verify(db, queries, k, result, ordered):
    values, ids = map(cp.asnumpy, result)
    # Componentwise FP32 dot-product error bound, with a small absolute floor.
    matrix = db.astype(np.float64)
    refs = queries @ matrix.T
    bounds = 1e-6 + db.shape[1]*2**-24 * (np.abs(queries) @ np.abs(matrix).T)
    for ref, tol, scores, rows in zip(refs, bounds, values, ids):
        if len(set(rows)) != k or min(rows)<0 or max(rows)>=len(db):
            raise ValueError('invalid IDs')
        if not np.all(np.abs(ref[rows]-scores) <= tol[rows]) or np.any(np.diff(scores)>0):
            raise ValueError('wrong scores')
        omitted = np.ones(len(db), bool)
        omitted[rows] = False
        if np.any((ref-tol)[omitted] > scores[-1]):
            raise ValueError('missing winner')
        if ordered and np.any((np.diff(scores)==0) & (np.diff(rows)<0)):
            raise ValueError('tie order')
        if ordered and not ref.any() and not np.array_equal(rows, np.arange(k)):
            raise ValueError('wrong boundary ties')


def data(n, d, b, seed=8401):
    rng = np.random.default_rng(seed)
    return (rng.standard_normal((n,d), dtype=np.float32),
            rng.standard_normal((b,d), dtype=np.float32))


def benchmark(name, small):
    n,d,k,block = (37,7,10,3) if small else (100000,128,10,16384)
    db, queries = data(n,d,32)
    if small:
        db[1:4] = db[0]
        queries[0] = 0
    free = cp.cuda.runtime.memGetInfo()[0]
    search = backend(name, db, k, block)
    sync = cp.cuda.runtime.deviceSynchronize
    for b in (1,8,32):
        q = cp.asarray(queries[:b])
        verify(db, queries[:b], k, search(q), name!='faiss')
        for _ in range(5):
            search(q)
        sync()
        # Sample allocator retention outside the timed loop.
        samples = []
        for _ in range(50):
            t = time.perf_counter_ns()
            result = search(q)
            sync()
            samples.append((time.perf_counter_ns()-t)/1000)
            del result
        print(json.dumps(dict(backend=name, batch=b, verified=True,
                              median_us=float(np.median(samples)),
                              reserved_delta_bytes=free-cp.cuda.runtime.memGetInfo()[0],
                              pool_bytes=cp.get_default_memory_pool().total_bytes())), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('backend', choices=['cublas','tiled','faiss'])
    parser.add_argument('--small', action='store_true')
    args = parser.parse_args()
    benchmark(args.backend, args.small)

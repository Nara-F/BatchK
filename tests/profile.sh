#!/usr/bin/env bash
set -euo pipefail
nsys profile --trace=cuda --sample=none --cpuctxsw=none --export=sqlite \
    --force-overwrite=true -o build/runtime build/cuda_test
python3 - <<'PY'
import sqlite3
db=sqlite3.connect('build/runtime.sqlite')
kernels=db.execute('select start,end,streamId from CUPTI_ACTIVITY_KIND_KERNEL order by start').fetchall()
copies=db.execute('select start,end,streamId from CUPTI_ACTIVITY_KIND_MEMCPY').fetchall()
def overlap(events):
    return sum(any(s!=lane and x<b and a<y for x,y,s in events) for a,b,lane in kernels)
print('kernel_streams',len({s for a,b,s in kernels}),'kernels',len(kernels),
      'kernels_overlapping_other_stream_kernels',overlap(kernels),
      'kernels_overlapping_other_stream_copies',overlap(copies))
assert len({s for a,b,s in kernels})>=2
PY

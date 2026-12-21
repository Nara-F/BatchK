"""Summarize three rotated sweep CSVs by the median of per-run metrics."""
import csv
from pathlib import Path
from statistics import median
import sys

samples = {}
for path in sys.argv[1:]:
    seen = set()
    with Path(path).open() as f:
        for row in csv.DictReader(f):
            key = tuple(int(row[x]) for x in ('n','d','batch','k')) + (row['strategy'],)
            if key in seen:
                raise ValueError(f'duplicate {key}')
            seen.add(key)
            samples.setdefault(key, []).append(tuple(float(row[x]) for x in ('p50_us','p95_us','qps')))
    if seen != samples.keys():
        raise ValueError('inconsistent sweep')
writer = csv.writer(sys.stdout, lineterminator='\n')
writer.writerow(['n','d','batch','k','strategy','p50_us','p95_us','qps','p50_rank','gap_pct'])
for group in sorted({key[:-1] for key in samples}):
    results = []
    for name in ('repeated','radix','shared') if group[-1]<=256 else ('radix','shared'):
        runs = samples[group+(name,)]
        if len(runs)!=3:
            raise ValueError('expected three rounds')
        results.append((*map(median,zip(*runs)),name))
    for rank,(p50,p95,qps,name) in enumerate(sorted(results),1):
        writer.writerow([*group,name,p50,p95,qps,rank,round(100*(p50/min(results)[0]-1),2)])

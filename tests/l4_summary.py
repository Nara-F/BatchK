"""Regenerate the independent winners and held-out regressions."""
import csv
from pathlib import Path
from statistics import median
from collections import defaultdict

root = Path(__file__).resolve().parents[1] / 'docs/results/l4-followup'
with (root / 'winners.csv').open('w') as out:
    w = csv.writer(out, lineterminator='\n')
    w.writerow(['n','k','batch','round','winner','p50_us','p95_us','qps'])
    for n in (100000,1000000,2500000,37003,370003):
        hold = n in (37003,370003)
        prefix = 'held' if hold else 'n'
        merged = defaultdict(list)
        for r in range(3):
            groups = defaultdict(dict)
            with (root / f'{prefix}{n}r{r}.csv').open() as f:
                for row in csv.DictReader(f):
                    key = int(row['k']), int(row['batch'])
                    assert int(row['n']) == n and row['mode'] not in groups[key]
                    groups[key][row['mode']] = tuple(float(row[x]) for x in ('p50_us','p95_us','qps'))
                    merged[key,row['mode']].append(float(row['p50_us']))
            ks = (10,31,32,33,255,256,257,512,1024) if hold else (10,32,128,256,512,1024)
            batches = (1,3,7,15,25,31) if hold else (1,2,4,8,16,32)
            assert groups.keys() == {(k,b) for k in ks for b in batches}
            modes = {'adaptive','dual','cublas'} if hold else {'original','multi','single','dual','cublas'}
            for key, paths in groups.items():
                assert paths.keys() == modes
                best = min(paths, key=paths.get)
                w.writerow([n,*key,r,best,*paths[best]])
        if hold:
            for base in ('dual','cublas'):
                ratios = {key: median(merged[key,'adaptive'])/median(merged[key,base]) for key in groups}
                print(n,base,'median',median(ratios.values()),'worst',max(ratios,key=ratios.get),max(ratios.values()))

# One row per configuration. Preserve the separate timing protocol for FAISS.
with (root / 'summary.csv').open('w') as out:
    w = csv.writer(out, lineterminator='\n')
    w.writerow(['n','k','batch','mode','rounds','p50_us','p95_us','qps'])
    for n in (100000,1000000,2500000,37003,370003):
        hold = n in (37003,370003)
        prefix = 'held' if hold else 'n'
        samples = defaultdict(list)
        files = [f'{prefix}{n}r{r}.csv' for r in range(3)]
        if not hold:
            files.append(f'fa{n}.csv')
        for name in files:
            with (root / name).open() as f:
                for row in csv.DictReader(f):
                    assert int(row['n']) == n and int(row['d']) == 128
                    assert int(row['runs']) == (30 if name.startswith('fa') else 20)
                    assert 0 < float(row['p50_us']) <= float(row['p95_us']) and float(row['qps']) > 0
                    key = int(row['k']),int(row['batch']),row['mode']
                    samples[key].append(tuple(float(row[x]) for x in ('p50_us','p95_us','qps')))
        assert len(samples) == (162 if hold else 216)
        for key, values in sorted(samples.items()):
            assert len(values) == (1 if key[-1]=='faiss' else 3)
            w.writerow([n,*key,len(values),*(round(median(v),4) for v in zip(*values))])

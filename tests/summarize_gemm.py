"""Produce per-point comparisons and sustained crossovers from sweep compare CSVs."""
import csv
from pathlib import Path
from statistics import median
import sys

BATCHES = (1, 2, 4, 8, 16, 32)
KS = (*range(10, 25), 26, 28, 32, 48, 64, 96, 128, 192, 256, 257, 384, 512, 768, 1023, 1024)
METRICS = ('p50_us', 'p95_us', 'qps')
PATHS = ('fusion', 'cublas')


def read_results(files):
    groups = {}
    for path in files:
        with path.open() as f:
            for row in csv.DictReader(f):
                key = tuple(int(row[x]) for x in ('n', 'd', 'k', 'batch'))
                strategy, samples = groups.setdefault(key, (row['selection'], {}))
                sample = (row['scoring'], int(row['round']))
                if strategy != row['selection'] or sample in samples:
                    raise ValueError(f'inconsistent or duplicate measurement {key} {sample}')
                samples[sample] = [float(row[x]) for x in METRICS]
    return groups


def summarize(groups, directory):
    with (directory / 'summary.csv').open('w') as points, (directory / 'crossovers.csv').open('w') as cuts:
        details = csv.writer(points, lineterminator='\n')
        thresholds = csv.writer(cuts, lineterminator='\n')
        details.writerow(['n','d','k','batch','selection',
                          *(f'{p}_{m}' for p in PATHS for m in METRICS),
                          'p50_speedup','p95_speedup','qps_ratio','p50_rounds_won'])
        thresholds.writerow(['n','d','k','first_p50','sustained_p50','sustained_both',
                             'sustained_both_5pct',*(f'p50_speedup_b{b}' for b in BATCHES)])
        for n,d in sorted({key[:2] for key in groups}):
            for k in KS:
                ratios = []
                for b in BATCHES:
                    selection, samples = groups[n,d,k,b]
                    if len(samples)!=6:
                        raise ValueError(f'incomplete point {n} {k} {b}')
                    f,g = [[median(samples[p,r][i] for r in range(3))
                            for i in range(3)] for p in PATHS]
                    wins = sum(samples['fusion',r][0]>samples['cublas',r][0] for r in range(3))
                    ratios.append((f[0]/g[0], f[1]/g[1]))
                    details.writerow([n,d,k,b,selection,*f,*g,
                                      *(round(x,4) for x in (*ratios[-1],g[2]/f[2])),wins])

                def sustained(count, margin=1):
                    return next((b for i,b in enumerate(BATCHES)
                                 if all(min(x[:count])>margin for x in ratios[i:])), 'none')

                first = next((b for b,x in zip(BATCHES,ratios) if x[0]>1), 'none')
                thresholds.writerow([n,d,k,first,sustained(1),sustained(2),sustained(2,1.05),
                                     *(round(x[0],4) for x in ratios)])


def write_tables(directory):
    with (directory / 'crossovers.csv').open() as f:
        rows = list(csv.DictReader(f))
    with (directory / 'speedup.md').open('w') as out:
        print('# cuBLAS FP32 + Top-K 相对 Fusion 的 P50 加速比\n', file=out)
        print('数值为 Fusion 延迟除以 cuBLAS 延迟。粗体表示 cuBLAS 较快。'
              '最后一列要求该档及更大已测 batch 的 P50 和 P95 均领先。\n', file=out)
        for n in sorted({int(r['n']) for r in rows}):
            print(f'## N = {n:,}\n', file=out)
            print('| k | B=1 | B=2 | B=4 | B=8 | B=16 | B=32 | 持续领先起点 |', file=out)
            print('|---:|---:|---:|---:|---:|---:|---:|---:|', file=out)
            for row in rows:
                if int(row['n'])!=n:
                    continue
                values = [float(row[f'p50_speedup_b{b}']) for b in BATCHES]
                cells = [f'**{v:.3f}**' if v>1 else f'{v:.3f}' for v in values]
                print('| '+ ' | '.join([row['k'],*cells,row['sustained_both']]) + ' |', file=out)
            print(file=out)


if __name__ == '__main__':
    files = [Path(p) for p in sys.argv[1:]]
    if not files:
        raise SystemExit('usage: summarize_gemm.py compare*.csv')
    summarize(read_results(files), files[0].parent)
    write_tables(files[0].parent)

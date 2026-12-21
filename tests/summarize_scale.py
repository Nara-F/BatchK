"""Validate rotated five-way sweeps, summarize latency and generate report figures."""
from collections import defaultdict
import csv
from pathlib import Path
from statistics import median
from plot_cutlass import MODES, KS, render

ROOT = Path(__file__).resolve().parents[1] / 'docs/results/l4-scale'
METRICS = ('p50_us', 'p95_us', 'qps')


def read_sweep(n, rounds, batches, ks):
    data = defaultdict(dict)
    expected = {(b, mode, k) for b in batches for mode in MODES for k in ks}
    for i in range(rounds):
        with (ROOT / f'n{n}r{i}.csv').open() as stream:
            for row in csv.DictReader(stream):
                key = int(row['batch']), row['mode'], int(row['k'])
                if int(row['n']) != n or int(row['d']) != 128 or i in data[key]:
                    raise ValueError(f'inconsistent or duplicate entry {key}')
                data[key][i] = tuple(float(row[x]) for x in METRICS)
                if min(data[key][i]) <= 0:
                    raise ValueError(f'invalid metrics {key}')
        if set(data) != expected or any(len(d) != i+1 for d in data.values()):
            raise ValueError(f'incomplete sweep {n} round {i}')
    return data


def ticks(values):
    lo, hi = min(values), max(values)
    return [float(f'{lo*(hi/lo)**(j/4):.3g}') for j in range(5)]


def summarize(n, rounds, max_batch, ks, summary, winners):
    batches = [b for b in (1, 2, 4, 8, 16, 32) if b <= max_batch]
    data = read_sweep(n, rounds, batches, ks)
    metrics = {key: tuple(map(median, zip(*rows.values()))) for key, rows in data.items()}
    for b in batches:
        for k in ks:
            lat = {m: metrics[b,m,k] for m in MODES}
            fastest = min(lat, key=lambda m: lat[m][0])
            wins = {m: 0 for m in MODES}
            # Minimize the worst relative latency across rounds and both percentiles.
            worst = {m: 1.0 for m in MODES}
            for i in range(rounds):
                for j in (0, 1):
                    vals = {m: data[b,m,k][i][j] for m in MODES}
                    best = min(vals.values())
                    for m,v in vals.items():
                        worst[m] = max(worst[m], v/best)
                        if j == 0 and v == best and list(vals.values()).count(v) == 1:
                            wins[m] += 1
            pick = min(MODES, key=lambda m: (worst[m],lat[m][0]))
            winners.writerow([n,b,k,rounds,fastest,wins[fastest],pick,round(worst[pick],4),
                              round(lat['dual'][0]/lat[fastest][0],4)])
            for m in MODES:
                summary.writerow([n,b,k,m,rounds,*lat[m],wins[m],round(worst[m],4)])
    points = {key: v[0]/1000 for key,v in metrics.items()}
    scales = [ticks([v for key,v in points.items() if key[0]==b]) for b in batches]
    render(n, points, ks, scales, ROOT)


def main():
    with (ROOT / 'summary.csv').open('w') as out, (ROOT / 'choices.csv').open('w') as choices:
        summary = csv.writer(out,lineterminator='\n')
        winners = csv.writer(choices,lineterminator='\n')
        summary.writerow(['n','batch','k','mode','rounds',*METRICS,'p50_wins','worst_ratio'])
        winners.writerow(['n','batch','k','rounds','best_p50','p50_wins','minimax','worst_ratio','dual_over_best'])
        for n,rounds,cap,ks in [(10000,3,32,KS),(100000,3,32,KS),(1000000,3,4,KS),
                                (2500000,1,32,KS),(16000000,1,32,[10,128,256,1024])]:
            if (ROOT / f'n{n}r0.csv').exists():
                summarize(n,rounds,cap,ks,summary,winners)


if __name__ == '__main__':
    main()

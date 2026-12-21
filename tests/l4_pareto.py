"""Peak process memory vs median synchronous latency at k=1024 and B=32."""
import csv
from pathlib import Path
from statistics import median

import matplotlib.pyplot as plt

root = Path(__file__).resolve().parents[1] / 'docs/results/l4-followup'
with (root / 'memory.csv').open() as f:
    memory = list(csv.DictReader(f))

fig, axes = plt.subplots(1, 3, figsize=(13, 4.5), layout='constrained')
colors = dict(original='#71666a', cublas='#0072b2', multi='#e69f00',
              single='#9239aa', dual='#008461', faiss='#bc4123')
for ax, n in zip(axes, [100000, 1000000, 2500000]):
    times = {key: [] for key in colors}
    for filename in [f'n{n}r{r}.csv' for r in range(3)] + [f'fa{n}.csv']:
        with (root / filename).open() as f:
            for row in csv.DictReader(f):
                if row['batch'] == '32' and row['k'] == '1024':
                    times[row['mode']].append(float(row['p50_us']) / 1000)
    points = []
    for row in memory:
        if int(row['n']) != n:
            continue
        mode = {'fusion':'original', '8':'multi'}.get(row['mode'], row['mode'])
        points.append((float(row['peak_mib']), median(times[mode]), mode))
    assert len(points) == 6
    frontier = []
    for x, y, key in sorted(points):
        if not frontier or y < frontier[-1][1]:
            frontier.append((x, y))
        ax.scatter(x, y, color=colors[key], s=70, label=key, edgecolors='white', zorder=3)
    ax.plot(*zip(*frontier), '--', color='#40566b', lw=1)
    ax.set_yscale('log')
    ax.set_title(f'N = {n:,}')
    ax.set_xlabel('Peak GPU memory (MiB)')
    ax.margins(.12)
    ax.grid(alpha=.18, which='both')
axes[0].set_ylabel('Batch P50 (ms, log scale)')
fig.suptitle('L4  /  D = 128, B = 32, k = 1024     ·     dashed line marks the Pareto frontier')
fig.legend(*axes[0].get_legend_handles_labels(), loc='outside lower center', ncols=6)
fig.savefig(root / 'pareto.png', dpi=155)

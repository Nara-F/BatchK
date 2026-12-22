"""Rebuild the bilingual README figures and scale results after make check."""
import csv
import subprocess
from collections import defaultdict
from itertools import product
from math import ceil
from statistics import median

from summarize_adaptive import ROOT, FIXED, read

OUT = ROOT / "docs/results/l4-overview"
SIZES = (10000, 100000, 1000000, 2500000)
KS = (10, 32, 128, 256, 512, 1024)
BS = (1, 2, 4, 8, 16, 32)
INK = "#122c46"
MUTED = "#476175"
TEAL = "#08796b"
BLUE = "#315da8"


class Figure:
    def __init__(self, title, height):
        self.lines = [f'<svg xmlns="http://www.w3.org/2000/svg" width="960" height="{height}" '
                      f'viewBox="0 0 960 {height}" font-family="DejaVu Sans,sans-serif">',
                      f'<title>{title}</title><rect width="100%" height="100%" fill="white"/>']
        self.text(24, 35, title, 22, bold=True)

    def text(self, x, y, label, size=15, color=INK, anchor="start", bold=False):
        weight = 700 if bold else 400
        self.lines.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" '
                          f'text-anchor="{anchor}" font-weight="{weight}">{label}</text>')

    def box(self, x, y, w, h, color, radius=0):
        self.lines.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" '
                          f'fill="{color}" rx="{radius}"/>')

    def save(self, name):
        (OUT / name).write_text("\n".join(self.lines + ["</svg>"]) + "\n")


def policy():
    # Include both sides of each boundary and every actual batch size.
    ns = [(1024, 50000), (50001, 100000), (100001, 499999), (500000, 16000000)]
    ks = [(10, 10), (11, 32), (33, 256), (257, 1024)]
    bands = [(1, 4), (5, 23), (24, 32)]
    points = list(product(sum(ns, ()), sum(ks, ()), range(1, 33)))
    inputs = "".join(f"{n} {k} {b}\n" for n, k, b in points)
    paths = subprocess.check_output([ROOT / "build/policy"], input=inputs, text=True).splitlines()
    lookup = dict(zip(points, paths))
    fig = Figure("01   Adaptive dispatch   /   L4 · FP32 · D = 128", 332)
    fig.text(24, 66, "Index rows", color=MUTED)
    fig.text(234, 66, "Actual batch size B within each k range", color=MUTED)
    colors = {"dual": TEAL, "single": BLUE, "multi": "#764788", "cublas": "#a44d18"}
    for j, k in enumerate(ks):
        x = 222 + j*180
        label = "10" if j == 0 else f"{k[0]}–{k[1]}"
        fig.text(x+87, 99, f"k = {label}", 16, anchor="middle", bold=True)
        for h, (a, b) in enumerate(bands):
            fig.text(x+29+h*58, 124, f"{a}–{b}", 13, MUTED, "middle")
        for i, n in enumerate(ns):
            y = 135+i*46
            if not j:
                fig.text(24, y+26, ["N ≤ 50K", "50K &lt; N ≤ 100K", "100K &lt; N &lt; 500K", "N ≥ 500K"][i], 16)
            cells = []
            for a, b in bands:
                values = {lookup[key] for key in product(n, k, range(a, b+1))}
                if len(values) != 1:
                    raise ValueError((n, k, a, b, values))
                cells.append(values.pop())
            left = 0
            for right in range(1, 4):
                if right < 3 and cells[right] == cells[left]:
                    continue
                mode = cells[left]
                w = (right-left)*58-2
                fig.box(x+left*58, y, w, 42, colors[mode], 4)
                fig.text(x+left*58+w/2, y+26, "cuBLAS" if mode=="cublas" else mode,
                         14, "white", "middle", True)
                left = right
    fig.save("policy.svg")


def profile():
    fig = Figure("02   Where GPU time goes   /   N = 1M · k = 128 · B = 32", 282)
    times = defaultdict(lambda: [0, 0])
    with (OUT.parent / "l4-followup/counters.csv").open() as stream:
        for r in csv.DictReader(stream):
            times[r["capture"]][int(r["id"]) != 0] += int(r["ns"])
    for x, color, label in [(24, BLUE, "First kernel"), (178, TEAL, "Remaining kernels")]:
        fig.box(x, 58, 14, 14, color, 2)
        fig.text(x+22, 71, label, color=MUTED)
    fig.text(928, 71, "Sum (ms)", color=MUTED, anchor="end")
    for i, mode in enumerate(("cublas", "4", "single", "dual")):
        a, b = (v/1e6 for v in times[f"roof-{mode}-32"])
        if min(a, b) <= 0:
            raise ValueError(mode)
        y = 88+i*42
        fig.text(24, y+22, ("cuBLAS", "multi-4", "single", "dual")[i], 16, bold=True)
        fig.box(126, y, a*82, 31, BLUE)
        fig.box(126+a*82, y, b*82, 31, TEAL)
        fig.text(126+a*41, y+21, f"{a:.3f}", 15, "white", "middle")
        fig.text(134+(a+b)*82, y+21, f"{b:.3f}", 15, TEAL, bold=True)
        fig.text(928, y+22, f"{a+b:.3f}", 16, anchor="end", bold=True)
    fig.text(24, 269, "Nsight Compute  ·  cuBLAS first kernel = GEMM only  ·  Fused first kernel = scoring + local Top-K", 14, MUTED)
    fig.save("kernels.svg")


def results():
    samples = defaultdict(list)
    modes = (*FIXED, "adaptive")
    for n, r in product(SIZES, range(3)):
        expected = set(product(KS, BS, modes))
        for (size, k, b), mode, value, row in read(OUT / f"s{n}r{r}.csv"):
            if size != n or row["d"] != "128" or row["runs"] != "20":
                raise ValueError(row)
            expected.remove((k, b, mode))
            samples[n, k, b, mode].append(value)
        if expected:
            raise ValueError((n, r, expected))
    table = {}
    with (OUT / "summary.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["n", "k", "batch", *modes, "best_fixed", "adaptive_ratio"])
        for key in product(SIZES, KS, BS):
            times = {m: median(samples[key + (m,)]) for m in modes}
            best = min(FIXED, key=times.get)
            ratio = times["adaptive"]/times[best]
            table[key] = ratio
            writer.writerow([*key, *times.values(), best, round(ratio, 6)])
            if key[1:] == (128, 32):
                print(key[0], "P50 ms", {m: round(t/1000, 4) for m, t in times.items()})
    for size in (*SIZES, None):
        points = sorted((v, k) for k, v in table.items() if not size or k[0] == size)
        ratios = [v for v, _ in points]
        print(size, "median, p95, worst, within 10%", median(ratios),
              ratios[ceil(.95*len(ratios))-1], points[-1], sum(v<=1.1 for v in ratios))
    return table


def gaps(table):
    fig = Figure("03   Adaptive P50 vs the fastest fixed path   /   144 configurations", 614)
    fig.text(24, 65, "Rows: k     Columns: actual batch size     Cells: extra latency (rounded)", 15, MUTED)
    colors = ("#d6f1e9", "#dae7fb", "#ffe4b0", "#ffb794", "#932e3f")
    for i, title in enumerate(("≤ 5%", "5–10%", "10–15%", "15–20%", "above 20%")):
        x = 24+152*i
        fig.box(x, 82, 20, 16, colors[i], 2)
        fig.text(x+28, 96, title, 14)
    for i, n in enumerate(SIZES):
        x, y = 82+466*(i%2), 166+244*(i//2)
        fig.text(x-53, y-32, ("10K", "100K", "1M", "2.5M")[i], 18, bold=True)
        for j, b in enumerate(BS):
            fig.text(x+j*65+31, y-9, b, 14, MUTED, "middle")
        for j, k in enumerate(KS):
            cy = y+j*31
            fig.text(x-10, cy+20, k, 14, MUTED, "end")
            for c, b in enumerate(BS):
                v = table[n, k, b]
                level = sum(v > t for t in (1.05, 1.1, 1.15, 1.2))
                cx = x+c*65
                fig.box(cx, cy, 62, 28, colors[level], 3)
                fig.text(cx+31, cy+20, f"{round(100*(v-1))}%", 14,
                         "white" if level == 4 else INK, "middle")
    fig.save("scale.svg")


if __name__ == "__main__":
    policy()
    profile()
    gaps(results())

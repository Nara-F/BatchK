"""Regenerate round 06 graphics with Python's standard library."""
import csv
from pathlib import Path
from statistics import median

BASE = Path(__file__).resolve().parents[1] / "docs/results/l4-followup"
INK = "#172c46"


def rows(file):
    with (BASE / file).open() as f:
        return list(csv.DictReader(f))


class Figure:
    def __init__(self, width, height, title):
        self.svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
                    f'viewBox="0 0 {width} {height}" font-family="DejaVu Sans,sans-serif">',
                    f'<title>{title}</title>', '<rect width="100%" height="100%" fill="white"/>']
        self.label(24, 33, title, 21, "start", bold=True)

    def label(self, x, y, value, size=13, anchor="middle", color=INK, bold=False):
        self.svg.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" '
                        f'text-anchor="{anchor}" font-weight="{700 if bold else 400}">{value}</text>')

    def box(self, x, y, w, h, fill):
        self.svg.append(f'<rect x="{x}" y="{y}" width="{w:.2f}" height="{h}" fill="{fill}"/>')

    def save(self, name):
        (BASE / name).write_text("\n".join(self.svg + ["</svg>"]) + "\n")


def grid(held):
    times = {(int(r["n"]), int(r["k"]), int(r["batch"]), r["mode"]): float(r["p50_us"])
             for r in rows("summary.csv")}
    sizes = [37003, 370003] if held else [100000, 1000000, 2500000]
    mode = "adaptive" if held else "dual"
    refs = ["dual", "cublas"] if held else ["faiss", "cublas"]
    ks = sorted({k for n, k, _, _ in times if n in sizes})
    bs = sorted({b for n, _, b, _ in times if n in sizes})
    width = 48 if not held else 68
    height = 87 + 30 * len(ks)
    title = "Adaptive (b4e4d56)  /  reference" if held else "Dual  /  reference"
    fig = Figure(1060, 118 + 2 * height, title + "    ·    P50 latency ratio")
    fig.label(24, 59, "Rows: k     Columns: actual batch     Lower is better     1.00 = parity", 14, "start")
    colors = ["#086961", "#a2dfd1", "#f0f2f6", "#ffd095", "#a73f1c"]
    for j, (color, label) in enumerate(zip(colors, ["< 0.80", "0.80–0.95", "0.95–1.05", "1.05–1.25", "≥ 1.25"])):
        x = 24 + j*165
        fig.box(x, 77, 24, 14, color)
        fig.label(x + 32, 90, label.replace("<", "&lt;"), anchor="start")
    for i, ref in enumerate(refs):
        y = 104 + i * height
        name = {"cublas": "cuBLAS", "dual": "Dual", "faiss": "FAISS"}[ref]
        for j, n in enumerate(sizes):
            x = 59 + j * (1050 // len(sizes))
            fig.label(x + 3*width, y+23, f"vs {name}   ·   N = {n:,}", 16, bold=True)
            fig.label(x-10, y+50, "k", anchor="end")
            for col, b in enumerate(bs):
                cx = x + col * width
                fig.label(cx + width/2, y+50, b, bold=True)
                for row, k in enumerate(ks):
                    cy = y + 60 + row*30
                    if col == 0:
                        fig.label(x-10, cy+19, k, anchor="end", bold=True)
                    ratio = times[n,k,b,mode] / times[n,k,b,ref]
                    bucket = sum(ratio >= t for t in (.80, .95, 1.05, 1.25))
                    fig.box(cx, cy, width-2, 28, colors[bucket])
                    fig.label(cx + width/2-1, cy+19, f"{ratio:.2f}",
                              color="white" if bucket in (0, 4) else INK)
    fig.save("historical.svg" if held else "baselines.svg")


def costs():
    fig = Figure(1060, 400, "Dual    ·    Local selection cost and lane capacity")
    fig.label(24, 70, "Median cycles per CTA step (thousands)", 16, "start", bold=True)
    fig.label(564, 70, "Additional GPU memory (GB)   ·   2.5M, B=32, k=1024", 15, "start", bold=True)
    colors = ["#315d9b", "#008271"]
    for i, label in enumerate(("Scoring", "Local Top-K", "Dual", "cuBLAS")):
        x = (24 if i < 2 else 564) + 140*(i%2)
        fig.box(x, 88, 18, 13, colors[i%2])
        fig.label(x+26, 100, label, anchor="start")
    clocks = rows("clocks.csv")
    for i, k in enumerate([257, 512, 1024]):
        for j, steps in enumerate([2, 4, 8]):
            sample = [r for r in clocks if int(r["k"]) == k and int(r["steps"]) == steps]
            assert len(sample) == 6
            y = 122 + 91*i + 26*j
            if j == 1:
                fig.label(24, y+15, f"k={k}", anchor="start", bold=True)
            fig.label(141, y+15, f"{steps} steps", anchor="end")
            x = 151
            for col, color in zip(("score_cycles", "local_topk_cycles"), colors):
                v = median(int(r[col])/int(r["cta_steps"]) for r in sample[1:])/1000
                w = v * 1.63
                fig.box(x, y, w, 21, color)
                fig.label(x+w/2, y+15, f"{v:.1f}", color="white")
                x += w
    for r in rows("lanes.csv"):
        i = ["dual", "cublas"].index(r["mode"])
        count = int(r["lanes"])
        gb = int(r["observed_lane_bytes_total"])/1e9
        y = 121 + [1, 2, 4, 8, 16].index(count)*54 + i*20
        if not i:
            fig.label(636, y+23, f"{count} lane" + ("s" if count > 1 else ""), anchor="end")
        fig.box(648, y, gb*15, 17, colors[i])
        fig.label(656+gb*15, y+13, f"{gb:.3f}", anchor="start")
    fig.save("costs.svg")


if __name__ == "__main__":
    grid(False)
    grid(True)
    costs()

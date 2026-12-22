"""Run make check first to build the replay binary from the actual selector."""
import csv
import subprocess
from collections import Counter, defaultdict
from itertools import product
from math import ceil, isfinite
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/results/l4-adaptive"
FIXED = ("original", "cublas", "multi", "single", "dual")
NS = (23003, 37003, 70001, 180001, 680003, 1500001)
KS = (10, 24, 96, 256, 257, 512, 1024)
BS = (1, 3, 7, 16, 29)


def read(path):
    with path.open() as stream:
        for row in csv.DictReader(stream):
            key = tuple(int(row[x]) for x in ("n", "k", "batch"))
            value = float(row["p50_us"])
            if not isfinite(value) or value <= 0:
                raise ValueError(row)
            yield key, row["mode"], value, row


def load():
    data = defaultdict(dict)
    for folder, sizes in (("l4-scale", (10000,)), ("l4-followup", (100000, 1000000, 2500000))):
        for key, mode, value, row in read(OUT.parent / folder / "summary.csv"):
            if key[0] in sizes and mode in FIXED:
                if row["rounds"] != "3" or mode in data[key]:
                    raise ValueError(row)
                data[key][mode] = value
    if len(data) != 144 or any(set(v) != set(FIXED) for v in data.values()):
        raise ValueError("incomplete development grid")
    samples = defaultdict(list)
    for n, r in product(NS, range(3)):
        expected = set(product(KS, BS, (*FIXED, "adaptive")))
        for key, mode, value, row in read(OUT / f"v{n}r{r}.csv"):
            if key[0] != n or row["d"] != "128" or row["runs"] != "20":
                raise ValueError(row)
            expected.remove((*key[1:], mode))
            samples[key, mode].append(value)
        if expected:
            raise ValueError((n, r, expected))
    for (key, mode), values in samples.items():
        data[key][mode] = median(values)
    return data


def report(name, rows):
    print(name, len(rows), dict(Counter(row["selected"] for row in rows)))
    for mode in ("dual", "cublas", "selected", "adaptive"):
        if mode == "adaptive" and not rows[0]["adaptive"]:
            continue
        ratios = sorted(row[mode + "_ratio"] for row in rows)
        worst = max(rows, key=lambda row: row[mode + "_ratio"])
        print(f"  {mode:9} {median(ratios):.3f} {ratios[ceil(.95*len(rows))-1]:.3f}"
              f" {max(ratios):.3f} {sum(x<=1.05 for x in ratios)} {sum(x<=1.1 for x in ratios)}"
              f" worst={worst['n']}/{worst['k']}/{worst['batch']}")


def plot(rows):
    """Empirical coverage over a common latency budget, without smoothing."""
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="900" height="400" '
           'viewBox="0 0 900 400" font-family="sans-serif" fill="#16283d">',
           '<rect width="900" height="400" fill="white"/>',
           f'<text x="28" y="32" font-size="20" font-weight="bold">L4 · Share of {len(rows)} new configurations within budget</text>',
           '<text x="384" y="387" text-anchor="middle">Allowed P50 overhead vs fastest fixed path</text>']
    for i in range(6):
        y, x = 330 - 54*i, 72 + 126*i
        svg.extend([f'<path d="M72 {y}h630 M{x} 60v270" stroke="#dbe4ec"/>',
                    f'<text x="60" y="{y+5}" text-anchor="end">{20*i}%</text>',
                    f'<text x="{x}" y="353" text-anchor="middle">{10*i}%</text>'])
    colors = ("#8b95a7", "#bf5712", "#714ab0", "#147e78", "#245ecd", "#b31047")
    for i, (mode, color) in enumerate(zip((*FIXED, "adaptive"), colors)):
        ratios = sorted(row[mode] / row[row["best"]] for row in rows)
        path = f"M72 {330-270*sum(r<=1 for r in ratios)/len(rows):.2f}"
        for count, ratio in enumerate(ratios, 1):
            if 1 < ratio <= 1.5:
                path += f"H{72+1260*(ratio-1):.2f}V{330-270*count/len(rows):.2f}"
        y = 94 + i*37
        svg.append(f'<path d="{path}H702 M727 {y}h27" stroke="{color}" '
                   f'stroke-width="{3 if mode=="adaptive" else 2}" fill="none"/>')
        svg.append(f'<text x="765" y="{y+5}" fill="{color}">{mode}</text>')
    (OUT / "coverage.svg").write_text("\n".join(svg + ["</svg>"]) + "\n")


def heatmap(groups):
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1030" height="668" '
           'viewBox="0 0 1030 668" font-family="sans-serif" fill="#16283d">',
           '<rect width="1030" height="668" fill="white"/>',
           '<text x="24" y="32" font-size="21" font-weight="bold">Adaptive · Selected path and P50 gap to best fixed path</text>',
           '<text x="24" y="59" font-size="15">D  dual     S  single     M  multi     C  cuBLAS      /      Columns = batch size      /      Rows = k</text>']
    colors = ("#e0f4ee", "#d5e3fa", "#ffe6bb", "#ffb996", "#993535")
    for i, label in enumerate(("≤5%", "5–10%", "10–20%", "20–40%", ">40%")):
        x = 24 + i*124
        svg.append(f'<rect x="{x}" y="78" width="20" height="14" fill="{colors[i]}"/>'
                   f'<text x="{x+26}" y="90" font-size="14">{label}</text>')
    for i, n in enumerate((*[v for v in NS if v != 37003], 37003)):
        x, y = 65 + i%3*338, 160 + i//3*275
        title = f"N = {n:,}" + (" · regression" if n == 37003 else "")
        svg.append(f'<text x="{x-38}" y="{y-33}" font-weight="bold">{title}</text>')
        for j, b in enumerate(BS):
            svg.append(f'<text x="{x+27+j*54}" y="{y-8}" text-anchor="middle" font-size="13">{b}</text>')
        for j, k in enumerate(KS):
            svg.append(f'<text x="{x-7}" y="{y+19+j*29}" text-anchor="end" font-size="13">{k}</text>')
        for row in groups[n]:
            cx, cy = x + BS.index(row["batch"])*54, y + KS.index(row["k"])*29
            ratio = row["adaptive_ratio"]
            level = sum(ratio > v for v in (1.05, 1.1, 1.2, 1.4))
            ink = "white" if level == 4 else "#14253f"
            label = row["selected"][0].upper() + f" {round(100*(ratio-1))}%"
            svg.append(f'<rect x="{cx}" y="{cy}" width="52" height="27" rx="3" fill="{colors[level]}"/>'
                       f'<text x="{cx+26}" y="{cy+18}" font-size="12" text-anchor="middle" fill="{ink}">{label}</text>')
    (OUT / "grid.svg").write_text("\n".join(svg + ["</svg>"]) + "\n")


def main():
    data = load()
    inputs = "".join(f"{n} {k} {b}\n" for n, k, b in sorted(data))
    paths = subprocess.check_output([ROOT / "build/policy"], text=True, input=inputs).splitlines()
    if len(paths) != len(data):
        raise ValueError("incomplete replay")
    groups = defaultdict(list)
    for key, selected in zip(sorted(data), paths):
        n, k, b = key
        times = data[key]
        group = ("development" if "adaptive" not in times else
                 "regression" if n == 37003 else "validation")
        best = min(FIXED, key=times.get)
        row = dict(group=group, n=n, k=k, batch=b, selected=selected, best=best)
        for mode in (*FIXED, "adaptive"):
            row[mode] = times.get(mode, "")
        for mode in ("dual", "cublas", "selected", "adaptive"):
            value = times.get(selected if mode == "selected" else mode)
            row[mode + "_ratio"] = value / times[best] if value else ""
        groups[group].append(row)
        groups[n].append(row)
    print("mode median p95 max within5% within10% worst=N/k/B")
    with (OUT / "summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row), lineterminator="\n")
        writer.writeheader()
        for group in ("development", "regression", "validation"):
            report(group, groups[group])
            for point in groups[group]:
                writer.writerow({k: round(v, 6) if isinstance(v, float) else v
                                 for k, v in point.items()})
    plot(groups["validation"])
    heatmap(groups)
    for n in NS:
        report(n, groups[n])


if __name__ == "__main__":
    main()

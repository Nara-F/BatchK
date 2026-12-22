"""Rebuild the stage 04 and 05 P50 maps from checked-in CSVs."""
import csv
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "docs/results"
CUT = ROOT / "l4-cutlass"
SCALE = ROOT / "l4-scale"
KS = (10, 32, 128, 256, 512, 1024)
BS = (1, 2, 4, 8, 16, 32)


def grid(path, n):
    times = defaultdict(dict)
    with path.open() as stream:
        for row in csv.DictReader(stream):
            if int(row["n"]) == n:
                key = int(row["k"]), int(row["batch"])
                times[key][row["mode"]] = float(row["p50_us"])
    expected = {(k, b) for k in KS for b in (BS[:3] if path.parent == SCALE and n == 1000000 else BS)}
    if times.keys() != expected or any(len(t) != 5 for t in times.values()):
        raise ValueError(f"Incomplete data in {path} for N={n}")
    return times


def draw(folder, title, subtitle, panels):
    scale = folder == SCALE
    out = ['<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="770" '
           'viewBox="0 0 1080 770" font-family="DejaVu Sans,sans-serif">',
           '<rect width="1080" height="770" fill="#ffffff"/>']

    def label(x, y, s, size=15, anchor="middle", bold=False, color="#193149"):
        weight = 700 if bold else 400
        out.append(f'<text x="{x}" y="{y}" font-weight="{weight}" fill="{color}" '
                   f'font-size="{size}" text-anchor="{anchor}">{s}</text>')

    label(26, 36, title, 24, "start", True)
    label(26, 64, subtitle, 16, "start")
    for i, (name, times) in enumerate(panels):
        x, y = 82 + 528*(i % 2), 154 + 304*(i // 2)
        ref = "best" if scale else "single"
        wins = sum(t["dual"] == min(t.values()) if scale else t["dual"] < t["single"]
                   for t in times.values())
        label(x-52, y-51, name, 18, "start", True)
        summary = "dual first" if scale else f"dual faster than {ref}"
        label(x+438, y-51, f"{summary}   {wins}/{len(times)}", 15, "end", True, "#006865")
        label(x-14, y-16, "k", 15, "end", True)
        for j, b in enumerate(BS):
            label(x+74*j+35, y-16, f"B={b}")
        for r, k in enumerate(KS):
            top = y+36*r
            label(x-14, top+21, k, 15, "end", True)
            for j, b in enumerate(BS):
                left = x+74*j
                text, bg, fg = "–", "#f3f5f7", "#728194"
                if (k, b) in times:
                    t = times[k, b]
                    winner = min(t, key=t.get)
                    delta = 100*(t["dual"]/t[winner if scale else ref]-1)
                    if scale:
                        text = winner[0].upper() + (f" {delta:.0f}%" if delta >= .5 else
                                                    " &lt;1%" if delta else " 0%")
                    else:
                        text = f"{delta:+.0f}%" if abs(delta) >= .5 else "≈0%"
                    fg = "#193149"
                    if delta > 20:
                        bg, fg = "#a83f12", "#ffffff"
                    elif delta > 5:
                        bg = "#ffd19b"
                    elif delta < -20 or (scale and not delta):
                        bg, fg = "#006865", "#ffffff"
                    elif delta < -5:
                        bg = "#9cddd1"
                    else:
                        bg = "#e1ecf3"
                out.append(f'<rect x="{left}" y="{top}" width="70" height="32" rx="4" fill="{bg}"/>')
                label(left+35, top+21, text, 14, color=fg)
    key = ("O original    C cuBLAS    M multi    S single    D dual     /     – unmeasured" if scale
           else "Negative values favor dual. Positive values favor single. Both versions use the same kernels for k ≥ 512.")
    label(28, 708, key, 16, "start", True)
    palette = ("Teal: dual first     Blue: within 5%     Orange: 5–20% slower     Rust: over 20% slower" if scale else
               "Teal: dual faster by over 5%     Blue: within 5%     Orange: dual slower by over 5%     Dark: gap over 20%")
    label(28, 739, palette, 15, "start")
    (folder / "dual-map.svg").write_text("\n".join(out+["</svg>"])+"\n")


if __name__ == "__main__":
    draw(CUT, "Dual vs single  /  Where does local merging pay off?",
         "Batch P50 change relative to single, by version and index size. One run per configuration.",
         [(f"{size}   ·   {version}", grid(CUT / f"{prefix}{n}.csv", n))
          for n, size in [(100000, "100K"), (1000000, "1M")]
          for prefix, version in [("e", "v1"), ("warp", "v2")]])
    draw(SCALE, "Dual vs fastest  /  How much does a fixed path cost?",
         "Each cell shows the fastest path and the P50 overhead of dual. Rankings use the median across available runs.",
         [(name, grid(SCALE / "summary.csv", n)) for n, name in
          [(10000, "10K   ·   3 runs"), (100000, "100K   ·   3 runs"),
           (1000000, "1M   ·   3 runs"), (2500000, "2.5M   ·   1 run")]])

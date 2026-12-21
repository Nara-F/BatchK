"""Rebuild the five-path P50 figures with Python 3 and rsvg-convert."""
import csv
import math
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1] / 'docs/results/l4-cutlass'
KS = [10, 32, 128, 256, 512, 1024]
MODES = {
    'original': ('原始 Fusion', '#667085', '9 5', 'M-5 0H5M0 -5V5'),
    'cublas': ('cuBLAS + Top-K', '#b96000', '4 4', 'M0 -5L5 4H-5Z'),
    'multi': ('多查询 Fusion', '#2864c4', '', 'M-4 -4H4V4H-4Z'),
    'single': ('CuTe 单层', '#a04099', '', 'M0 -6L5 0L0 6L-5 0Z'),
    'dual': ('CuTe 双层', '#00836c', '', 'M-4 0a4 4 0 1 0 8 0a4 4 0 1 0 -8 0'),
}
TICKS = {
    100000: [[.12,.16,.20,.24,.28], [.12,.18,.24,.30,.36],
             [.1,.2,.3,.4,.5], [.1,.2,.3,.4,.5,.6],
             [.15,.3,.6,.9,1.2], [.25,.5,1,1.5,2.25]],
    1000000: [[2.1,2.2,2.3,2.4,2.5], [2,2.5,3,4,5],
              [2,3,4,6,9], [2,3,5,10,18], [2,4,8,16,36], [2,4,8,16,32,72]],
}


def plot(n):
    points = {}
    with (ROOT / f'warp{n}.csv').open() as stream:
        for row in csv.DictReader(stream):
            key = int(row['batch']), row['mode'], int(row['k'])
            if int(row['n']) != n or key in points:
                raise ValueError(key)
            points[key] = float(row['p50_us']) / 1000
    if len(points) != 180:
        raise ValueError('expected 180 measurements')
    render(n, points, KS, TICKS[n], ROOT)


def render(n, points, ks, panel_ticks, root):
    height = 158 + 300*((len(panel_ticks)+1)//2)
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="{height}">',
           '<rect width="100%" height="100%" fill="#fff"/>',
           '<g font-family="DejaVu Sans, Noto Sans CJK SC, sans-serif">']
    add = svg.append

    def label(x, y, text, size=17, anchor='start', weight=400, color='#334155'):
        add(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" '
            f'font-weight="{weight}" fill="{color}">{text}</text>')

    def curve(mode, coords):
        _, color, dash, marker = MODES[mode]
        path = ' '.join(f'{x},{y:.2f}' for x,y in coords)
        add(f'<polyline points="{path}" fill="none" stroke="{color}" stroke-width="3" '
            f'stroke-dasharray="{dash or "none"}" stroke-linejoin="round"/>')
        for x,y in coords:
            add(f'<path transform="translate({x},{y:.2f})" d="{marker}" stroke="{color}" '
                f'stroke-width="2.3" fill="white"/>')

    label(28, 39, f'N = {n:,}    整批 P50 延迟（ms）', 26, weight=700)
    label(1090, 38, 'L4   /   D = 128   /   越低越快', 18, 'end')
    for x,mode in zip([28,234,490,721,925], MODES):
        curve(mode, [(x,78),(x+34,78)])
        label(x+46,84,MODES[mode][0],18)
    for i,ticks in enumerate(panel_ticks):
        batch = 2**i
        x0 = 86 + 550*(i%2)
        y0 = 165 + 300*(i//2)
        label(x0-58,y0-28,f'Batch = {batch}',20,weight=700)
        low,high = map(math.log,(ticks[0],ticks[-1]))

        def pos(v):
            return y0+194-194*(math.log(v)-low)/(high-low)

        for v in ticks:
            y = pos(v)
            add(f'<path d="M{x0} {y}h430" stroke="#d8e0ea"/>')
            label(x0-12,y+6,f'{v:g}',16,'end')
        xs = [x0+round(430*j/(len(ks)-1)) for j in range(len(ks))]
        for x,k in zip(xs,ks):
            label(x,y0+226,str(k),16,'middle')
        for mode in MODES:
            coords = [(x,pos(points[batch,mode,k])) for x,k in zip(xs,ks)]
            if any(not y0-10 <= y <= y0+204 for _,y in coords):
                raise ValueError('adjust ticks for updated data')
            curve(mode,coords)
    label(28,height-28,'横轴为 k 的离散测点，纵轴为对数刻度。各面板量程不同。',17)
    add('</g></svg>')
    subprocess.run(['rsvg-convert','-z','2','-o',str(root / f'p50-{n}.png')],
                   input=''.join(svg).encode(),check=True)


if __name__ == '__main__':
    for n in TICKS:
        plot(n)

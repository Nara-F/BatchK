"""Rebuild rounds 01–03 SVGs from checked-in per-run CSVs (stdlib only)."""
import csv
from collections import defaultdict
from math import log10
from pathlib import Path
from statistics import median
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[1] / 'docs/results'
BATCH = (1, 2, 4, 8, 16, 32)
INK, GREY, BLUE, TEAL, GOLD = '#162941', '#53667b', '#2864c4', '#007965', '#ae5700'


def rows(path):
    with (ROOT / path).open(encoding='utf8') as f:
        yield from csv.DictReader(f)


class Chart:
    def __init__(self, height, title, detail):
        self.parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1120 {height}" width="1120" height="{height}">',
            f'<title>{escape(title)}</title><desc>{escape(detail)}</desc>',
            '<rect width="100%" height="100%" fill="white"/>',
            '<g font-family="DejaVu Sans, Noto Sans CJK SC, sans-serif">',
        ]
        self.text(32, 45, title, 27, bold=True)
        self.text(32, 81, detail, 18, color=GREY)
        self.line(32, 104, 1088, 104)

    def text(self, x, y, s, size=18, anchor='start', color=INK, bold=False):
        self.parts.append(f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" '
                          f'fill="{color}" font-weight="{700 if bold else 400}">{escape(str(s))}</text>')

    def line(self, x, y, x2, y2, color='#d6e1ea', width=1):
        self.parts.append(f'<path d="M{x:.2f},{y} L{x2:.2f},{y2}" stroke="{color}" stroke-width="{width}"/>')

    def dot(self, x, y, color):
        self.parts.append(f'<circle cx="{x:.2f}" cy="{y}" r="6.5" fill="{color}" stroke="white" stroke-width="1.5"/>')

    def save(self, path):
        (ROOT / path).write_text('\n'.join(self.parts + ['</g></svg>','']), encoding='utf8')


def crossover():
    # Each cell must clear both percentiles in both independent scans.
    samples = defaultdict(list)
    for scan in ('round','focus'):
        for i in range(3):
            for r in rows(f'l4-k/{scan}{i}.csv'):
                for m in ('p50_us','p95_us'):
                    samples[int(r['batch']),int(r['k']),scan,m,r['strategy']].append(float(r[m]))
    assert all(len(v)==3 for v in samples.values())
    data = {key:median(v) for key,v in samples.items()}
    c = Chart(554, '01   什么时候切换到 Radix？', 'L4   /   N = 100K   /   D = 128      每格取两组扫描中 P50、P95 四个加速比的最小值')
    c.text(48, 145, '批量 B', bold=True)
    c.text(1000, 145, '切换起点', anchor='middle', bold=True)
    for k in range(14,21):
        c.text(184+110*(k-14), 145, f'k={k}', anchor='middle')
    for i,b in enumerate(BATCH):
        y = 186+48*i
        c.text(80,y,b,anchor='middle',bold=True)
        floor = {}
        for k in range(14,21):
            value = min(data[b,k,s,m,'repeated']/data[b,k,s,m,'radix']
                        for s in ('round','focus') for m in ('p50_us','p95_us'))
            floor[k] = value
            x = 184+110*(k-14)
            color = TEAL if value>1 else GOLD
            opacity = min(.34, .07+abs(value-1)*1.4)
            c.parts.append(f'<rect x="{x-53}" y="{y-28}" width="106" height="44" '
                           f'rx="4" fill="{color}" fill-opacity="{opacity:.3f}"/>')
            c.text(x,y,f'{value:.3f}',18,'middle',INK)
        cut = next(k for k in floor if all(floor[j]>1 for j in range(k,21)))
        c.text(1000,y,f'k ≥ {cut}',20,'middle',TEAL,True)
    c.text(32,486,'绿色 > 1   Radix 四项均领先',18,color=TEAL,bold=True)
    c.text(415,486,'橙色 ≤ 1   至少一项未领先',18,color=GOLD,bold=True)
    c.text(32,526,'加速比 = Repeated 延迟 ÷ Radix 延迟。切换起点要求从该 k 到 20 的每个整数均为绿色。',17,color=GREY)
    c.save('l4-k/crossover.svg')


def gemm():
    c = Chart(594,'02   数据库变大，cuBLAS 在更小的批量就能领先',
              'L4   /   D = 128      加速比 = 原 Fusion P50 ÷ cuBLAS + Top-K P50     ·     每档覆盖 30 个 k')
    for panel,(file,name) in enumerate([('warm100k','100K'),('compare1m','1M')]):
        samples = defaultdict(list)
        for r in rows(f'l4-gemm/{file}.csv'):
            samples[int(r['batch']),int(r['k']),r['scoring']].append(float(r['p50_us']))
        ks = {k for _,k,_ in samples}
        assert len(ks)==30 and all(len(v)==3 for v in samples.values())
        x = 32+548*panel
        c.text(x,145,f'N = {name}',22,bold=True)
        c.text(x+500,145,'最小值 – 最大值',16,'end',GREY)
        def scale(v):
            return x+60+304*log10(v/.6)/log10(12/.6)
        for tick in (.6,1,2,4,8,12):
            pos = scale(tick)
            c.line(pos,170,pos,463,INK if tick==1 else '#d6e1ea',2 if tick==1 else 1)
            c.text(pos,488,f'{tick:g}×',15,'middle',GREY)
        for i,b in enumerate(BATCH):
            y = 190+50*i
            ratios = [median(samples[b,k,'fusion'])/median(samples[b,k,'cublas']) for k in ks]
            lo,mid,hi = min(ratios),median(ratios),max(ratios)
            c.text(x,y+6,f'B={b}',16,bold=True)
            c.line(scale(lo),y,scale(hi),y,BLUE,5)
            c.dot(scale(mid),y,INK)
            c.text(x+500,y+6,f'{lo:.3f} – {hi:.3f}',15,'end',INK)
    c.line(32,515,1088,515)
    c.text(32,550,'横轴为对数刻度。蓝线表示 k 之间的范围，圆点为中位数。1× 右侧表示 cuBLAS 更快。',17)
    c.text(32,578,'100K 采用独立预热，1M 采用交错计时。持续反超还需核对 P95，判据见正文。',16,color=GREY)
    c.save('l4-gemm/speedup.svg')


def traffic():
    times = {int(r['block_b']):float(r['p50_us'])/1000 for r in rows('l4-ncu/grouped1000000.csv')
             if r['batch']=='32' and r['k']=='10'}
    reads = {}
    for r in rows('l4-ncu/kernels.csv'):
        if '_1000000_' in r['run'] and ('select<0, 0>' in r['kernel'] or
                                        'multi_select' in r['kernel'] or 'sgemm' in r['kernel']):
            reads[Path(r['run']).stem.split('_')[-1]]=float(r['dram__bytes_read.sum'])/1e6
    c = Chart(506,'03   数据复用减少显存读取，分块宽度 16 的整批延迟最低',
              'L4   /   N = 1M   /   D = 128   /   B = 32   /   k = 10      两项指标均越低越好')
    modes = [('fusion',0,'原 Fusion',GREY),('1',1,'新网格 · 1',BLUE),('16',16,'新网格 · 16',TEAL),
             ('32',32,'新网格 · 32',BLUE),('cublas',-1,'cuBLAS',GOLD)]
    for x,title,ticks in [(210,'首个内核 DRAM 读取量（MB）',[400,1000,4000,20000]),
                          (676,'整批 P50（ms）',[2,5,10,25,70])]:
        c.text(x,145,title,19,bold=True)
        def scale(v):
            return x+286*log10(v/ticks[0])/log10(ticks[-1]/ticks[0])
        for tick in ticks:
            pos=scale(tick)
            c.line(pos,163,pos,382)
            c.text(pos,405,f'{tick:,}',16,'middle',GREY)
        for i,(key,b,label,color) in enumerate(modes):
            y=184+45*i
            if x==210:
                c.text(32,y+6,label,18,color=color,bold=True)
            value=reads[key] if x==210 else times[b]
            c.dot(scale(value),y,color)
            c.text(x+398,y+6,f'{value:,.1f}' if x==210 else f'{value:.2f}',18,'end',color,True)
    c.line(32,425,1088,425)
    c.text(32,457,'两图为对数刻度。新网格后的数字是每块查询数。左图 cuBLAS 仅含 SGEMM，Fusion 包含局部选择。',16)
    c.text(32,485,'左图来自 Nsight Compute，右图来自关闭分析器后的整批计时，包含选择、归并和传输。',16,color=GREY)
    c.save('l4-ncu/traffic.svg')


if __name__ == '__main__':
    crossover()
    gemm()
    traffic()

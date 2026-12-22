# L4 单流 Top-K 第一轮

[返回实验索引](../README.md)

**k=16–20 是两种主路径的切换区间。**

![k=16–20 是两种主路径的切换区间。](crossover.svg)

以 B=1 为例，k=18 时至少一项未领先，k=19 和 20 时四项均领先。B=16、32 的起点虽然早到 k=16，但临界位置有些优势不足 1%，应在目标环境复测。

N=100000，D=128，NVIDIA L4 72 W，驱动 620.70.10，CUDA 13.2.86，sm_89。
每轮固定种子 42，使用整数向量，按批次同步调用 Engine::run，包含传输和主机结果构造，不含 RPC、排队和索引构建。
每项预热 5 次，三轮轮换策略。全量每轮 50 次，k=14–20 另做三轮，每轮 100 次。每个指标独立取三轮中位数。
每项计时前比对 CPU 排名和分数，另查全零查询的行号顺序。

| 实际 batch | 两组 P50、P95 持续优于 repeated 的首个 radix k | k=256 P50 加速 | k=1024 radix P50 / P95 (µs) | k=1024 QPS |
|---:|---:|---:|---:|---:|
|1|19|34.2×|233 / 241|4262|
|2|20|28.7×|295 / 306|6751|
|4|20|24.3×|355 / 373|11194|
|8|18|17.4×|583 / 615|13634|
|16|16|10.8×|1215 / 1236|13249|
|32|16|8.8×|2202 / 2237|14524|

切换规则检查从候选 k 到 20 的每个整数。它是两个主策略的保守分界，不保证所有单点最优。
batch 1 的 k=18、batch 2/4 的 k=19、batch 32 的 k=15 出现 P50 胜者反转。
shared 先把两段候选搬进共享内存，radix 直接读取。batch 1、k=512 时 shared 三轮均胜，P50 中位数 198 vs 223 µs。没有观察到适用于所有 batch 的第二个分界。
repeated 每块 256 行，仅测到 256。大于 24 的 k 是离散采样。
后续改变 N、D、batch 或设备时需重测，调度应使用实际批量。当前服务默认策略未按此表调整。

## 数据与复现

round0–2.csv 为全量计时。初版输出把 shared 写成 repeated，已按每轮固定轮换顺序和每组 6 个 batch 还原，并核对 radix 位置及行数。计时值未改动。
focus0–2.csv 为修正输出后的独立复测。summary.csv 和 refined.csv 分别汇总两组，gap_pct 是相对该组最快 P50 的额外耗时百分比。

```sh
make build/sweep
for i in 0 1 2; do
    build/sweep 100000 128 50 "$i" > "build/round$i.csv"
    build/sweep 100000 128 100 "$i" focus > "build/focus$i.csv"
done
python3 tests/summarize_sweep.py build/round?.csv > build/summary.csv
python3 tests/summarize_sweep.py build/focus?.csv > build/refined.csv
```

## 重绘图表

在仓库根目录运行 `python3 tests/plot_early.py`。脚本使用 Python 标准库，从前三轮 CSV 重新生成 SVG，无需 GPU。

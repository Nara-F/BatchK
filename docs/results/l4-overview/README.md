# 主 README 复测 · 四个规模的 Adaptive 实际调用

这次直接计时 `Scoring::adaptive`，补齐[第七轮开发集](../l4-adaptive/README.md)只有固定路径回放的 144 个位置。N、k、B 用过的配置仍属于开发集。独立验证继续使用第七轮五个新规模的 175 点。策略与引擎来自 `ce7d83b`，本轮只增加 `scale` 测试入口、汇总与图表。

## 口径

- NVIDIA L4，CUDA 13.2，CUTLASS 4.2.1，D=128，FP32，单 lane、常驻索引。每个 N 单独启动三个进程，按轮次把路径顺序左移 0、2、4 位。六条路径为 original、cuBLAS FP32 + Top-K、multi、single、dual、Adaptive。随机种子 42，向量分量为 −8 至 8 的整数，末行复制首行。每项先比对 CPU 的全部行号和分数，再预热 5 次，计时 20 次。
- [汇总表](summary.csv)每行一个 (N,k,B)。路径列为三轮整批 P50 的中位数，单位 µs。计时从主机调用到结果返回，包括数据传输，不含索引和引擎构建、预热、RPC 或排队。各轮原始 CSV 另含 P95 和 QPS。
- `best_fixed` 是五个固定路径中中位时间最小的一项。`adaptive_ratio` 是实测 Adaptive 时间除以这一最小值。配置等权，跨配置 P95 用最近秩。独立计时存在噪声，比值可小于 1。网格颜色按未舍入数值计算。
- [选路图](policy.svg)从编译后的 C++ 选择器读取分段端点和所有批量。[内核拆解](kernels.svg)使用[第六轮 Nsight 记录](../l4-followup/counters.csv)的 roof 系列，按首核和后续核分别求和，multi 固定 BLOCK_B=4。该图和[本轮延迟图](scale.svg)的计时范围不同。

## 复现

在仓库根目录执行。只重绘图和汇总表时，运行最后两行即可。重新采集会覆盖本目录的逐轮 CSV。

```bash
set -e
export CUTLASS_HOME=/path/to/cutlass-4.2.1
export NVIDIA_TF32_OVERRIDE=0
make build/sweep
for r in 0 1 2; do
  for n in 10000 100000 1000000 2500000; do
    build/sweep "$n" 128 20 scale "$r" 32 > "docs/results/l4-overview/s${n}r$r.csv"
  done
done
make check
python3 tests/plot_overview.py
```

# BatchK 交接与待办

[实验报告和数据索引](results/README.md) · [规模实验](results/l4-scale/README.md) · [构建说明](../README.md)

## 当前范围

- 保留五条基线。原 Fusion、cuBLAS FP32 + Top-K、多查询 Fusion、CuTe 单层、CuTe 双层均可独立测试。后续每轮都保留严格 FP32 cuBLAS 对照。
- 后续主线聚焦 **GPU 精确向量检索与 Top-K 算子优化（100K–2.5M 甜点区）**。Serving 调度降级为辅助验证层，保留现有固定 `50 µs` 攒批与类别优先策略（明确存在 Offline 饥饿风险与队列满拒绝边界），暂不投入复杂调度改造，也不触碰 16M 上限。
- 服务默认使用多查询 Fusion。可选策略 `Scoring::adaptive` 供启用 CUTLASS 的 D=128 引擎显式调用，依据 N、k 和实际 batch 选择执行路径，规则见 [l4_scoring](../src/cuda_engine.hpp)。它是 L4 上的试验性规则，不保证每个点的最优延迟。
- 复现时使用 [原始数据和测量方法](results/l4-scale/README.md)。测试程序把索引构建、CPU 正确性校验、预热排除在同步调用计时之外。不要用该延迟推断线上 RPC 的排队和尾延迟。

## 第七轮 · 自适应策略验证

[六路径验证与复现说明](results/l4-adaptive/README.md) · [策略实现](../src/cuda_engine.hpp) · [测试入口](../tests/sweep.cpp)

- 第六轮 `b4e4d56` 的 adaptive 在 N=37,003、k=512、B=7 时选用 dual，P50 是 cuBLAS 的 1.981 倍。当前规则对 N≤50,000 且 k>256 选择 cuBLAS。N=37,003 仅用于回归检查，五个新规模用于评估泛化。
- `validate` 将 adaptive 与五条固定基线同场比较，三轮轮换，每轮每项计时 20 次。D=128，k 取 10、24、96、256、257、512、1024，实际 B 取 1、3、7、16、29。检查实际调用延迟时应区分策略分派与独立计时波动。

- 三轮实测在 175 个新配置中有 154 个落在逐点最快延迟的 10% 内，固定 single 为 153 个。旧回退点降到同场 cuBLAS 的 1.012 倍。
- [ ] 如继续优化，先独立复核 50K–100K、k>256、中等 B 的并行度瓶颈。当前跨配置 P95 为 1.193 倍，最差为 1.567 倍。

## 第六轮完成记录

[第六轮报告、实测数据与复现步骤](results/l4-followup/README.md) · [英文](../README.md) · [简体中文](../README.zh-CN.md)

扩展项按原定范围继续暂缓，勾选表示已确认边界。

### P0　核心性能对比与 Roofline 归因

- [x] **补齐 FAISS GPU 同台对比**。在 `100K`、`1M`（及 `2.5M`）下，对齐 FP32 精度、输入分布与计时边界，对比 `FAISS GPU FlatIP` 与 `cuBLAS / multi / single / dual` 的 P50、P95、QPS 及峰值显存。（**选做**：若对比结果的显存/延迟差距显著，再补充显存-延迟 Pareto 权衡图）
- [x] **补全 Roofline 与算术强度分析**。基于 L4 FP32 峰值算力与显存带宽，计算 `B=1..32` 下的算术强度，结合 Nsight Compute 实测指标解释各路径从 Memory-bound 向 Compute/Merge-bound 迁移的拐点。
- [x] **补齐 2.5M 与 1M 大批量跨轮复测**。完成 `2.5M` 全批量及 `1M` `B=8/16/32` 的三轮独立轮换复测，重点排查 `k=10` 大批量、k=512 和 1024 的例外，记录 P50、P95、吞吐、显存峰值和每轮独立胜者。
- [x] **真实 FP32 与未采样区间校验**。用非整数 FP32 输入、重复向量和接近并列分数核对排序与行号；在 `10K–1M` 之间插入未参与调参的 `N`（并复核 `k=31/32/33`、`255/256/257` 与非整块 `batch`），评估 `Scoring::adaptive` 相对固定 `dual` 和 `cuBLAS` 的回退幅度。

### P1　解释和缩小算子断点

- [x] **分离 `k` 跨过 256 时的三项变化**。固定选择算法后分别改变 `BLOCK_B`、计算块行数和每次输出前的归并步数，用 Nsight Compute 记录寄存器、溢出、SM 吞吐、L2 命中率和 DRAM 读写。
- [x] **评估 `dual` 归并粒度**。对比双层的 2、4、8 步归并，单独拆解分数计算、块内 Top-K 和全局归并耗时。
- [x] **验证大 `N` 下的多 lane 显存预算**。分别估算常驻索引、每 lane 候选缓冲和 `cuBLAS` 分数矩阵，加入启动前的容量检查。

### P2　辅助层回归与后续边界（暂不碰 16M 上限）

- [x] **Serving 辅助层回归**。在带 gRPC 开发包的环境构建 `make serving`，用 `bash tests/service.sh 2 32 2 50051 10` 和 `1024` 做基础端到端回归。
- [x] **重构主文档叙事与补充中文 README（已按下方大纲完成）**。调整 `README.md` 叙事，突出 GPU 精确向量检索与 Top-K 算子优化主线，将 Serving 收拢为应用层验证载体；并同步补充一份简体中文主文档 `README.zh-CN.md`。具体改写按下方大纲执行。
- [x] **暂缓扩展项**。`N > 16M` 上限突破（`grid.y` 重构与 64-bit 偏移）、`k > 1024`、`batch > 32`、其他 `D` / 卡型与低精度测试暂不纳入本轮目标，保留当前 D=128 FP32 结果作为固定参照。

## 主文档叙事重构大纲（已执行）

1. **标题与一句话定位**
   - 英文：`BatchK — GPU Exact Vector Search & Top-K Optimization`
   - 中文：`BatchK｜GPU 精确向量检索与 Top-K 算子优化`
   - 开篇直接点明研究对象：单卡 GPU 上精确内积 Top-K 检索的访存瓶颈、中间分数矩阵开销与跨规模并行选择，不再从 gRPC 服务部署切入。
2. **目录顺序重组（倒转现有 `README.md` 的重心）**
   - **核心结果总览**：置顶展示 `100K / 1M / 2.5M` 下五条 CUDA/CuTe 路径与 `cuBLAS`、`FAISS GPU` 的关键延迟/显存对比，以及 Roofline 核心结论。
   - **GPU 优化演进主线**：按“发现瓶颈 → Top-K 算法 → 消除中间矩阵”三步展开：
     1. *跨规模 Profiling 与多查询分块*：用 Nsight Compute 解释 DRAM 读取从 `19.03 GB` 降至 `576 MB` 的原因，以及 `BLOCK_B` 增大时寄存器（80→144）与 Occupancy 的权衡。
     2. *Top-K 并行选择演进*：覆盖 `k=10..1024` 的逐轮 max 归约、Warp 双调排序/归并、CUB `BlockRadixSort` 与分段临界点分析。
     3. *CuTe Epilogue 融合与跨分块归并*：说明 `single` / `dual` 如何省去完整 `N×B` 分数矩阵的全局内存读写，并在中等 `k` 和大 `N` 上稳定领先。
   - **应用层载体（Serving 与混合调度）**：将 C++ gRPC 服务、Loopback 吞吐实验与早期 Python EDF 基准收拢到独立小节，定位为“验证 GPU 算子在批处理服务中端到端表现的载体”，并明确写出固定 `50 µs` 攒批窗口、队列上限 64、以及持续在线负载下 **Offline 存在饥饿风险** 的适用边界。
   - **构建与复现**：集中放置 CPU/CUDA 测试、`sweep`、CUTLASS、NCU 与 `serving` 的构建和复现命令。
3. **双语同步**
   - 先完成英文 `README.md` 定稿（顶部添加 `English | 简体中文` 互跳链接），再翻译整理 `README.zh-CN.md`，确保两份文档的数据口径与 [实验索引](results/README.md) 完全一致。

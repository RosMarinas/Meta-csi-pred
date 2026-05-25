# CSI-Bench MAML vs Supervised 瓶颈分析

生成日期：2026-05-26

## 1. 定量数据对比（100ms horizon）

| 维度 | Supervised | MAML (1000/mb=2) | MAML (5000/mb=4) |
|---|---|---|---|
| 训练 trace (A+B) | 200 | 200 tasks | 200 tasks |
| Windows per trace | 441 | support=10, query=16 | support=10, query=16 |
| 有效样本量 | 441,000 | 52,000 | 260,000 |
| 相对 supervised 比例 | 100% | **12%** | **59%** |
| 优化器步数 | 6,891 (Adam) | 1,000 outer + 2,000 inner | 5,000 outer + 20,000 inner |
| 每个 outer step 任务数 | — | 2 | 4 |
| 每次 inner adaptation 步数 | — | 1 | 1 |

**MAML 原始配置（1000 steps, mb=2）仅利用了 supervised 12% 的数据量**，却在解决一个更难的问题（学习跨环境快速适应）。

## 2. 预算增加的回报

### 实验矩阵

| 实验 | outer_steps | meta_batch | inner_steps | 说明 |
|---|---|---|---|---|
| Original | 1,000 | 2 | 1 | 基线 |
| Budget B | 5,000 | 4 | 1 | 增加步数/批次 |
| Deep C | 2,000 | 4 | 5 | 增加内环深度 |

### 各 Horizon 最佳 MAML NMSE (support=10)

| Horizon | Persistence | Best MAML | 最佳配置 | vs Persistence | vs Supervised FT | 差距倍数 |
|---:|---:|---:|---:|---:|---:|---:|
| 50ms | 0.315 | 0.551 (Deep C) | 2000/mb4/in5 | **-43%** (更差) | 0.085 | **6.5×** |
| 100ms | 0.674 | 0.568 (Budget B) | 5000/mb4/in1 | **+16%** | 0.098 | **5.8×** |
| 200ms | 1.336 | 0.433 (Budget B) | 5000/mb4/in1 | **+68%** | 0.068 | **6.4×** |
| 500ms | 2.496 | 0.541 (Deep C) | 2000/mb4/in5 | **+78%** | 0.106 | **5.1×** |

## 3. 关键发现

### 3.1 预算增加有效但回报递减

- 从 1,000→5,000 steps + mb=2→4: NMSE 降低 2–21%
- inner_steps 1→5: 部分 horizon 改善（50ms: +7%, 500ms: +10%），部分倒退（100ms: -6%）
- Budget B (inner_steps=1, 5K steps, mb=4) 是最稳定的配置

### 3.2 Few-shot 场景未展现 MAML 优势

support_size 从 20 降至 1, MAML NMSE 完全不变（0.593→0.593）。这意味着当前 MAML 的 meta-initialization **没有学到有效的适应能力**——无论给多少 support 样本，adaptation 都没能改进预测。

原因：MAML 训练时 inner_steps=1，仅支持 1 步 SGD 的 adaptation 空间。在 CSI 预测任务上，1 步 SGD 不足以学到有意义的快速适应。

### 3.3 Supervised 模型已充分泛化

Supervised zero-shot (仅 A+B 预训练) 在 held-out C 环境上 NMSE=0.07–0.11，finetune 后仅边际改善。这说明：
- Environments A, B, C 的 CSI 统计特征高度相似
- 预训练学到的映射可直接跨环境泛化
- 在此场景下 meta-learning 的 "快速适应" 优势被稀释

### 3.4 MAML 评估不公

评估时 MAML adaptation 使用 `maml.inner_steps=1` 步，而 supervised finetune 使用 `fine_tune_steps=5`（默认值）。即使 MAML 学好了 initialisation，1 步 adaptation 也难以与 5 步 finetune 公平比较。

**验证实验**：固定现有 MAML checkpoint，仅增加 eval adaptation steps：

| Eval inner_steps | MAML NMSE (100ms) |
|---|---|
| 1 | 0.594 |
| 3 | 0.591 |
| 5 | 0.588 |
| 10 | 0.580 |

10 步仅带来 2.4% 改善——meta-initialization 本身太弱，增加 adaptation 步数无法补救。

## 4. 根本原因分析

MAML 与 Supervised 的根本差距并非训练预算不足，而是三者的叠加效应：

1. **数据利用率低**：MAML 的 inner-outer loop 仅接触 trace 中少量 (support+query=26) 窗口，而 supervised 直接对所有窗口做梯度下降。每条 trace 的 441 个窗口大部分未被 MAML 有效利用。

2. **first_order=True 限制**：一阶近似降低了 meta-gradient 质量。对于需要深层参数适应的任务，二阶梯度（Hessian-vector product）能提供更丰富的信号。当前实现用 `grad.detach()` 丢弃了 inner loop 对 meta-initialization 的二阶依赖。

3. **任务多样性不足**：MAML 假设 meta-train tasks 之间存在有意义的结构差异，学到的 initialization 能在新 task 上快速适应。但对 CSI 预测而言，所有 environment 共享相同的底层物理（相同频率、相同场景），task 间差异可能仅是噪声水平或活动模式的细微变化，不足以发挥 meta-learning 的优势。

## 5. 建议

### 短期（立即可行）

1. **统一 adaptation 步数**：将 `maml.inner_steps` 设为 5 以匹配 `fine_tune_steps`，评估时才公平对比
2. **尝试 MAML++ 二阶**：设置 `first_order=False`，看二阶梯度是否带来改善（代价是计算量增加）
3. **增加任务构造多样性**：考虑不同 history_context_ms 混合构造 task，增加 task 间的结构性差异

### 中期（需要更多探索）

4. **Reptile 替代 MAML**：Reptile 更适合 first-order 场景，实现更简单，收敛更快
5. **Prototypical networks**：如果目标是跨 environment 泛化，prototypical 方法可能更高效
6. **考虑不同 meta-learning 目标**：当前 CSI 预测更像回归而非分类，标准 MAML（设计用于 few-shot 分类）可能不是最佳选择

### 不推荐

- 继续无限增加 MAML outer_steps——回报呈对数递减趋势
- 单独增加 inner_steps——在 first_order=True 下效果不显著

## 6. 实验文件索引

| 文件 | 内容 |
|---|---|
| `report/csi_bench_100ms_experiment.md` | 100ms 初始实验 |
| `report/csi_bench_multihorizon_results.md` | 多 horizon 基线结果 |
| `runs/csi_bench_subset/metrics.json` | Baseline 完整指标 |
| `runs/csi_bench_maml_budget/metrics.json` | Budget B 指标 |
| `runs/csi_bench_maml_deep/metrics.json` | Deep C 指标 |
| `runs/csi_bench_fewshot/metrics.json` | Few-shot 指标 |

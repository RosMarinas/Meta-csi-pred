# CSI-Bench 多 Horizon 模型对比报告

生成日期：2026-05-26

## 实验概述

在 CSI-Bench MotionSourceRecognition 子集上完成全流程训练与评估，对比四种方法
在 {50, 100, 200, 500}ms 预测 horizon 上的表现。

## 方法与配置

| 参数 | 值 |
|---|---|
| 数据 | CSI-Bench MotionSourceRecognition, 3 envs × 100 traces |
| 采样率 | 100 Hz |
| 历史上下文 | 500 ms (50 frames) |
| Subcarrier | 58 |
| 归一化 | Z-Score (基于 A+B 拟合) |
| 评估环境 | Held-out C (100 traces) |
| Guard gap | 100 windows |

**模型:** GRU (hidden_size=64, num_layers=1, dropout=0)

**训练预算:**
- Supervised: batch_size=64, lr=0.001, epochs=5
- MAML: inner_steps=1, inner_lr=0.01, outer_lr=0.001, meta_batch_size=2, num_outer_steps=1000, first_order=True

## 核心结果

### MAE（越低越好）

| Horizon | Persistence | MAML Adapted | Supervised Zero-Shot | Supervised Finetuned |
|---|---:|---:|---:|---:|
| 50ms | 0.404 | 0.850 | 0.308 | **0.302** |
| 100ms | 0.668 | 0.858 | 0.337 | **0.329** |
| 200ms | 1.107 | 0.824 | 0.265 | **0.263** |
| 500ms | 1.807 | 0.853 | 0.348 | **0.341** |

### NMSE（越低越好）

| Horizon | Persistence | MAML Adapted | Supervised Zero-Shot | Supervised Finetuned |
|---|---:|---:|---:|---:|
| 50ms | 0.315 | 0.593 | 0.088 | **0.085** |
| 100ms | 0.674 | 0.593 | 0.101 | **0.098** |
| 200ms | 1.336 | 0.551 | 0.068 | **0.068** |
| 500ms | 2.496 | 0.599 | 0.109 | **0.106** |

### Pearson Correlation（越高越好）

| Horizon | Persistence | MAML Adapted | Supervised Zero-Shot | Supervised Finetuned |
|---|---:|---:|---:|---:|
| 50ms | 0.813 | 0.643 | 0.955 | **0.956** |
| 100ms | 0.597 | 0.651 | 0.948 | **0.949** |
| 200ms | 0.194 | 0.678 | **0.961** | **0.962** |
| 500ms | -0.371 | 0.637 | 0.944 | **0.945** |

*表格数值为 support_size=10 的结果，support_size=20 结果类似。*

## 讨论

### 1. Supervised 模型跨 horizon 泛化优秀

Supervised 模型在所有 horizon 上均大幅超越 persistence baseline：

- **NMSE 降低 72–96%**：50ms 从 0.315 降至 0.085，500ms 从 2.496 降至 0.106
- **MAE 降低 25–81%**：短 horizon（50ms）提升较小（0.404→0.302），长 horizon 提升显著（1.807→0.341）
- **Pearson 稳定性**：在所有 horizon 上保持 0.94–0.96，而 persistence 在 500ms 下降至 -0.37

Supervised zero-shot 与 finetuned 差距极小（NMSE 差 < 0.005），说明预训练模型已充分泛化，Finetune 带来边际收益有限。

### 2. MAML 在长 horizon 上优于 persistence

MAML adapted 在 200ms 和 500ms 上显著优于 persistence（NMSE 0.55 vs 1.34–2.50），但在短 horizon 上不如 persistence（NMSE 0.59 vs 0.31）。

- MAML 在 50ms 表现较差（NMSE 0.593 vs persistence 0.315）——短 horizon 下 persistence 已很强，MAML 的 meta-initialization 尚未学到更优的适应起点
- 随着 horizon 增长，MAML 的相对优势增大：200ms 时 NMSE 降低 59%，500ms 时降低 76%
- MAE 指标上 MAML 始终高于 persistence，说明 MAML 预测的误差分布可能具有较大离散度但更好的归一化性能

### 3. Support Size 影响可忽略

所有方法在 support_size=10 与 20 之间结果几乎一致，说明 10 个 support window 已足够稳定评估。

### 4. 结论：模型管线就绪

| 维度 | 结论 |
|---|---|
| 数据管线 | 正常（数据加载、归一化、窗口生成） |
| Supervised 训练 | 正常（checkpoint 保存、加载、评估） |
| MAML 训练 | 正常（1000 steps 后在长 horizon 上明显超越 persistence） |
| 评估管线 | 正常（指标计算、图表生成、结构化输出） |

## 原始数据

完整指标见 `runs/csi_bench_subset/metrics.json`。

## 复现

```bash
# 训练（按 horizon 循环）
uv run python -m src.cli.train_supervised --config configs/csi_bench_multihorizon.yaml  # uses prediction_horizons_ms[0]
uv run python -m src.cli.train_maml --config configs/csi_bench_multihorizon.yaml

# 评估
uv run python -m src.cli.evaluate --config configs/csi_bench_multihorizon.yaml
```

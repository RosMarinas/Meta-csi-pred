# Phase 1 实验总结大纲：MAML for CSI Amplitude Prediction

> 本文档是 Phase 1 实验的完整回顾与整理，为后续 presentation 准备素材。
> 目标是理清逻辑链条、标注数据来源、整理关键数据与图表建议。
> 这不是定稿报告，是"弹药库"。

---

## 目录

1. [执行摘要](#1-执行摘要)
2. [实验设置与基础设施](#2-实验设置与基础设施)
3. [Phase 0：基础设施与基线建立](#3-phase-0基础设施与基线建立)
4. [Phase 1：初始结果与差距量化](#4-phase-1初始结果与差距量化)
5. [Phase 2：根本原因分析](#5-phase-2根本原因分析)
6. [Phase 3：任务构造突破](#6-phase-3任务构造突破)
7. [Phase 4：探明上限](#7-phase-4探明上限)
8. [Phase 5：收尾与综合](#8-phase-5收尾与综合)
9. [文件与图表索引](#9-文件与图表索引)
10. [未来方向](#10-未来方向)

---

## 1. 执行摘要

### 1.1 一句话结论

**在 CSI-Bench MotionSourceRecognition 子集上，MAML 未能在当前设置下激活真正的 few-shot adaptation——其性能的 ~97% 来自初始化质量，而非来自 support-driven 的快速适应。**

监督预训练（环境 A+B）已充分泛化到环境 C（NMSE 0.07-0.11），而 MAML 即使经过最佳 task 构造和超参优化也只能达到 NMSE ~0.12-0.23。Support 尺寸在所有条件下均平坦（NMSE 变化 < 0.002），自适应仅贡献 2.7%（归一化）到 10%（非归一化）的 MSE 改善。

### 1.2 关键转折点

| # | 转折 | 证据 | 影响 |
|---|---|---|---|
| 1 | Support-size 平坦（Exp 6） | NMSE=0.593, s=1→20 不变 | 排除"只是需要更多预算" |
| 2 | 步数匹配评估（Exp 7） | MAML 5-step=0.587 vs SupFT 1-step=0.101 | 排除"评估不公平" |
| 3 | 二阶 MAML（Exp 8） | 仅提升 1.4%（0.562→0.554） | 排除"一阶近似太弱" |
| 4 | 多 anchor task 构造（Exp 9） | NMSE 改善 2.5×（0.593→0.233） | 确认 task 构造是主导瓶颈 |
| 5 | Zero-shot 基线（Exp 10） | 97% 性能来自初始化 | 自适应几乎无贡献 |
| 6 | 非归一化（Exp 11） | 自适应增益 2.7%→10% | 归一化抑制部分信号，但非根因 |
| 7 | Strided support（Exp 12） | 仍平坦 | 时间冗余不是根因 |

### 1.3 核心结论

- **Task construction >> 训练预算**（多 anchor 改善 2.5×，预算改善 < 20%）
- 评估公平性和梯度近似是次要因素
- 归一化抑制了 trace 特定的校准信号（自适应增益从 2.7% 增至 10%）
- Support 尺寸在所有条件下均平坦——支持样本几乎不携带任务信息
- 监督学习始终优于 MAML——共享预测器在此设置中已经足够

---

## 2. 实验设置与基础设施

### 2.1 数据集：CSI-Bench MotionSourceRecognition

| 项目 | 值 |
|---|---|
| 原始环境 | E13→A（train）, E18→B（train）, E16→C（test, held-out） |
| 每环境 trace 数 | 100 |
| 子载波数 | 58（4×58 MIMO → 平均 → 58） |
| 采样率 | 100 Hz |
| 历史上下文 | 500 ms（50 frames） |
| 预测视野 | 10/20/50/100/200/500 ms |
| 活动分布 | Walking(73), Sneaking(71), Running(59), Combined(32), Jogging(27), Fast_Walking(25), 其他(13) |

**来源：**
- 原始数据：`data/raw/MotionSourceRecognition/`（HDF5 格式）
- 处理后：`data/processed/csi_bench_subset/manifest.json`
- 持久性基线：`data/processed/csi_bench_subset/horizon_sweep.json`

**图表建议：**
- 图 2.1：各环境活动分布堆叠柱状图
- 图 2.2：多段 trace 的 CSI 幅度热图对比（动态 vs 静态）

### 2.2 数据预处理流程

```
HDF5 raw → MIMO averaging (4×58→58) → NaN/inf filtering → dynamism scoring
  → per-environment stratified sampling (100 traces) → npz save
  → window generation (stride=1, history=50, horizon=varying)
  → z-score normalization (fit on A+B only, apply to all)
```

**关键文件：**
- `src/data/csi_bench_adapter.py` — 数据加载、MIMO 平均、动态性评分、subset 保存
- `src/data/windows.py` — `make_supervised_windows()` 窗口生成
- `src/data/normalization.py` — `ZScoreNormalizer`，仅基于 A+B 训练
- `src/cli/prepare_data.py` — 流程编排

**图表建议：**
- 图 2.3：数据流示意图（从 HDF5 到 windows 的完整链路）

### 2.3 模型架构：GRU Predictor

```
Input: [batch, history_window(50), num_subcarriers(58)]
  → GRU(hidden_size=64, num_layers=1, dropout=0.0)
  → final hidden state [batch, 64]
  → Linear(64, 58)
  → Output: [batch, 58]
```

总参数量约 15,000。

**关键文件：**
- `src/models/predictors.py` — `GRUPredictor` 定义、`build_predictor()` 工厂函数
- `src/cli/train_supervised.py` — `build_model()` 调用

**图表建议：**
- 图 2.4：GRU 预测器架构图

### 2.4 评估方法：三种方案的概念与区别

#### 2.4.1 Persistence（保持上一个值）

**概念：** 最简单的预测器，假设 CSI 幅度在短期内变化很小。未来值 ≈ 最近一帧的幅值。没有学习过程。

**实现：**
```python
prediction = X[:, -1, :]  # 输入窗口的最后一帧（shape: [batch, 58]）
```
无需训练，无参数。

**为什么选它：**
- 提供性能下界（trivial baseline）
- 如果学习模型不能超越它，说明任务太简单，不需要学习
- 10ms 视野上 NMSE=0.015（几乎完美预测），但 500ms 视野上 NMSE=0.934（完全失效）
- 这一定义了问题的"难度梯度"：短视野容易，长视野需要学习

**限制：**
- 本质上是零阶保持，无法学习时间结构
- 长视野下信号自相关衰减，性能崩溃

#### 2.4.2 Supervised Finetuning（监督预训练 + 微调）

**概念：** 两阶段过程：
1. **预训练：** 在环境 A+B 的全部窗口上训练 GRU 模型，学习通用的 CSI 时序映射
2. **微调（Finetuning）：** 在环境 C 的少量 support 样本上继续训练（SGD 几步），适应 C 的特定条件

**实现：**
```python
# 阶段 1：预训练
model = GRUPredictor()
train_supervised(model, X_A_B, y_A_B, epochs=5, lr=0.001)
save_checkpoint(model, "supervised_horizon_10.pt")

# 阶段 2：评估（两种模式）
# --- Zero-shot（不微调）---
pred_zero = model(X_C_query)

# --- Finetuned（微调后）---
model_finetuned = clone_model(model)
finetune_model(model_finetuned, X_C_support, y_C_support, steps=5, lr=0.01)
pred_finetuned = model_finetuned(X_C_query)
```

**为什么选它：**
- 最直接的迁移学习基线
- 对比 zero-shot 和 finetuned 可以量化"微调到底带来了多少提升"
- 如果 supervised finetuned 已经足够好，说明 A/B/C 之间的领域差异很小，MAML 没有发挥空间
- 实验结果：zero-shot NMSE=0.100 vs finetuned NMSE=0.098（差异仅 2%）→ 预训练已充分泛化

#### 2.4.3 MAML（Model-Agnostic Meta-Learning）

**概念：** 学习一个对**新任务**容易适应*的初始化参数 θ*。核心思想是在训练时直接模拟"适应到新任务"的过程，让元初始化本身针对 few-shot 适应进行优化。

**双循环结构：**

```
外循环（元学习）：
  采样一个 task（support + query 来自同一 trace）
  → 内循环：在 support 上计算梯度 → θ' = θ - α∇L_support(θ)
  → 在 query 上评估 θ' 的损失
  → 外循环更新 θ 以降低 query 损失（梯度通过内循环反传）

内循环（适应）：
  从 θ 开始，在 task 的 support 上做几步 SGD
```

**实现：**
```python
# 训练
maml_meta_train(
    model, tasks,
    num_outer_steps=1000,  # 外循环步数
    meta_batch_size=2,     # 每步采样的任务数
    inner_steps=1,         # 内循环步数
    inner_lr=0.01,         # 内循环学习率
    outer_lr=0.001,        # 外循环学习率
    first_order=True,      # 一阶梯度近似
)
save_checkpoint(model, "maml_horizon_10.pt")

# 评估（两种模式）
# --- Zero-shot（无适应）---
pred_zero = maml_model(X_C_query)

# --- Adapted（在 C 支持上适应后）---
adapted = clone_model(maml_model)
finetune_model(adapted, X_C_support, y_C_support, steps=5, lr=0.01)
pred_adapted = adapted(X_C_query)
```

**为什么选它：**
- MAML 是元学习领域最经典、引用最高的算法之一
- 它承诺的不是"学会一个好的初始化"，而是"学会快速适应"——这正是我们想测试的能力
- 在此问题中，MAML 应该通过 C 环境的 support 样本，快速识别 C 的信道特性并相应调整预测
- 如果 MAML 的 adapted 优于 supervised finetuned，就说明元学习比传统迁移学习更适合 CSI 场景

**关键参数（实验中已探索的范围）：**

| 参数 | 默认值 | 探索范围 | 作用 |
|---|---|---|---|
| `num_outer_steps` | 20 | 20 → 1000 → 5000 | 元训练总步数 |
| `meta_batch_size` | 2 | 2 → 4 | 每步采样的任务数 |
| `inner_steps`（训练时） | 1 | 1 → 5 | 内循环适应步数 |
| `first_order` | True | True → False | 是否忽略二阶梯度 |
| `tasks_per_trace` | 1 | 1 → 20 | 每条 trace 生成的任务数 |
| `support_spacing` | 1 | 1 → 10 | 支持窗口间隔 |

#### 2.4.4 三种方法的本质区别

| 维度 | Persistence | Supervised Finetuning | MAML |
|---|---|---|---|
| **训练数据** | 不需要 | A+B 全部窗口 | A+B 构成的 episode |
| **参数初始化** | 无 | 随机 → 预训练 | 元初始化 θ（外循环学习） |
| **C 环境适应方式** | 无 | 在 C support 上微调全部参数 | 在 C support 上内循环几步 |
| **适应后的参数** | — | 同一个模型继续训练 | 从 θ 出发的几步更新 |
| **核心假设** | 信号局部平稳 | A/B/C 共享相同映射 | 环境间有共享结构 + 特有偏移 |
| **训练损失** | — | MSE（回归目标） | Query loss 通过内循环传播 |
| **测试时所需数据** | 无 | 少量 support 样本 | 少量 support 样本 |

**为什么需要这三种方法：**

1. **Persistence** 定义下界——任何学习模型首先要解决的问题是"超越不做任何学习的预测"
2. **Supervised Finetuning** 定义上界——如果一个简单的两阶段迁移学习已经达到优秀性能，说明任务本身不需要复杂的元学习
3. **MAML** 是我们真正要测试的方法——它的性能与 supervised finetuning 的差距，直接回答了核心问题："元学习是否能比传统迁移学习更适合 CSI 快速适应？"

Phase 1 的最终结论：**Supervised Finetuning 已经足够好（zero-shot NMSE=0.100），MAML 的 adapted（NMSE=0.122-0.233）无法超越它，因为 A/B/C 的共享预测已经覆盖了大部分性能。**

#### 2.4.5 评估协议

每轮评估运行四种方法 × N 个预测视野 × M 个 support_size，输出统一指标：

```yaml
评估方法列表:
  - persistence:          # 保持上一个值
  - supervised_zero_shot: # 监督预训练，不微调
  - supervised_finetuned: # 监督预训练 + 在 C support 上微调
  - maml_zero_shot:       # MAML 元初始化，不适应
  - maml_adapted_steps_K: # MAML 元初始化 + 在 C support 上 K 步适应

评估指标:
  - NMSE（归一化 MSE，无量纲）
  - MSE（原始尺度）
  - MAE（平均绝对误差）
  - Pearson correlation（线性相关性）
```

**来源：** `src/cli/evaluate.py` 中 `_evaluate_horizon()` 函数

### 2.5 训练流程对比

| 维度 | 监督学习 | MAML |
|---|---|---|
| 数据利用 | A+B 全部窗口（~441K） | Episode support+query（~52K） |
| 优化器步数 | 6,891（Adam） | 1,000×2（外×内） |
| 每步样本 | 64 | support_size=10 + query_size=16 |
| 相对数据量 | 100% | 12%（1000 steps）~59%（5000 steps） |

**关键文件：**
- `src/training/supervised.py` — `train_supervised()`
- `src/training/meta_train.py` — `maml_meta_train()`
- `src/training/finetune.py` — `clone_model()`, `finetune_model()`
- `src/cli/evaluate.py` — 评估流程（4 方法 × N 视野 × M support 尺寸）

### 2.6 配置系统

基于 YAML + `DEFAULT_CONFIG` merge。实验输出目录从配置文件名自动派生。

**关键配置字段：**

| 字段所属 | 字段名 | 典型值 | 说明 |
|---|---|---|---|
| `maml` | `num_outer_steps` | 1000 / 5000 | 外循环步数 |
| `maml` | `meta_batch_size` | 2 / 4 | 每步任务数 |
| `maml` | `inner_steps` | 1 / 5 | 内循环步数（训练时） |
| `maml` | `first_order` | true / false | 一阶梯度近似 |
| `maml` | `tasks_per_trace` | 1 / 20 | 每条 trace 生成的任务数 |
| `maml` | `dynamic_select` | false / true | 按方差选择锚点 |
| `maml` | `support_spacing` | 1 / 10 | 支持窗口间隔步长 |
| `evaluation` | `support_sizes` | [1,3,5,10,20] | 评估时支持集大小 |
| `evaluation` | `inner_steps` | [1,3,5,10] | 评估时自适应步数 |
| `data` | `normalize` | true / false | 是否 z-score 归一化 |

**来源：** `src/config/schema.py`

---

## 3. Phase 0：基础设施与基线建立

### 3.1 持久性基线扫描

**问题：** 简单的"保持上一个值"预测器在 CSI 数据上表现如何？在多大预测视野下任务有非平凡难度？

**结果：**

| 预测视野 | NMSE | MAE | Pearson |
|---|---:|---:|---:|
| 10 ms | 0.015 | 0.081 | 0.977 |
| 20 ms | 0.035 | 0.143 | 0.945 |
| 50 ms | 0.118 | 0.315 | 0.813 |
| **100 ms** | **0.252** | **0.520** | **0.596** |
| 200 ms | 0.500 | 0.862 | 0.194 |
| 500 ms | 0.934 | 1.407 | -0.371 |

**结论：**
- 短视野（10-50ms）：持久性极强（NMSE 0.015-0.118），CSI 序列高度局部连续
- 长视野（200-500ms）：持久性失效（NMSE 0.500-0.934，Pearson 转为负值）
- 任务在 ≥100ms 下具有非平凡难度（NMSE > 0.25），是学习模型有意义的评估窗口

**来源：** `data/processed/csi_bench_subset/horizon_sweep.json`

**图表建议：**
- 图 3.1：持久性退化曲线——NMSE vs 预测视野（x 轴对数刻度）
- 图 3.2：Pearson 相关系数退化曲线

### 3.2 100ms 单视野验证

**问题：** 端到端流水线（数据→训练→评估）是否正常工作？

**配置：** `configs/csi_bench_100ms.yaml`
- 预测视野：100ms（10 frames）
- 监督：batch=64, epochs=5
- MAML：outer_steps=20（烟测预算）, mb=2

**结果（support_size=10, 100ms）：**

| 方法 | NMSE | MAE | Pearson |
|---|---:|---:|---:|
| Persistence | 0.674 | 0.668 | 0.597 |
| Supervised zero-shot | **0.098** | **0.327** | **0.948** |
| Supervised finetuned | **0.095** | **0.321** | **0.950** |
| MAML adapted（20 steps） | 0.929 | 1.143 | 0.274 |

**结论：**
- 监督模型端到端可用——NMSE=0.098（比持久性降低 85%），Pearson~0.95
- MAML 训练预算严重不足（20 outer steps = 不可用）
- 流水线验证通过（数据加载、checkpoint、评估、图表全部正常）

**来源：** `configs/csi_bench_100ms.yaml`, `runs/csi_bench_100ms/metrics.json`, `report/csi_bench_100ms_experiment.md`

**图表建议：**
- 图 3.3：四种方法在 100ms 的指标对比柱状图

### 3.3 多视野基准测试

**问题：** 四种方法在 50-500ms 多个视野下的完整对比？MAML 在 1000 steps 下是否有竞争力？

**配置：** `configs/csi_bench_multihorizon.yaml`
- 预测视野：[50, 100, 200, 500]ms
- MAML：outer_steps=1000, mb=2, inner_steps=1

**结果（NMSE, support_size=10）：**

| 预测视野 | Persistence | MAML | Sup Zero-shot | Sup Finetuned |
|---|---:|---:|---:|---:|
| 50ms | 0.315 | 0.593 | 0.088 | **0.085** |
| 100ms | 0.674 | 0.593 | 0.101 | **0.098** |
| 200ms | 1.336 | 0.551 | 0.068 | **0.068** |
| 500ms | 2.496 | 0.599 | 0.109 | **0.106** |

**关键发现：**
- 监督模型在所有视野上大幅超越持久性
- 监督 zero-shot vs finetuned 差距可忽略（NMSE < 0.005）——预训练已充分泛化
- MAML 在长视野上优于持久性，但短视野（50ms）反而不如持久性
- **MAML 与监督的差距为 5-6×**
- support_size=10 vs 20 无区别

**来源：** `configs/csi_bench_multihorizon.yaml`, `runs/csi_bench_subset/metrics.json`, `report/csi_bench_multihorizon_results.md`

**图表建议：**
- 图 3.4：视野退化曲线——四种方法叠加（NMSE vs 预测视野，对数刻度）
- 现有：`runs/csi_bench_subset/figures/horizon_degradation.png`

---

## 4. Phase 1：初始结果与差距量化

### 4.1 数据利用率分析

**问题：** MAML 与监督学习的训练数据量差距有多大？

| 维度 | 监督学习 | MAML（1000, mb=2） | MAML（5000, mb=4） |
|---|---|---|---|
| 训练 trace（A+B） | 200 | 200 | 200 |
| 有效窗口数 | ~441,000 | ~52,000 | ~260,000 |
| 相对监督比例 | 100% | **12%** | **59%** |
| 优化器步数 | 6,891 | 1,000 外 + 2,000 内 | 5,000 外 + 20,000 内 |

**含义：** MAML 仅使用监督学习 12% 的数据量，却在解决一个更难的问题（跨环境快速适应）。差距远超 12%，说明存在更基本的因素。

**来源：** `report/csi_bench_maml_analysis.md`

### 4.2 Support-size 不敏感性（基础版）

**结果（100ms, support_size sweep）：**

| Support size | MAML NMSE |
|---|---|
| 1 | 0.593 |
| 3 | 0.593 |
| 5 | 0.593 |
| 10 | 0.593 |
| 20 | 0.593 |

**这是 Phase 1 最重要的异常发现：** support_size 从 1 到 20 完全不影响结果。MAML 的 adaptation 机制没有从更多 support 样本中提取任何任务信息。

**来源：** `runs/csi_bench_fewshot/metrics.json`

**图表建议：**
- 图 4.1：support-size 扫描曲线（多条平坦线在不同条件下叠加）

### 4.3 四个候选假设

基于初始结果和 support-size 平坦性，提出四条假设：

1. **训练预算不足**——MAML 需要更多外循环步数和更大批次
2. **评估不公平**——MAML adaptation 步数=1 vs 监督微调步数=5
3. **一阶近似太弱**——二阶 MAML 可能更好
4. **任务多样性不足**——固定前缀 episode 构造限制 MAML 学习空间

**来源：** `docs/phase1/issues/dcr-csi-bench-maml-optimization.md`

---

## 5. Phase 2：根本原因分析

> 策略：依次检验每个假设，保持其他条件不变，隔离真实瓶颈。

### 5.1 实验 1：预算缩放（检验假设 1）

**配置：** `configs/csi_bench_maml_budget.yaml`（outer_steps=5000, mb=4）
**补充：** `configs/csi_bench_maml_deep.yaml`（outer_steps=2000, mb=4, inner_steps=5）

**最佳 MAML vs 监督（NMSE）：**

| 预测视野 | 最佳 MAML | 配置 | 监督 NMSE | 差距倍数 |
|---|---:|---|---:|---:|
| 50ms | 0.551 | Deep C（2000/mb4/inn5） | 0.085 | 6.5× |
| 100ms | 0.568 | Budget B（5000/mb4/inn1） | 0.098 | 5.8× |
| 200ms | 0.433 | Budget B | 0.068 | 6.4× |
| 500ms | 0.541 | Deep C | 0.106 | 5.1× |

**结论：** 预算增加有效果但回报递减。即使在最佳预算下差距仍为 5-6×。排除为主要瓶颈。

**来源：** `report/csi_bench_maml_analysis.md`
**图表建议：** 图 5.1：预算回报递减曲线（outer_steps vs NMSE）

### 5.2 实验 2：步数匹配评估（检验假设 2）

**配置：** `configs/csi_bench_fair_eval.yaml`
- 使用相同 checkpoint，仅改变评估时的步数

**结果（support=10, 100ms）：**

| 方法 | 1 步 | 5 步 |
|---|---|---|
| MAML | 0.593 | 0.587 |
| Supervised finetuned | 0.101 | 0.098 |

**结论：** 步数匹配不能弥合差距。MAML 5-step（0.587）远差于 supervised 1-step（0.101）。排除评估不公平。

**来源：** `report/csi_bench_validation_report.md §2.1`
**图表建议：** 图 5.2：步数匹配对比柱状图

### 5.3 实验 3：一阶 vs 二阶 MAML（检验假设 3）

**配置：** `configs/csi_bench_second_order.yaml`（outer_steps=5000, mb=4, first_order=false）

**结果（100ms）：**

| 方法 | NMSE | MAE | Pearson |
|---|---|---|---|
| First-order MAML | 0.562 | 0.826 | 0.626 |
| Second-order MAML | **0.554** | **0.815** | **0.641** |
| Supervised finetuned | 0.098 | 0.330 | 0.949 |

**结论：** 二阶改善仅 1.4%（0.562→0.554），差距仍为 5.7×。梯度近似不是主要瓶颈。

**来源：** `report/csi_bench_validation_report.md §2.2`
**代码变更：** `src/models/maml.py`（create_graph, grad.detach）

**图表建议：** 图 5.3：一阶 vs 二阶 vs 监督对比柱状图

### 5.4 转折点 1：三个假设被排除

| 假设 | 验证结果 | 状态 |
|---|---|---|
| "训练预算不足" | 部分成立，回报递减 | 排除为主要瓶颈 |
| "评估不公平" | 不成立，步数匹配后差距不变 | 排除 |
| "一阶近似太弱" | 部分成立，二阶改善 1.4% | 排除为主要瓶颈 |
| "任务多样性不足" | **待验证** | **最可能根因** |

**转向任务构造的理由：**
- Support 尺寸不影响 MAML 结果
- 监督 zero-shot 已经极强（A/B/C 共享相似分布）
- 固定前缀 episode 仅使用每条 trace 0.3% 的窗口

**来源：** `docs/phase1/issues/csi-bench-task-validity.md`

---

## 6. Phase 3：任务构造突破

### 6.1 多 anchor + 动态选段

**问题：** 如果 MAML 从每条 trace 获得更丰富多样的任务，是否会学得更好？

**改动：** 只改了 `_tasks()` 函数，新增两个字段：
- `tasks_per_trace=20`：每条 trace 生成多个任务
- `dynamic_select=true`：按 y 方差排名，选高动态性片段作为锚点

**保持不变的参数：** 1000 outer steps, mb=2, inner_steps=1, GRU hidden=64（与固定前缀实验完全一致）

**结果（100ms）：**

| 方法 | NMSE | MAE | Pearson |
|---|---|---|---|
| **MAML adapted（新）** | **0.233** | **0.527** | **0.903** |
| MAML adapted（旧） | 0.593 | 0.858 | 0.651 |
| Supervised zero-shot | 0.100 | 0.334 | 0.949 |
| Supervised finetuned | 0.097 | 0.327 | 0.950 |
| Persistence | 0.674 | 0.668 | 0.597 |

**改善幅度：**

| 指标 | 旧→新 | 变化 |
|---|---|---|
| MAML NMSE | 0.593→0.233 | **2.5× 改善** |
| MAML Pearson | 0.651→0.903 | +0.25 |
| Gap to supervised（NMSE 比） | 6.0×→2.3× | 缩小 2.6× |

**结论：任务构造是主导瓶颈。** 零预算增加（相同 1000 steps, 相同模型），仅靠修复 task 构造就实现 2.5× NMSE 改善。这个改善幅度超过了之前所有预算缩放实验的总和。

**来源：** `configs/csi_bench_multianchor.yaml`, `runs/csi_bench_multianchor/metrics.json`, `report/csi_bench_multianchor_experiment.md`
**代码：** `src/cli/train_maml.py` 中 `_tasks()` 函数

**图表建议：**
- 图 6.1：突破性对比——新旧 MAML vs 监督 vs 持久性柱状图
- 图 6.2：单 trace 上的锚点位置示意图（1 个 vs 20 个）

### 6.2 多 anchor 下的 support-size 与步数扫描

**问题：** 有了更好的 task 构造，support-size 敏感性是否出现？步数效应如何？

**配置：** `configs/csi_bench_multianchor_sweep.yaml`
- 扫描 support_size：[1,3,5,10,20]
- 扫描 adaptation steps：[0（zero-shot）, 1, 3, 5, 10]

**完整扫描矩阵（NMSE, 100ms）：**

| Support \ Steps | 0（zero-shot） | 1 | 3 | 5 | 10 |
|---|---:|---:|---:|---:|---:|
| 1 | 0.2364 | 0.2357 | 0.2345 | 0.2334 | 0.2310 |
| 3 | 0.2364 | 0.2357 | 0.2344 | 0.2332 | 0.2306 |
| 5 | 0.2364 | 0.2357 | 0.2343 | 0.2330 | 0.2303 |
| 10 | 0.2364 | 0.2356 | 0.2342 | 0.2329 | 0.2300 |
| 20 | 0.2364 | 0.2356 | 0.2342 | 0.2329 | 0.2299 |

**三个关键发现：**

1. **水平轴（步数）：** 1→10 步，NMSE 降低 ~0.006。步数有微小但可测的效应。
2. **垂直轴（support 尺寸）：** s=1→20，NMSE 变化 < 0.001。**Support 尺寸完全无关。**
3. **Zero-shot vs adapted：** 0.2364→0.2299。**自适应增益仅 2.7%。**

**核心结论：MAML ~97% 的性能来自初始化质量，而非 support-driven 的自适应。**

**来源：** `report/csi_bench_adaptation_sweep.md`
**图表建议：**
- 图 6.3：步数-支持热力图（颜色 = NMSE，x = adaptation steps，y = support size）
- 图 6.4：零样本 vs 自适应对比瀑布图

### 6.3 为什么 task construction 是瓶颈

定量分析：

| 指标 | 固定前缀 | 多 anchor |
|---|---|---|
| 每条 trace 的任务数 | 1 | 20 |
| 每任务窗口数 | 26 | 26 |
| 覆盖窗口数 | 26/446 | 520/446 |
| **覆盖率** | **0.3%** | **6.3%** |
| 锚点选择 | 固定从 0 开始 | 按方差排名选高动态 |
| 结果：MAML NMSE | 0.593 | 0.233 |

固定前缀只用了每个 trace 最开始的 26 个低动态性窗口。多 anchor 采样到 20 个不同位置（优先高动态性片段），产生了更丰富的任务分布，从而学到更好的元初始化。

---

## 7. Phase 4：探明上限

### 7.1 分离初始化与自适应

**关键数据（100ms, 多 anchor, 归一化）：**

| 组件 | NMSE | 占比 |
|---|---|---|
| MAML zero-shot（初始化） | 0.2364 | ~97.3% |
| MAML adapted（+adaptation） | 0.2299 | -2.7% |
| 监督 zero-shot | 0.1004 | 参考 |

**结论：元初始化承担了 ~97% 的性能。自适应几乎不贡献。**

### 7.2 非归一化实验

**假设：** Z-score 归一化移除了 MAML 可用于 trace 特定校准的信号（如平均幅值）。

**配置：** `configs/csi_bench_unnorm.yaml` — 与多 anchor 相同，仅 `normalize: false`

**结果（100ms, support_size=10）：**

| 方法 | MSE | NMSE | Pearson |
|---|---|---|---|
| MAML zero-shot | 0.398 | 0.136 | 0.858 |
| MAML adapted（10-step, s=20） | 0.358 | 0.122 | 0.861 |
| **自适应增益** | **-10.0%** | | |
| Supervised zero-shot | 0.131 | 0.045 | 0.939 |

**与归一化对比：**

| 设置 | 自适应增益（MSE） | Support-size 敏感性 |
|---|---|---|
| 归一化 | 2.7% | 平坦（Δ<0.002） |
| **非归一化** | **10.0%** | **平坦（Δ<0.002）** |

**结论：**
- 归一化确实抑制了 trace 特定校准信号（自适应增益 3.5×）
- 但 support-size 敏感性仍然不存在
- Gap to supervised 反而扩大到 3.0×（归一化时 2.3×）
- 非归一化下的自适应更像标度校准，而非真正的任务特定预测规则

**来源：** `runs/csi_bench_unnorm/metrics.json`, `report/csi_bench_task_evolution.md`

**图表建议：**
- 图 7.1：归一化 vs 非归一化下的自适应增益对比（配对柱状图）
- 图 7.2：两种条件下的 support-size 扫描对比（两条平坦线在不同水平）

### 7.3 间隔支持实验

**假设：** 连续支持窗口（stride=1, 10ms 间隔）时间冗余过高？增加间隔（spacing=10, 100ms 间隔）后是否改善自适应？

**配置：** `configs/csi_bench_strided.yaml` — 多 anchor + 非归一化 + `support_spacing=10`

**结果（100ms）：**

| 方法 | MSE | NMSE |
|---|---|---|
| MAML zero-shot | 0.370 | 0.126 |
| MAML adapted（10-step, s=20） | 0.334 | 0.114 |
| 自适应增益 | 9.6% | |

**对比：**

| 条件 | Zero-shot MSE | Best adapted MSE | 自适应增益 |
|---|---|---|---|
| 多 anchor（归一化） | 0.429 | 0.417 | 2.7% |
| 多 anchor（非归一化） | 0.398 | 0.358 | 10.0% |
| + 间隔（sp=10） | 0.370 | 0.334 | 9.6% |

**结论：** 间隔支持改善绝对 MSE，但不改变自适应行为。增益仍由步数驱动，非数据量驱动。

**来源：** `runs/csi_bench_strided/metrics.json`

### 7.4 所有条件下 support-size 平坦性总结

**10 步自适应的 NMSE 变化（s=1→20）：**

| 条件 | s=1 | s=5 | s=10 | s=20 | Δ(s=1→20) |
|---|---|---|---|---|---|
| 固定前缀 | 0.593 | — | 0.593 | 0.593 | ~0.000 |
| 多 anchor（归一化） | 0.2310 | 0.2303 | 0.2300 | 0.2299 | 0.0011 |
| 多 anchor（非归一化） | 0.1233 | 0.1231 | 0.1226 | 0.1220 | 0.0013 |
| + 间隔（sp=10） | 0.1150 | 0.1145 | 0.1141 | 0.1139 | 0.0011 |

**结论：support-size 敏感性在所有条件下都接近零。**

**图表建议：**
- 图 7.3：四种条件的 support-size 扫描曲线叠加（四条平坦线）

### 7.5 自适应未激活的根本原因

**当前设置下的 CSI 幅度预测在本质上在 trace 和环境之间是平稳的：**

1. **Trace 内：** p(y|x) 在时间上稳定——support 和 query 具有几乎相同的分布
2. **跨 trace：** p(y|x) 几乎不变——A/B/C 统计上非常相似
3. **预测映射：** x→y 可以通过一个共享函数很好地近似

**在这种条件下：**
- 共享预测器（监督学习）直接解决问题
- MAML 学到的是相同的共享预测器作为初始化（zero-shot 很强）
- 内循环只能通过拟合 trace 特定幅度尺度来改善（增益小、步数驱动）
- Support 尺寸无关：1 个样本已经捕捉到 trace 的尺度信息

**结论：这是一个任务设计层面的限制，不是 MAML 实现或优化的问题。**

---

## 8. Phase 5：收尾与综合

### 8.1 最终发现总结

**MAML NMSE（100ms）的演进路径：**

| 阶段 | 实验 | MAML NMSE | 监督 NMSE | Gap |
|---|---:|---:|---:|---:|
| 1 | 固定前缀（1000 steps, mb=2） | 0.593 | 0.101 | 6.0× |
| 2a | 预算 B（5000 steps, mb=4） | 0.568 | 0.098 | 5.8× |
| 2b | 步数匹配（5-step adaptation） | 0.587 | 0.098 | 5.9× |
| 2c | 二阶 MAML | 0.554 | 0.098 | 5.7× |
| 3 | **多 anchor + 动态选择** | **0.233** | 0.100 | **2.3×** |
| 4a | 多 anchor + 零样本基线 | 0.236 | 0.100 | — |
| 4b | 非归一化 | 0.122 | 0.045 | 3.0× |
| 4c | 间隔支持（sp=10） | 0.114 | 0.039 | 3.2× |

**五个关键教训：**

1. **Task construction >> 训练预算**（多 anchor 改善 2.5×，预算改善 < 20%）
2. 评估公平性和梯度近似是次要因素，不影响最终结论
3. 归一化抑制 trace 特定校准信号（非归一化后自适应增益 2.7%→10%）
4. **Support 尺寸在所有条件下均平坦**——支持样本不携带任务信息
5. **监督学习始终优于 MAML**——共享预测器在此设置中已经足够

### 8.2 假设检验矩阵

| 假设 | 验证结果 | 最终状态 |
|---|---|---|
| "预算不足" | 有帮助但回报递减 | 部分成立，非瓶颈 |
| "评估不公平" | 步数匹配后差距不变 | 不成立 |
| "一阶近似太弱" | 二阶改善仅 1.4% | 可忽略 |
| "任务多样性不足" | 多 anchor 改善 2.5× | **确认瓶颈** |
| "自适应未激活" | 仅 2.7%-10% 自适应增益 | **确认根本原因** |
| "CSI 跨环境平稳" | Support 平坦，共享预测器强 | **确认根本原因** |

### 8.3 最终结论陈述

> 在 CSI-Bench MotionSourceRecognition 子集上预测 CSI 幅度时，MAML 的主要表现并非源自快速少样本自适应，而是源自学习一个强大的共享初始化。监督预训练（环境 A+B 上）已经充分泛化到环境 C（NMSE 0.07-0.11），而 MAML 即使经过最佳 task 构造和超参优化，也只能达到 NMSE ~0.12-0.23。
>
> 近 97% 的 MAML 性能来自零样本评估；support-driven 的自适应仅贡献 2.7%（归一化）到 10%（非归一化）的 MSE 改善。Support 尺寸在所有条件下均无关紧要（NMSE 变化 < 0.002）。
>
> 根本原因：当前 CSI-Bench 子集中的 CSI 幅度预测在 trace 和环境间本质上是平稳的——预测映射 x→y 由一个共享函数很好地近似，不同环境间的差异不足以让 few-shot adaptation 产生显著效果。MAML 的"快速自适应"范式在此任务中从未被真正激活。
>
> 重要发现：这不是 MAML 实现上的失败。多 anchor task 构造修复后，MAML 学到了一个良好的初始化（NMSE=0.233, Pearson~0.90），与监督学习形成可比较的竞争。但它以 meta-learning 论文中假设的方式——通过 support-driven 快速适应——来改善预测。

### 8.4 Presentation 结构建议（15 分钟）

| 幻灯片 | 内容 | 对应本章节 | 关键数据 |
|---|---|---|---|
| 1-3 | 问题与设定 | Ch.2 | 任务定义、环境划分 |
| 4-5 | 持久性基线 | §3.1 | NMSE 0.015→0.934 |
| 6 | 监督表现良好 | §3.2-3.3 | NMSE 0.07-0.11 跨视野稳定 |
| 7 | 初始差距 | Ch.4 | MAML 落后 5-6× |
| 8 | 排除三个假设 | Ch.5 | 预算/评估/梯度均非瓶颈 |
| 9 | 任务构造突破 | §6.1 | **NMSE 0.593→0.233（2.5×）** |
| 10 | 自适应缺失 | §6.2 | 97% 来自初始化 |
| 11 | 平坦 support-size | §7.4 | 所有条件下 Δ<0.002 |
| 12 | 根本原因 | §7.5 | CSI 本质平稳 |
| 13 | 结论 | §8.3 | 共享预测器已足够 |

**主张的关键对比图：**
- 视野退化曲线（四种方法叠加）
- 任务构造前后对比（瀑布图）
- 零样本 vs 自适应（差距可忽略）
- Support-size 平坦性（四条平坦线叠加）
- 假设检验状态（红绿灯表）

---

## 9. 文件与图表索引

### 9.1 配置文件索引

| 实验 | 配置文件 | 输出目录 |
|---|---|---|
| 100ms 验证 | `configs/csi_bench_100ms.yaml` | `runs/csi_bench_100ms/` |
| 多视野基线 | `configs/csi_bench_multihorizon.yaml` | `runs/csi_bench_subset/` |
| 预算缩放 | `configs/csi_bench_maml_budget.yaml` | `runs/csi_bench_maml_budget/` |
| 深度预算 | `configs/csi_bench_maml_deep.yaml` | `runs/csi_bench_maml_deep/` |
| 少样本扫描 | `configs/csi_bench_fewshot.yaml` | `runs/csi_bench_fewshot/` |
| 公平评估 | `configs/csi_bench_fair_eval.yaml` | `runs/csi_bench_fair_eval/` |
| 二阶 MAML | `configs/csi_bench_second_order.yaml` | `runs/csi_bench_second_order/` |
| **多 anchor** | `configs/csi_bench_multianchor.yaml` | `runs/csi_bench_multianchor/` |
| 多 anchor 扫描 | `configs/csi_bench_multianchor_sweep.yaml` | `runs/csi_bench_multianchor_sweep/` |
| **非归一化** | `configs/csi_bench_unnorm.yaml` | `runs/csi_bench_unnorm/` |
| 间隔支持 | `configs/csi_bench_strided.yaml` | `runs/csi_bench_strided/` |
| 合成烟雾 | `configs/synthetic_smoke.yaml` | `runs/synthetic_smoke/` |
| 合成 toy MAML | `configs/synthetic_toy_maml.yaml` | `runs/synthetic_toy_maml/` |

### 9.2 报告索引

| 报告 | 路径 | 内容 |
|---|---|---|
| 持久性基线 | `report/csi_bench_persistence_baseline.md` | 视野扫描 10-500ms |
| 100ms 实验 | `report/csi_bench_100ms_experiment.md` | 初始流水线验证 |
| 多视野结果 | `report/csi_bench_multihorizon_results.md` | 完整基准测试 |
| MAML 分析 | `report/csi_bench_maml_analysis.md` | 瓶颈与定量对比 |
| 验证报告 | `report/csi_bench_validation_report.md` | 步数匹配 + 二阶结果 |
| **多 anchor 实验** | `report/csi_bench_multianchor_experiment.md` | 任务构造突破 |
| 自适应扫描 | `report/csi_bench_adaptation_sweep.md` | 步数与 support 扫描 |
| **任务演进** | `report/csi_bench_task_evolution.md` | 全面对比总结 |
| 少样本总结 | `report/csi_bench_fewshot_adaptation_summary.md` | 收尾分析 |
| Issue：DCR | `docs/phase1/issues/dcr-csi-bench-maml-optimization.md` | 设计评审与路径 |
| Issue：任务有效性 | `docs/phase1/issues/csi-bench-task-validity.md` | 任务设计分析 |

### 9.3 关键图表位置

| 图表 | 内容 | 位置 |
|---|---|---|
| 视野退化曲线 | NMSE vs 视野，四种方法 | `runs/csi_bench_subset/figures/horizon_degradation.png` |
| 查询误差曲线 | 逐 query 绝对误差 | `runs/csi_bench_subset/figures/query_error_curve.png` |
| 多 anchor 退化 | 多 anchor 版本 | `runs/csi_bench_multianchor/figures/horizon_degradation.png` |
| 非归一化退化 | 非归一化版本 | `runs/csi_bench_unnorm/figures/horizon_degradation.png` |
| stried 退化 | 间隔支持版本 | `runs/csi_bench_strided/figures/horizon_degradation.png` |

### 9.4 源代码索引

| 文件 | 功能 |
|---|---|
| `src/models/predictors.py` | GRU 预测器定义 |
| `src/models/maml.py` | MAML 元训练循环 |
| `src/cli/train_maml.py` | MAML 训练入口 + `_tasks()` 函数 |
| `src/cli/evaluate.py` | 评估流程（含零样本基线、步数扫描） |
| `src/config/schema.py` | 默认配置与派生参数 |
| `src/data/normalization.py` | Z-score 归一化 |
| `src/data/windows.py` | CSI 窗口生成 |
| `src/evaluation/metrics.py` | NMSE, MAE, Pearson |
| `src/evaluation/task_diagnostics.py` | 任务有效性诊断门 |

---

## 10. 未来方向

### 10.1 此研究的局限性

- 仅限单一数据集（CSI-Bench MotionSourceRecognition）
- 仅限单一模型（GRU, hidden_size=64）
- 仅限幅度预测（无相位、无波束空间、无决策级任务）
- 环境为同一建筑内不同房间，非跨域（跨建筑、跨频段）

### 10.2 MAML 在何时会真正有用？

1. **跨域信道动态**——不同建筑、布局、硬件、载频、天线布置、移动模式
2. **事件条件预测**——以阻塞、人类穿越、进入/离开等事件为中心的任务
3. **决策级目标**——速率/MCS/outage/reliability 等局部校准改变决策边界的指标
4. **受控合成任务族**——每个任务有已知隐参数（多普勒尺度、阻塞持续时长等）
5. **低容量/约束自适应机制**——共享模型无法同时拟合所有任务族时

### 10.3 推荐后续实验

1. 构建受控合成任务族，验证 MAML 在存在真实 adaptation 需求时能否工作
2. 探索以决策为目标的 CSI 任务（速率选择、阻塞预测）
3. 使用跨建筑/跨频段分割的更强领域迁移
4. 评估模型容量增加时 MAML 是否变得更有价值

---

> 本文档是 Phase 1 实验的完整回顾和索引。
> 所有数值应交叉核对原始 `metrics.json` 和 `main_table.csv` 文件。
> 标记为"图表建议"的内容为尚未生成的建议图表，其余图表可在对应 `runs/` 目录的 `figures/` 下找到。

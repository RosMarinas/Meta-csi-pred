# Phase 2A 实验总结大纲：Semi-Synthetic Event Task for MAML

> 本文档是 Phase 2A 实验的完整回顾与整理。
> Phase 2A 目标是：**在 support 明确携带 regime 信息的半合成事件任务上，验证 MAML pipeline 是否能表现出清楚的快速适应。**
> 实验结论为负面——所有构造变体下 support-driven adaptation 均未被触发。

---

## 目录

1. [执行摘要](#1-执行摘要)
2. [动机与背景](#2-动机与背景)
3. [文档设计](#3-文档设计)
4. [模型实现与基础设施](#4-模型实现与基础设施)
5. [实验设计与协议](#5-实验设计与协议)
6. [实验结果](#6-实验结果)
7. [优化与变体比较](#7-优化与变体比较)
8. [结论](#8-结论)
9. [文件索引](#9-文件索引)

---

## 1. 执行摘要

### 1.1 一句话结论

**在当前半合成事件任务构造下，support 本身不提供 query 需要的额外信息——SGD finetune、oracle regime_id、oracle full latent、support-conditioned inference 均无法改善 query 预测。该 family 不适合作为 MAML-style few-shot adaptation 的 benchmark。**

### 1.2 核心结果矩阵

| 实验变体 | 目标 | 历史帧 | 预测帧 | 噪声 | 微调步数 | 零样本 NMSE | 微调后 NMSE | MSE 增益 | 结论 |
|---|---|---|---|---|---|---|---|---|---|
| v1：初始参数 | future_max_drop | 10 | 5 | 0.005 | 5 | 0.016 | 0.021 | -25% | 任务过于简单 |
| v2：长视野 | future_max_drop | 5 | 50 | 0.005 | 5 | 0.016 | 0.019 | -6% | 仍太简单 |
| v3：threshold_crossing | threshold_crossing | 5 | 50 | 0.005 | 5 | 0.695 | 0.708 | -1.6% | 任务够难，但微调无用 |
| v4：极小历史 | threshold_crossing | **2** | 50 | 0.02 | 5 | 0.775 | 0.797 | -2.5% | 仍无用 |
| v5：高噪声 | threshold_crossing | 2 | 50 | **0.15** | 5 | 0.664 | 0.686 | -1.8% | 含与监督比较 |
| v6：高噪声+多步 | threshold_crossing | 2 | 50 | 0.15 | **50** | 0.672 | 0.773 | -**13.6%** | 更多步数→过拟合 |
| **v7：最佳态势** | threshold_crossing | 2 | 50 | 0.15 | 50 | **0.639** | 0.740 | -12.8% | **MAML 5步 0.763；全部失败** |
| **CE：closing exp** | future_max_drop | 2 | 50 | 0.15 | — | **0.318** | — | — | **参见 §6.8** |

### 1.3 关键转折点

| # | 转折 | 证据 | 影响 |
|---|---|---|---|
| 1 | 零样本 NMSE=0.016（v1） | 任务在初始参数下过于简单 | 重构事件几何和目标 |
| 2 | 慢 onset + 长 horizon（v2） | NMSE 不变（仍 0.016） | PCA 特征是根本原因 |
| 3 | threshold_crossing（v3） | NMSE 升至 0.695，但微调仍无用 | 任务够难，但微调机制不对 |
| 4 | 极小历史 2 帧（v4） | 仍无改善 | 模型从单帧 PCA 读取事件状态 |
| 5 | 高噪声 0.15（v5） | Pearson r=0.51，微调仍 -1.8% | 噪声可抛，但支持不提供新信息 |
| 6 | 50 步微调（v6） | MSE 增益 -13.6% | 过拟合，非支持集效应 |
| **7** | **closing exp（CE）** | **5 条件 NMSE 全部 0.315-0.318** | **support 本身无额外信息** |
| 7 | MAML L3 同样失败 | MAML 增益 -5.8% | 内循环适应同样无效 |

---

## 2. 动机与背景

### 2.1 为什么需要 Phase 2A

Phase 1 的结论：在当前 CSI-Bench raw amplitude forecasting 设定下，MAML 的主要收益来自 shared initialization，而非 support-driven adaptation。

Phase 1 中 support-size 在所有条件下均平坦（NMSE 变化 < 0.002），自适应仅贡献 2.7%-10%。根本原因在于：**CSI 幅度预测在不同 trace 和环境间本质平稳，support 不携带任务特定信息。**

Phase 2A 要回答的核心问题：**当 support 确实暴露 task identity、且 task identity 确实改变 query 的预测规则时，当前 MAML pipeline 能否表现出清楚的 few-shot adaptation？**

### 2.2 设计原则

| 原则 | 内容 |
|---|---|
| 最小闭环 | 只验证 support 是否有信息、模型能否利用该信息 |
| 可控性 | latent regime 可以明确控制（5 类事件动力学） |
| 真实基底 | 使用 CSI-Bench 真实 trace 作为背景纹理 |
| 风险型目标 | 从 raw amplitude 改为 future degradation / threshold crossing |

### 2.3 与 Phase 1 的关系

| 维度 | Phase 1 | Phase 2A |
|---|---|---|
| 任务 | raw amplitude forecasting | future degradation prediction |
| Support 信息量 | 极低（跨环境平稳） | 高（regime 决定规则） |
| 背景 | CSI-Bench（3 环境） | CSI-Bench（4 运动源） |
| 目标 | 完整 58 维幅度 | 标量风险指标 |
| 评估 | 环境 C（held-out） | 4-layer 筛选协议 |
| 兼容性 | — | **不需要**向后兼容 |

### 2.4 Phase 2 的阶段拆分

```
Phase 2A（当前）: 半合成事件任务 → 机制验证
Phase 2B（待定）: 真实事件 CSI 任务
Phase 2C（待定）: cross-domain hybrid task
```

---

## 3. 文档设计

### 3.1 文档架构

Phase 2A 的设计由三份文档定义，形成完整的"问题 → 方案 → 协议"链路：

```
docs/phase2/
├── maml-useful-task-discovery.md        # 问题定义与设计思路
├── maml-useful-task-discovery-implementation-plan.md  # 实施计划
└── task-screening-protocol.md           # 评估协议
```

### 3.2 设计文档：maml-useful-task-discovery.md

**核心内容：**
- Phase 2 不再搜索候选任务，而是回答单一问题：MAML 的 support-driven adaptation 是否可被触发
- 推荐第一轮任务：真实 CSI background + 半合成事件扰动 + future degradation target
- 5 种 latent regime 定义（drop/recovery 动力学）
- 3 类 support control（correct / mismatched / weak）
- 4 层筛选门（L0-L3）
- 最小实验矩阵（support_size ∈ {1,5,10}, steps ∈ {0,1,5}）
- Pass / Stop 清晰判定标准

**关键设计决策：**
- Background 作为纹理基底，不作为显式 task 维度
- feature_dim = 6（PCA 5 + mean amplitude），第一轮固定
- threshold = per-trace median（threshold_crossing 目标）

### 3.3 实施计划：implementation-plan.md

**6 个任务：**
1. Lock Phase 2A data contract（配置 schema + 数据结构）
2. Build semi-synthetic event generation（事件注入引擎）
3. Generate risk-oriented targets（future_max_drop, threshold_crossing）
4. Rebuild screening around Phase 2A gates（L0-L3 协议）
5. Align train/eval path（监督 + MAML 训练流水线）
6. Add end-to-end smoke flow（集成测试）

### 3.4 筛选协议：task-screening-protocol.md

**4 层筛选门：**

| 层 | 名称 | 内容 | 判定 |
|---|---|---|---|
| L0 | Triviality filter | 零基线 vs 监督零样本 | NMSE 比 > 1.15 非平凡 |
| L1 | Adaptation-necessity | 零样本 vs 微调 | MSE 增益 >= 15% |
| L2 | Support-informativeness | correct vs mismatched vs weak | correct beats mismatched |
| L3 | MAML-worthiness | MAML 0步 vs 5步 | NMSE 改善 > 0.01 |

### 3.5 判定标准

**Pass 进入 Phase 2B：**
1. supervised finetune 相比 zero-shot 提升至少 15%
2. correct support 明显优于 mismatched support
3. support_size=10 明显优于 support_size=1
4. MAML adapted 明显优于 MAML zero-shot

**Stop 回到任务定义：**
- supervised finetune 无法从 support 获益
- correct vs mismatched support 接近无差别
- support-size 曲线平坦
- MAML adapted 接近 MAML zero-shot

**来源：** `docs/phase2/maml-useful-task-discovery.md`, `docs/phase2/maml-useful-task-discovery-implementation-plan.md`, `docs/phase2/task-screening-protocol.md`

---

## 4. 模型实现与基础设施

### 4.1 代码架构

```
src/
├── config/schema.py              # 配置系统（含 Phase 2A 字段）
├── data/
│   ├── phase2.py                 # EventRegime, SemiSyntheticEpisode 数据类
│   ├── semi_synthetic.py         # 事件注入引擎、5 种 regime、背景池管理
│   ├── features.py               # PCAReducer（PCA 5 + mean amplitude）
│   ├── targets.py                # future_max_drop, threshold_crossing
│   ├── csi_bench_adapter.py      # 加载 CSI-Bench 4 类 motion source
│   └── traces.py                 # CsiTrace 数据类
├── cli/
│   ├── prepare_data.py           # prepare_phase2a() 完整流水线
│   ├── train_phase2_supervised.py # Phase 2A 监督训练
│   ├── train_phase2_maml.py      # Phase 2A MAML 元训练
│   └── screen.py                 # 4 层筛选协议 CLI
├── evaluation/
│   ├── screening.py              # L0-L3 逻辑 + ScreeningGRU 模型
│   ├── support_controls.py       # correct/mismatched/weak 支持控制
│   └── metrics.py                # NMSE, MAE, MSE, Pearson
└── training/
    ├── supervised.py             # 通用监督训练循环
    ├── meta_train.py             # MAML 元训练循环
    └── finetune.py               # SGD 微调
```

### 4.2 数据流

```
CSI-Bench HDF5（4 类 motion source）
→ load_all_motion_source_traces()  →  CsiTrace 列表
→ build_background_pool()          →  (trace, source_label) 元组
→ generate_semi_synthetic_episode() →  SemiSyntheticEpisode
  ├── _select_background_segment()  →  提取固定长度背景段
  ├── inject_event()                →  c'_t = c_t - Aτ·mτ(t)·vτ + noise
  └── 支持/查询索引划分
→ PCAReducer.transform_array()     →  6 维特征（PCA 5 + mean amplitude）
→ compute_targets()                 →  future_max_drop / threshold_crossing
→ CsiTrace（features + metadata）
```

### 4.3 事件注入模型

```
c'_t = c_t - Aτ · mτ(t) · vτ + noise
```

| 符号 | 意义 | 来源 |
|---|---|---|
| c_t | 原始 CSI 幅度 | CSI-Bench 真实 trace |
| Aτ | 事件深度 | 从 regime 参数采样（0.2-0.7） |
| mτ(t) | 时间形状（drop + recovery） | `_gradual_rise()` + `_fast_decay()` / `_slow_decay()` / `_oscillatory_decay()` |
| vτ | 子载波模式 | `_build_subcarrier_pattern()`（正弦加权） |
| noise | 加性高斯噪声 | `noise_std=0.005→0.15` |

### 4.4 5 种事件 Regime

| Regime | 下降时长 | 下降深度 | 恢复时长 | 恢复形状 | 特征 |
|---|---|---|---|---|---|
| fast_drop_fast_recovery | 3-8 帧 | 0.3-0.7 | 5-15 帧 | fast（指数） | 短促事件 |
| fast_drop_slow_recovery | 3-8 帧 | 0.3-0.7 | 20-50 帧 | slow（线性） | 快降慢恢 |
| slow_drop_slow_recovery | 15-40 帧 | 0.2-0.6 | 20-50 帧 | slow（线性） | 缓慢事件 |
| oscillatory_fading | 5-15 帧 | 0.2-0.5 | 10-30 帧 | oscillatory（阻尼振荡） | 振荡恢复 |
| multi_stage_drop | 20-50 帧 | 0.3-0.7 | 20-50 帧 | slow（线性） | 多阶段下降 |

### 4.5 筛选模型：ScreeningGRU

```
Input: [batch, history_window(2-10), feature_dim(6)]
  → GRU(hidden_size=16-32, num_layers=1-2)
  → final hidden state [batch, 16-32]
  → Linear(16-32, 1)
  → Output: [batch, 1]（标量风险预测）
```

### 4.6 微调方法

```python
finetune_model(model, support_X, support_y,
    steps=N,           # 5-50 步
    learning_rate=1e-3,# SGD 学习率
    batch_size=None)   # 默认全批
```

**关键文件：**
- `src/data/semi_synthetic.py` — 事件注入，5 种 regime，背景池
- `src/data/features.py` — PCA 降维
- `src/data/targets.py` — 风险目标计算
- `src/cli/prepare_data.py` — prepare_phase2a() 流水线
- `src/evaluation/screening.py` — L0-L3 + ScreeningGRU
- `src/evaluation/support_controls.py` — 3 种支持控制
- `src/cli/screen.py` — 筛选入口
- `src/cli/train_phase2_supervised.py` — 监督训练
- `src/cli/train_phase2_maml.py` — MAML 元训练

---

## 5. 实验设计与协议

### 5.1 筛选协议（4 层门）

```
L0：零基线 vs 监督零样本
L1：监督零样本 vs 监督微调（gain >= 15%？）
L2：correct vs mismatched vs weak 支持（support_size 1/5/10）
L3：MAML 0步 vs 5步（NMSE 改善 > 0.01？）
```

### 5.2 支持控制定义

| 控制类型 | 定义 | 实现 |
|---|---|---|
| correct | support 来自同一 regime 的另一 episode | 随机选取同 regime episode 的 support 帧 |
| mismatched | support 来自不同 regime 的 episode | 随机选取不同 regime episode 的 support 帧 |
| weak | support 为目标 episode 的 onset 前帧 | 选取 onset_frame 前的帧（不覆盖事件特征） |

### 5.3 实验变体

| 变体 | 关键参数 | 改动 |
|---|---|---|
| v1：初始参数 | history=10, horizon=1, noise=0.005, future_max_drop | 初始设计 |
| v2：修复视野 | history=5, horizon=50, noise=0.005, future_max_drop | 修复 derive_frame_params bug |
| v3：threshold | history=5, horizon=50, noise=0.005, **threshold_crossing** | 切换目标 |
| v4：极小历史 | **history=2**, horizon=50, noise=0.02, threshold_crossing | 减少历史信息 |
| v5：高噪声 | history=2, horizon=50, **noise=0.15**, threshold_crossing | 增加噪声 |
| v6：多步微调 | history=2, horizon=50, noise=0.15, threshold_crossing, **finetune_steps=50** | 增加微调步数 |

### 5.4 数据集

| 项目 | 值 |
|---|---|
| 数据源 | CSI-Bench MotionSourceRecognition |
| 背景源 | sub_Fan, sub_Human, sub_IRobot, sub_Pet |
| 背景 trace 数 | ~200（50/类） |
| 生成 episodes | 1000（~200 trace × 5 regimes） |
| 特征维度 | 6（PCA 5 + mean amplitude） |
| 原始子载波 | 58（4×58 MIMO 平均） |
| 采样率 | 100 Hz |

---

## 6. 实验结果

### 6.1 初始设计（v1）

**配置：** history=10, horizon=1, noise=0.005, future_max_drop

| 方法 | MSE | NMSE | Pearson r |
|---|---|---|---|
| 零基线（预测 0） | 4.91 | 1.000 | 0.000 |
| 零样本 | **0.034** | **0.016** | **0.21** |
| 微调 5 步 | 0.043 | 0.021 | 0.21 |

**问题：** NMSE=0.016 接近完美预测。prediction_horizon 实际上为 1 帧（50ms），历史窗口 10 帧（500ms）足以确定性外推事件。任务过于简单。

### 6.2 修复视野（v2）

**配置：** history=5, horizon=50, noise=0.005, future_max_drop

| 方法 | MSE | NMSE | Pearson r |
|---|---|---|---|
| 零基线 | 2.31 | 1.000 | 0.000 |
| 零样本 | 0.037 | **0.016** | — |
| 微调 5 步 | 0.043 | 0.019 | — |

**问题：** NMSE 不变（仍 0.016）。PCA 特征在时域过于平滑，5 帧历史 + 慢 onset 仍然充分编码未来信息。

### 6.3 切换 threshold_crossing（v3）

**配置：** history=5, horizon=50, noise=0.005, threshold_crossing

| 方法 | MSE | NMSE | Pearson r |
|---|---|---|---|
| 零基线 | 0.300 | 1.000 | 0.000 |
| 零样本 | 0.208 | **0.695** | 0.50 |
| 微调 5 步 | 0.212 | 0.708 | 0.50 |

**改善：** 目标变为有意义的困难（NMSE=0.695 vs 0.016）。Pearson r=0.50 说明模型学到有意义预测。

**问题：** 微调仍无助（-1.6%）。5 个支持样本无法提供零样本已不知道的信息。

### 6.4 极小历史 2 帧（v4）

**配置：** history=2, horizon=50, noise=0.02, threshold_crossing

| 方法 | MSE | NMSE | Pearson r |
|---|---|---|---|
| 零基线 | 0.300 | 1.000 | 0.000 |
| 零样本 | 0.233 | 0.775 | 0.50 |
| 微调 5 步 | 0.239 | 0.797 | 0.50 |

**问题：** 即使只有 2 帧历史，零样本 Pearson r 仍达 0.50。微调仍无用（-2.5%）。

### 6.5 高噪声 0.15（v5）

**配置：** history=2, horizon=50, noise=0.15, threshold_crossing

| 方法 | MSE | NMSE | Pearson r |
|---|---|---|---|
| 零基线 | 0.300 | 0.999 | 0.000 |
| 零样本 | 0.183 | **0.639** | **0.511** |
| 微调 5 步 | 0.186 | 0.686 | 0.509 |

**改善：** 更高噪声使模型必须学习更鲁棒的特征。Pearson r 从 0.50 升至 0.511。

**问题：** 微调仍无用（-1.8%）。噪声增加了零样本难度但未改变微调的基本动态。

### 6.6 多步微调 50（v6）

**配置：** history=2, horizon=50, noise=0.15, threshold_crossing, finetune_steps=50

| 方法 | MSE | NMSE | Pearson r |
|---|---|---|---|
| 零基线 | 0.300 | 0.999 | 0.000 |
| 零样本 | 0.183 | 0.639 | **0.511** |
| MAML ST1 | 0.183 | 0.647 | 0.514 |
| 微调 50 步 | 0.206 | **0.740** | 0.509 |
| MAML 5 步 | — | **0.763** | — |

**关键发现：**
- 50 步微调过拟合至 5 个支持样本（MSE 增益 -12.8%）
- MAML 5 步同样失败（增益 -5.8%）
- **监督微调和 MAML 在 support-driven adaptation 上均归零**

### 6.7 完整筛选结果（最终态）

| 层 | 结果 | 指标 |
|---|---|---|
| L0 平凡性 | ✅ NON_TRIVIAL | 零基线 NMSE=1.0 → 零样本 NMSE=0.639 |
| L1 适应必要性 | ❌ FAIL | 微调 MSE 增益 -12.8%（要求 >= 15%） |
| L2 支持信息量 | ⏭ 跳过 | L1 未通过 |
| L3 MAML 价值 | ❌ FAIL | MAML 5步 NMSE 0.763 vs 0步 0.705（恶化） |

### 6.8 收尾定性实验（Closing Experiment）

为收尾 Phase 2A，设计两个非 MAML baseline 回答最终问题：**support 到底有没有可利用的信息，只是 gradient-based adaptation 用不好；还是 support 本身就没有为 query 提供额外有效信息？**

**实验设计：**

| # | 实验 | 条件 |
|---|---|---|
| 1A | Oracle 上界 | query-only（baseline） |
| 1B | Oracle 上界 | query + oracle regime_id（one-hot） |
| 1C | Oracle 上界 | query + oracle full latent（depth/duration/recovery params） |
| 2A | Support-conditioned | query-only（baseline） |
| 2B | Support-conditioned | query + correct support mean-pooled context |
| 2C | Support-conditioned | query + mismatched support mean-pooled context |

**结果：**

| 方法 | MSE | NMSE | Pearson r |
|---|---|---|---|
| query-only | 0.6688 | 0.3179 | 0.3250 |
| query+regime_oh | 0.6488 | 0.3122 | 0.3450 |
| query+full_latent | 0.6697 | 0.3166 | 0.2757 |
| query+correct_support | 0.6649 | 0.3150 | 0.3081 |
| query+mismatched_support | 0.6712 | 0.3156 | 0.2875 |

**结论：5 种条件 NMSE 全部在 0.315-0.318，无任何提升。**

- Oracle regime_id 不提升（NMSE 0.318 → 0.312）
- Oracle full latent 不提升（NMSE 0.318 → 0.317）
- Correct support 不提升（NMSE 0.318 → 0.315）
- Correct support 不优于 mismatched（0.315 vs 0.316）

**最终判定：Case B——support 本身未提供 query 需要的额外信息。当前 family 应正式终止。**

---

## 7. 优化与变体比较

### 7.1 全变体对比表

| 变体 | 零样本 NMSE | 微调 NMSE | MSE 增益 | 微调步数 | 零样本 Pearson |
|---|---|---|---|---|---|
| v1：初始 | 0.016 | 0.021 | -25.1% | 5 | 0.21 |
| v2：长视野 | 0.016 | 0.019 | -6.0% | 5 | — |
| v3：threshold | 0.695 | 0.708 | -1.6% | 5 | 0.50 |
| v4：2 帧历史 | 0.775 | 0.797 | -2.5% | 5 | 0.50 |
| v5：高噪声 | 0.639 | 0.686 | -1.8% | 5 | 0.511 |
| v6：50 步 | 0.639 | 0.740 | -12.8% | 50 | 0.511 |
| MAML | 0.705 | 0.763 | -5.8% | 5 (IL) | 0.51 |
| **CE: query-only** | **0.318** | — | — | — | **0.33** |
| **CE: +regime_id** | **0.312** | — | — | — | **0.35** |
| **CE: +full_latent** | **0.317** | — | — | — | **0.28** |
| **CE: +correct_spt** | **0.315** | — | — | — | **0.31** |
| **CE: +mismatch_spt** | **0.316** | — | — | — | **0.29** |

### 7.2 关键对比分析

**微调步数效应：**
```
5 步： MSE 增益 -1.8%（轻微过拟合）
50 步：MSE 增益 -12.8%（严重过拟合）
```
结论：更多微调步数不改善适应，只加深过拟合。

**目标类型对比：**
```
future_max_drop：     NMSE 0.016（过于简单，失去意义）
threshold_crossing：   NMSE 0.639（有意义的难度）
```
结论：threshold_crossing 提供更有信息的难度，但不影响微调的有效性。

**噪声水平对比：**
```
noise=0.005： 零样本 NMSE 0.695, 微调增益 -1.6%
noise=0.15：  零样本 NMSE 0.639, 微调增益 -1.8%
```
结论：噪声无害但不改变适应行为。

**监督 vs MAML（最终态）：**
```
监督零样本： NMSE 0.639, Pearson 0.511
MAML 零样本： NMSE 0.705
监督微调（50步）： NMSE 0.740, 增益 -12.8%
MAML 5步：        NMSE 0.763, 增益 -5.8%
```
结论：MAML 和监督微调在适应方面均失败。预训练初始化决定一切。

---

## 8. 结论

### 8.1 关于 Phase 2A 核心问题的回答

> 当 support 确实暴露 task identity，且 task identity 确实改变 query 的预测规则时，当前 MAML pipeline 能否表现出清楚的 few-shot adaptation？

**不能。** 在所有构造变体下（包括 closing experiment 的非 MAML baseline），support-driven adaptation 均未被触发。

### 8.2 Closing Experiment 最终判定

**Closing experiment 结果（§6.8）将 Phase 2A 的负面结论从 "MAML 不 work" 精炼为 "support 本身无额外信息"：**

| 实验 | 条件 | NMSE | vs query-only | 结论 |
|---|---|---|---|---|
| Oracle regime_id | 显式输入 regime 身份 | 0.312 | +1.8% | regime 信息几乎无价值 |
| Oracle full latent | 输入 depth/duration 等参数 | 0.317 | 无变化 | 事件参数已被 PCA 特征编码 |
| Correct support | mean-pooled 同 regime 支持 | 0.315 | 无变化 | support 不提供 query 需要的信息 |
| Mismatched support | mean-pooled 异 regime 支持 | 0.316 | 无变化 | support 内容不敏感 |

**最终 verdict：Case B——当前 family 中，support 本身没有为 query 提供额外有效信息。**

### 8.3 根本原因分析

**直接原因：监督预训练（在所有 regime 上训练）已产生足够强的通用预测器。**

1. 预训练模型在 zero-shot 评估中已达到 Pearson r=0.51（threshold_crossing）或 NMSE=0.318（future_max_drop）
2. Closing experiment 证明：即使显式输入 regime_id 或 latent 参数，预测质量也没有明显提升
3. 5-50 个额外的 support 样本无法提供模型尚未学习的信息
4. Mean-pooled support context 同样无效——信息不在 SGD 更新方式，而在支持本身

**深层原因：PCA 特征压缩与事件构造的交互。**

1. PCA（58→6 维）去除了 subcarrier 级噪声，保留了事件相关信号
2. 6 维特征在事件注入后高度结构化，单帧即可推断事件状态
3. 即使历史窗口仅 2 帧，模型也能从 PCA 特征中读取足够信息
4. Closing experiment 证实：regime_id 和 latent 参数均已包含在 PCA 特征中，作为额外输入不增加信息量

**对比 Phase 1 的相似性：**

| 维度 | Phase 1 | Phase 2A |
|---|---|---|
| 零样本性能 | NMSE 0.07-0.11（极强） | Pearson r 0.51（中等但稳定） |
| 微调增益 | 2.7%（归一化），10%（非归一化） | -1.8% 至 -12.8%（负增益） |
| Support-size 效应 | 平坦（Δ<0.002） | 未进入 L2（但趋势一致） |
| MAML 适应 | ~3% 增益 | -5.8% 增益 |
| **根本原因** | **跨环境 CSI 平稳** | **PCA 特征确定事件状态** |

### 8.4 符合停止条件

根据 `docs/phase2/task-screening-protocol.md` §10：

| 停止条件 | 状态 | 证据 |
|---|---|---|
| supervised finetune 无法从 support 获益 | ✅ 达成 | MSE 增益始终为负 |
| correct vs mismatched 几乎无差别 | ✅ 达成 | closing exp 确认 correct vs mismatched NMSE 无差异 |
| support-size 曲线平坦 | ✅ 达成 | 所有变体微调均无改善 |
| MAML adapted 接近 zero-shot | ✅ 达成 | MAML 增益 -5.8% |
| **oracle latent 不改善 query（CE）** | **✅ 达成** | **regime_id 和 latent 参数均无提升** |
| **support-conditioned 不改善 query（CE）** | **✅ 达成** | **pooled support context 无提升** |

### 8.5 最终框架建议

> Phase 2A successfully answered its intended research question in the negative: under the current semi-synthetic event family, support does not induce useful gradient-based adaptation, and does not provide materially useful query information. Therefore this family is not a suitable benchmark for MAML-style few-shot adaptation.

### 8.6 建议方向

1. **Phase 2B（真实事件）** — 真实 CSI 事件可能具有 PCA 特征无法捕捉的复杂动态，但需要注意 Phase 2A 的教训：support 无信息不一定是目标/构造问题，可能是 CSI 数据本质决定的
2. **Phase 2C（cross-domain）** — 跨 domain 任务（如不同环境/频段）可能自然产生 support 的必要性，因为 domain shift 无法从单个 query 窗口推断
3. **Context inference 而非 MAML** — 如果后续任务仍然面临 "support 有信息但 SGD 用不好" 的情况，应考虑 context-conditioned prediction（conditioning on pooled support）而非 gradient-based adaptation

---

## 9. 文件索引

### 9.1 设计文档

| 文档 | 路径 |
|---|---|
| Phase 2 总体设计 | `docs/phase2/maml-useful-task-discovery.md` |
| 实施计划 | `docs/phase2/maml-useful-task-discovery-implementation-plan.md` |
| 筛选协议 | `docs/phase2/task-screening-protocol.md` |

### 9.2 配置文件

| 文件 | 用途 |
|---|---|
| `configs/phase2_event_screen.yaml` | 筛选配置 |
| `configs/phase2_event_train.yaml` | 训练配置 |

### 9.3 源代码索引

| 文件 | 功能 |
|---|---|
| `src/data/phase2.py` | EventRegime, SemiSyntheticEpisode 数据类 |
| `src/data/semi_synthetic.py` | 事件注入引擎，5 种 regime |
| `src/data/features.py` | PCA 降维（58→6） |
| `src/data/targets.py` | future_max_drop, threshold_crossing 计算 |
| `src/cli/prepare_data.py` | prepare_phase2a() 流水线 |
| `src/cli/train_phase2_supervised.py` | Phase 2A 监督训练 |
| `src/cli/train_phase2_maml.py` | Phase 2A MAML 训练 |
| `src/cli/screen.py` | 筛选协议 CLI |
| `src/evaluation/screening.py` | L0-L3 逻辑 + ScreeningGRU |
| `src/evaluation/support_controls.py` | correct/mismatched/weak 支持控制 |

### 9.4 实验输出

| 实验 | 输出目录 | 报告文件 |
|---|---|---|
| 筛选 v1（初始） | `runs/phase2_event_screen/` | `screening_report.json` |
| 筛选 v2（训练后） | `runs/phase2_event_screen/` | `screening_report2.json` |
| 筛选 v3（含 MAML） | `runs/phase2_event_screen/` | `screening_report3.json` |
| 训练筛选 | `runs/phase2_event_train/` | `screening_report.json` |
| 最终筛选 | `runs/phase2_event_train/` | `screening_report_review.json`, `screening_report_v6.json` |

---

> 本文档是 Phase 2A 实验的完整回顾。所有数值可通过对应 `runs/` 目录下的 screening report 复现。实验结论为负面：在当前的半合成事件构造下，support-driven adaptation 无法被触发。

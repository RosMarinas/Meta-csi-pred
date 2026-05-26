# Phase 2A Semi-Synthetic Event Task Implementation Plan

> Goal: build the smallest executable `Phase 2A` pipeline that can answer whether the current MAML stack shows support-driven adaptation when support truly reveals event regime.

## 1. Plan Intent

本计划不再实现一个宽泛的 “task discovery platform”，而是只服务一个最小闭环：

> **真实 CSI 底座上的半合成事件任务，预测目标为 `future degradation / threshold crossing`，并用最小实验矩阵验证 support-driven adaptation。**

当前计划的成功标准不是追求最强绝对误差，而是尽快回答：

- support 是否真的有信息；
- 普通 finetune 是否能利用该信息；
- MAML 是否比 zero-shot 更像真正的快速适应。

## 2. Scope

### In scope

- 基于真实 CSI trace 构造半合成事件 episode
- 显式记录 latent regime metadata
- 生成 `future max drop` 与 `threshold crossing` 目标
- 跑最小 screening matrix
- 输出 correct / mismatched / weak support 对照结果

### Out of scope

- 第一轮直接做纯真实事件任务
- 第一轮直接做纯 cross-domain task
- 大规模参数 sweep
- 为 `Phase 1` synthetic 接口维持向后兼容

## 3. Execution Order

执行顺序固定为：

```text
定义 Phase 2A data contract
-> 构造半合成事件生成逻辑
-> 生成风险型 target
-> 跑 screening baseline
-> 再跑 MAML 最小对比
```

若在前面任一环节已经证明任务不成立，应停止后续扩展。

## 4. Target Files

预期第一轮主要涉及：

- `docs/phase2/task-screening-protocol.md`
- `configs/phase2_event_screen.yaml`
- `configs/phase2_event_train.yaml`
- `src/data/`
- `src/cli/prepare_data.py`
- `src/cli/train_supervised.py`
- `src/cli/train_maml.py`
- `src/cli/evaluate.py`
- `src/evaluation/`
- `tests/`

具体文件名可以随着现有代码结构微调，但不应偏离 `src/` 浅层布局。

## 5. Task 1: Lock The Phase 2A Data Contract

### Objective

先把 `Phase 2A` 的数据语义钉死，避免边写代码边改任务定义。

### Required contract

每个样本或 episode 至少要携带：

- background source identity（`sub_Fan` / `sub_Human` / `sub_IRobot` / `sub_Pet`）
- event regime identity
- regime parameters
- support/query split role
- physical horizon metadata
- target type

### Minimal config surface

配置层至少要能表达：

- `data.source`
- `data.background_sources`
- `data.synthetic_family`
- `data.history_context_ms`
- `data.prediction_horizon_ms`
- `data.feature_dim`（第一轮固定为 `6`）
- `data.target_type`
- `data.threshold`（第一轮固定为 per-trace median）

### Locked defaults

以下参数第一轮不暴露为可配置项，避免超参数膨胀：

- `feature_dim = 6`：PCA 前 5 维 + mean amplitude
- `threshold = per-trace median`：用于 `threshold_crossing` 目标
- background 不作为显式 task 维度

### Validation

最小验证不是训练，而是：

- 配置能被 schema 接受
- 数据准备路径能显式识别 `Phase 2A`
- target metadata 不会被旧 `Phase 1` 约定吞掉

## 6. Task 2: Build Semi-Synthetic Event Generation On Real CSI Background

### Objective

在真实 CSI background 上注入可控事件，而不是继续使用纯 toy synthetic。

### Required behavior

每个生成 episode 都应明确：

- 使用哪段真实 background（来自 `sub_Fan` / `sub_Human` / `sub_IRobot` / `sub_Pet` 之一）
- 属于哪个 `regime_id`
- 使用哪些 latent parameters
- 事件发生在哪个时间段
- 影响哪些特征维度或子载波组

### Background selection

从 `data/raw/MotionSourceRecognition` 的四类 motion source 中各取若干 trace 段作为 background pool。背景作为纹理基底，不作为显式 task 维度——task identity 由 event regime 决定。四类 source 的动力学差异（周期性 / 不规则 / 机械 / 不可预测）提供有意义的纹理多样性，避免 Phase 1 中背景高度同质导致 support 区分度不足的问题。

### First-round regime family

第一轮只需要少量 regime 类别：

- fast drop + fast recovery
- fast drop + slow recovery
- slow drop + slow recovery
- oscillatory fading
- multi-stage drop

### Validation

最小验证应直接检查：

- metadata 中是否保留 `regime_id`
- 不同 regime 是否带来可区分的 future degradation 分布
- 变化是否不只是整体 scale shift

## 7. Task 3: Generate Risk-Oriented Targets

### Objective

把 `Phase 2A` 的主目标从 raw amplitude 改成风险型目标。

### Required targets

第一轮只实现两类：

- `future_max_drop`
- `threshold_crossing`

### Required semantics

目标必须通过未来窗口定义，而不是单点预测：

```text
future_max_drop = future window 内最大衰落幅度
threshold_crossing = future_max_drop 是否超过阈值
```

### Validation

最小验证包括：

- target shape 正确
- target 与 regime 参数存在可解释关联
- trivial baseline 不会天然接近满分

## 8. Task 4: Rebuild Screening Around Phase 2A Gates

### Objective

把评估入口改成先筛任务，再决定是否训练 MAML。

### Required outputs

第一轮 screening 必须产出：

- trivial baseline vs supervised zero-shot
- supervised zero-shot vs finetune
- support-size comparison
- support control comparison
- MAML zero-shot vs adapted

### Required support controls

必须支持：

- correct support
- mismatched regime support
- weak-coupling support

### Minimal experiment matrix

固定为：

- `support_size ∈ {1, 5, 10}`
- `steps ∈ {0, 1, 5}`

### Validation

最小验证不是跑完整 benchmark，而是确认输出 artifact 已能回答：

- support 有没有信息
- 正确 support 是否优于错配 support
- MAML 是否有非微弱 adapted gain

## 9. Task 5: Align Train/Eval Path With Phase 2A

### Objective

保留可复用的训练骨架，但让训练与评估围绕 `Phase 2A` target shape 和 support controls 工作。

### Required behavior

- supervised 训练能处理新的回归或分类目标
- MAML inner loop 能在新的 target 上运行
- evaluate 能按 support control 输出对比
- support/query 划分在不同 `support_size` 下保持可比

### Validation

最小验证应覆盖：

- target shape 在 train/eval 两端一致
- support control 切换不会破坏 query 可比性
- `0/1/5` step 的 adapted 路径都可执行

## 10. Task 6: Add One End-To-End Smoke Flow

### Objective

加一条只覆盖 `Phase 2A` 的最小烟测路径。

### Required flow

```text
prepare semi-synthetic episodes
-> run screening baselines
-> run supervised finetune
-> run MAML zero-shot/adapted
-> write one compact verdict artifact
```

### Validation

该烟测不要求指标很好，但必须能稳定回答：

- trivial baseline 是否过强
- supervised finetune 是否有效
- correct support 是否优于 mismatched support
- MAML adapted 是否优于 MAML zero-shot

## 11. Pass / Fail Policy

### Pass

进入 `Phase 2B` 之前，通常应满足以下大部分条件：

1. supervised finetune 相比 zero-shot 提升至少 `15%`
2. correct support 明显优于 mismatched support
3. `support_size=10` 明显优于 `support_size=1`
4. `MAML adapted` 明显优于 `MAML zero-shot`
5. `MAML` 在少步内更快或更稳定

### Fail

若出现以下情况，应停止扩展并回到任务定义：

- trivial baseline 仍然过强
- supervised finetune 没有明确增益
- correct support 与 mismatched support 几乎无差别
- support-size 曲线平坦
- MAML adapted 没有明显提升

### Escalation

若 support controls 已设计清楚，supervised finetune 也明显有效，但 MAML 依然完全无 adaptation，则优先做实现 / protocol 审计，而不是继续换任务。

## 12. Review Checklist

在正式执行前，计划应自检以下问题：

- 是否只围绕 `Phase 2A` 单一主线
- 是否把主目标写成 `future degradation / threshold crossing`
- 是否保留 correct / mismatched / weak support 对照
- 是否把实验矩阵收窄到 `support_size={1,5,10}` 与 `steps={0,1,5}`
- 是否把通过 / 停止条件写清楚

若任一项不满足，先修计划，不进入实现。

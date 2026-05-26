# Phase 2 Task-Screening Protocol

## 1. Goal

本文档把 [maml-useful-task-discovery.md](/Users/polaris/Documents/Graduate/Course/Wireless_Communication/project/docs/phase2/maml-useful-task-discovery.md) 中的 `Phase 2A` 设计转成可执行的筛选 protocol。

当前 protocol 只服务一个问题：

> 在一个 support 明确携带 regime 信息的半合成事件任务上，当前 MAML pipeline 是否能表现出清楚的快速适应？

因此执行顺序不是：

```text
换模型 -> 训练 MAML -> 解释结果
```

而是：

```text
构造最小任务 -> 先筛 support 是否有信息 -> 再比较 supervised 与 MAML
```

## 2. Current Branch Policy

当前分支只服务 `Phase 2A`，因此：

- 不要求保留 `Phase 1` synthetic / CLI / config 的向后兼容；
- 能复用的训练与评估单元继续复用；
- 妨碍 `Phase 2A` 的旧接口可以直接删除、替换或重构；
- 当前不展开纯真实事件任务或纯 cross-domain 主线。

## 3. Required Task Inputs

每个 `Phase 2A` 候选任务在进入筛选前，至少要写清楚：

- `background trace source`
  - 来自 `data/raw/MotionSourceRecognition` 的四类 motion source（`sub_Fan` / `sub_Human` / `sub_IRobot` / `sub_Pet`）
  - background 作为纹理基底，不作为显式 task 维度
  - task identity 由 event regime 决定
  - 四类 source 之间动力学差异明显，避免背景同质
- `event regime family`
  - 哪些 latent variables 决定事件动力学
- `support definition`
  - support 如何暴露 regime identity
- `query definition`
  - query 为什么依赖对 regime 的识别
- `prediction target`
  - `future max drop` 或 `threshold crossing`
- `primary metric`
  - 回归或分类主指标
- `physical horizon`
  - `prediction_horizon_ms`
- `controls`
  - correct / mismatched / weak support
- `locked defaults`
  - `feature_dim = 6`（PCA 前 5 维 + mean amplitude）
  - `threshold = per-trace median`（用于 threshold crossing）

如果这些项里有任一项说不清楚，就不应直接启动训练。

## 4. Phase 2A Funnel

### Layer 0: triviality filter

最先检查任务是否仍然太像局部平滑预测。

回归目标至少比较：

- persistence
- supervised zero-shot

分类目标至少比较：

- majority-class baseline
- last-state baseline
- supervised zero-shot

判定：

- 若 trivial baseline 已接近 supervised zero-shot：
  - 该任务只记为 sanity check，不进入 MAML 主线。
- 若 horizon 仍主要落在相干时间内：
  - 优先调整 `prediction_horizon_ms`，而不是直接训练更复杂模型。

### Layer 1: adaptation-necessity filter

只运行：

- supervised zero-shot
- supervised finetune

目标是先证明 support 对普通监督模型也有实质价值。

回归任务：

```text
gain_sup = (MSE_zero_shot - MSE_finetuned) / MSE_zero_shot
```

分类任务可用：

```text
loss_gain = (loss_zero_shot - loss_finetuned) / loss_zero_shot
AUROC_gain = AUROC_finetuned - AUROC_zero_shot
F1_gain = F1_finetuned - F1_zero_shot
```

判定：

- 回归：
  - `gain_sup >= 15%` 才进入下一层
- 分类：
  - `loss_gain >= 15%`
  - 或 `AUROC_gain >= 0.05`
  - 或 `F1_gain >= 0.05`

若这一步不过，则直接停止，不进入 MAML。

### Layer 2: support-informativeness filter

这一层判断 support 是否真的在传递 task identity，而不只是重复邻近样本。

必须运行：

- `correct support`
- `mismatched support`
- `weak-coupling support`

并只跑最小 `support_size` 集：

```text
support_size ∈ {1, 5, 10}
```

判定重点：

- 正确 support 是否稳定优于错配 support
- `support_size=10` 是否明显优于 `support_size=1`

如果正确 support 与错配 support 差异接近零，则说明 support-query coupling 设计失败；应回到任务构造，而不是继续调参。

### Layer 3: MAML-worthiness filter

只有前两层通过，才进入 MAML 比较。

只跑最小 `adaptation_steps` 集：

```text
steps ∈ {0, 1, 5}
```

这一层回答四件事：

1. `MAML adapted` 是否明显优于 `MAML zero-shot`
2. `MAML 1-step` 是否接近普通 few-step finetune
3. `MAML` 是否比普通 finetune 更快或更稳定
4. 收益是否来自真实 adaptation，而不是 shared initialization

## 5. Support Construction Rules

### 5.1 Required structure

`Phase 2A` 中 support 必须承担 regime identification 的角色。

因此默认要求：

- support 与 query 共享同一个 latent regime
- support 与 query 不只是同一事件片段的近邻切分
- query 对 support 的敏感性来自 regime，而不是纯时间接近

### 5.2 Preferred pattern

推荐构造：

- support
  - 同一 regime 下的 onset 附近窗口
- query
  - 同一 regime 下另一个 episode 的未来风险

### 5.3 Required negative controls

必须保留：

- `correct support`
  - 来自同一 regime
- `mismatched support`
  - 来自不同 regime
- `weak support`
  - 时间相邻但不覆盖关键识别段

如果没有这些对照，第一轮实验不能回答 “support 到底有没有信息”。

## 6. Metrics

### 6.1 Regression-first path

若先跑 `future max drop`，优先记录：

- `MSE`
- `MAE`
- `relative gain`

最低输出：

- trivial baseline vs supervised zero-shot
- supervised zero-shot vs finetune
- MAML zero-shot vs adapted

### 6.2 Classification path

若先跑 `threshold crossing`，优先记录：

- `AUROC`
- `F1`
- `loss`

最低输出：

- trivial baseline vs supervised zero-shot
- supervised zero-shot vs finetune
- MAML zero-shot vs adapted

### 6.3 Reporting rule

`Phase 2A` 不要求一开始把回归和分类都做全。可以先选一个主任务，但必须把：

- 主指标
- support controls
- support-size 曲线
- step 曲线

全部围绕同一个主任务讲清楚。

## 7. Minimal Experiment Matrix

第一轮固定为最小矩阵：

### 7.1 Baselines

- trivial baseline
- supervised zero-shot
- supervised finetune
- MAML zero-shot
- MAML adapted

### 7.2 Support size

```text
s ∈ {1, 5, 10}
```

### 7.3 Adaptation steps

```text
steps ∈ {0, 1, 5}
```

### 7.4 Support controls

- correct support
- mismatched regime support
- weak-coupling support

如果这个矩阵已经完全平坦，就不应该继续做更大 sweep。

## 8. Required Artifacts Per Candidate

每个候选任务至少产出：

- `task definition note`
  - background、event regime、support/query、target、horizon
- `screening summary`
  - trivial baseline
  - supervised zero-shot
  - supervised finetune
  - support-size curve
  - support control comparison
  - MAML zero-shot / adapted
- `verdict`
  - reject / revise / MAML candidate

## 9. Acceptance Rules

一个 `Phase 2A` 候选任务通常需要同时满足以下大部分条件，才值得进入后续扩展：

1. supervised finetune 相比 supervised zero-shot 提升至少 `15%`
2. correct support 明显优于 mismatched support
3. `support_size=10` 明显优于 `support_size=1`
4. `MAML adapted` 明显优于 `MAML zero-shot`
5. `MAML` 在 `1~5` step 内更快或更稳定

若只满足条件 1，而不满足 2-4，则说明 support 可能有信息，但任务构造仍不足以支撑 meta-learning 结论。

## 10. Stop Rules

出现以下任一情况时，应停止调参并回到任务定义：

- trivial baseline 仍然过强
- supervised finetune 也拿不到明确增益
- correct support 与 mismatched support 差异近乎为零
- support-size 曲线平坦
- `MAML adapted` 与 `MAML zero-shot` 接近

出现以下组合时，应优先怀疑实现或协议：

- support controls 已清楚
- supervised finetune 明显受益
- 但 MAML 完全无 adaptation

## 11. What Phase 2A Does Not Do

当前 protocol 明确不做：

- 在未通过筛选前直接做大规模 MAML 训练
- 把 cross-domain shift 直接当作 adaptation 证据
- 继续把 `raw amplitude forecasting` 当作第一轮主任务
- 用单次 seed 的偶然结果来判断任务有效性

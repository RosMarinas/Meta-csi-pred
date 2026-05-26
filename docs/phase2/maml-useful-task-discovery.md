# MAML Useful Task Discovery

## 1. Goal

`Phase 2` 的当前目标不再是继续搜索大量候选任务，也不是继续在 `raw amplitude forecasting` 上调 MAML 配置。

当前唯一 active 路线是：

> **Phase 2A: 用一个最小、可控、可快速验证的 support-informative 任务，确认当前 MAML pipeline 是否真的能触发快速适应。**

这个问题比“真实场景是否立刻表现很好”更优先，因为 `Phase 1` 已经显示：在当前 `CSI-Bench raw amplitude forecasting` 设定下，MAML 的主要收益更像 shared initialization，而不是 support-driven adaptation。

`Phase 2A` 要回答的核心问题是：

> 当 support 确实暴露 task identity，且 task identity 确实改变 query 的预测规则或决策边界时，当前 MAML pipeline 能否表现出清楚、可复现的 few-shot adaptation？

## 2. Scope And Boundaries

### 2.1 Current active scope

当前只执行：

- `Phase 2A`: 半合成事件条件任务机制验证

当前明确不作为第一轮主线：

- 纯 `B`: 真实事件任务
- 纯 `C`: cross-domain task

原因是：

- 纯真实事件任务需要额外标签、筛选或人工定义，第一轮验证成本高；
- 纯 cross-domain split 很容易只放大 marginal shift，而不形成 support-query coupling；
- 当前最需要先确认的是机制是否能被触发，而不是尽快追求最真实的 benchmark。

### 2.2 Phase split

`Phase 2` 暂时拆成三段：

- `Phase 2A`
  - 半合成事件任务，验证 support-driven adaptation 机制。
- `Phase 2B`
  - 若 `2A` 成功，再迁移到真实 event-conditioned task。
- `Phase 2C`
  - 若真实事件候选不足，再考虑 cross-domain / hybrid task。

### 2.3 Relationship to Phase 1

`Phase 1` 仍提供背景证据，但不再作为任务定义的主线。当前稳定结论是：

- 当前 `raw amplitude forecasting` 更像 shared temporal prediction；
- `support_size` 增大几乎不改变结果；
- `MAML adapted` 接近 `MAML zero-shot`；
- 这说明旧任务中 support 没有稳定提供 “该用哪种规则” 的信息。

因此，`Phase 2A` 不再问 “MAML 能否把 amplitude 误差再压一点”，而是问：

> 能否构造一个 support 真有信息、query 真依赖该信息的最小任务闭环？

## 3. Recommended First-Round Task

`Phase 2A` 的主任务固定为：

> **真实 CSI background + 半合成事件扰动 + 可控 latent regime + future degradation / threshold crossing target**

这是当前最推荐的 `A+B` 组合。

### 3.1 Why this is better than pure A, pure B, or pure C

- 比纯 `A` 更接近真实 CSI 统计背景，因为底座来自真实 trace；
- 比纯 `B` 更低成本，因为不依赖额外真实事件标签；
- 比纯 `C` 更适合验证 MAML，因为每个 task 的 latent regime 可以被明确控制；
- 失败时也更容易解释：如果 support 已明确携带 regime 信息但仍没有 adaptation，应优先怀疑实现、协议或模型容量，而不是数据不够真实。

### 3.2 Why not raw amplitude forecasting

`Phase 1` 已显示，在当前设定下 `raw amplitude forecasting` 很容易退化为：

- persistence 很强；
- 模型主要学习平滑延续；
- support 只是在做局部校准；
- 很难形成真正的 support-driven rule adaptation。

因此 `Phase 2A` 第一轮不再把完整未来 amplitude 作为主目标，而改成事件型 / 决策型目标。

## 4. Task Definition

### 4.1 Latent regime

每个 task 对应一个半合成事件 regime `τ`。该 regime 用一组 latent variables 定义：

- `blockage_depth`
- `onset_sharpness`
- `recovery_rate`
- `duration`
- `temporal_scale`
- `affected_subcarriers_pattern`

这些量不只是改变幅度 scale，而是改变未来恶化和恢复的动力学规则。

Task identity 主要由 event regime 决定。Background trace 提供真实 CSI 纹理基底，不作为显式 task 维度——否则 meta-learning 容易退化为 "识别当前是什么 motion source / 环境" 的分类问题，而不是学习 dynamics adaptation。

### 4.2 Background trace selection

底座来自 `data/raw/MotionSourceRecognition` 下的四类 motion source：

- `sub_Fan`
- `sub_Human`
- `sub_IRobot`
- `sub_Pet`

四类 source 的运动动力学差异较大（周期性 vs 不规则 vs 机械 vs 不可预测），能为半合成事件提供有意义的背景纹理多样性。

选取策略：

- 每个 motion source 各取若干 trace 段作为 background pool；
- 同一个 event regime 会被注入到不同 background 上，产生同一 regime 下的不同 episode；
- background 提供变化的多径结构和子载波相关模式，但不作为 task-defining variable；
- 这避免了 Phase 1 中 "所有 task 背景高度同质 → support 区分度不足" 的问题。

### 4.3 Observation

底座来自真实 CSI trace：

```text
c_t ∈ R^d
```

为降低第一轮复杂度，`Phase 2A` 默认优先使用低维特征，而不是立刻直接喂完整 `58` 维子载波。

第一轮固定为：

```text
feature_dim = 6
history = 50 frames
future_horizon = 50 or 100 frames
```

推荐 6 维特征构成：

- PCA 前 5 维
- mean amplitude

后续如需调整再扩展，不在第一轮引入额外超参数。

具体帧数仍应通过 `sampling_rate_hz` 对应回物理时间；`prediction_horizon_ms` 仍是主语义，帧数只是实现细节。

### 4.4 Semi-synthetic event injection

事件注入形式写成：

```text
c'_t = c_t - Aτ * mτ(t) * vτ + noise
```

其中：

- `Aτ`
  - 事件强度或衰落深度
- `mτ(t)`
  - 时间形状
- `vτ`
  - 受影响的子载波或低维方向模式
- `noise`
  - 小扰动项

第一轮优先支持以下 regime family：

- fast drop + fast recovery
- fast drop + slow recovery
- slow drop + slow recovery
- oscillatory fading
- multi-stage drop

这些 regime 的目的不是逼真建模所有无线现象，而是最小化地制造：

- support 能识别 regime；
- regime 会改变 query 的 future rule；
- 用错 regime 会系统性降低 query 表现。

## 5. Prediction Targets

### 5.1 Main targets

`Phase 2A` 主目标不再是完整 future trajectory reconstruction，而是风险型目标：

```text
y_reg = future max drop within horizon T
y_cls = threshold crossing within horizon T
```

可写成：

```text
y_reg = max_drop(x_{t:t+T})
y_cls = 1[max_drop > threshold]
```

其中 `threshold` 第一轮固定为 per-trace median of `max_drop`，避免 threshold 本身变成额外超参数。

### 5.2 Why these targets are preferable

这类目标更适合第一轮机制验证，因为它们更容易把 latent regime 的差异放大成：

- 不同恶化速度
- 不同恢复形状
- 不同风险边界

因此 support 的价值不再只是校准当前值，而是帮助模型判断：

> 这次事件属于哪种未来动力学规则？

### 5.3 Optional derived targets

若后续需要，可增加但不应作为第一轮必须项：

- recovery risk
- time-to-cross-threshold
- degradation severity class

第一轮只要把 `future max drop` 与 `threshold crossing` 跑通即可。

## 6. Support-Query Construction

`Phase 2A` 成败最关键的不是模型结构，而是 support-query coupling 是否被设计清楚。

### 6.1 Required coupling

必须满足：

- support 与 query 共享同一个 latent regime；
- 但 support 不是 query 的简单局部前缀复制；
- query 的正确预测依赖于对 regime 的识别。

### 6.2 Recommended construction

推荐形式：

- `support`
  - 同一 regime 下的少量 event onset 附近窗口
- `query`
  - 同一 regime 下另一个 episode 的未来风险预测

优先避免：

- support 与 query 来自同一连续片段且只是紧邻切分；
- support 只是重复局部平滑状态，不暴露 regime identity。

### 6.3 Required controls

第一轮必须保留三类 support 对照：

- `correct support`
- `mismatched regime support`
- `weak-coupling support`

如果正确 support 与错配 support 的差异不明显，则应先判定任务定义失败，而不是继续加大训练预算。

## 7. Screening Gates

当前保留原有 `Layer 0-3` 的总体结构，但改成服务 `Phase 2A` 的快速验证版本。

### 7.1 Layer 0: triviality filter

最先检查的不是 MAML，而是任务是否仍然太像局部平滑预测。

回归目标至少比较：

- persistence
- supervised zero-shot

分类目标至少比较：

- majority-class baseline
- last-state baseline
- supervised zero-shot

判定原则：

```text
若 trivial baseline 已接近 supervised zero-shot，
则任务过于简单，不进入 MAML 主线。
```

### 7.2 Layer 1: adaptation-necessity filter

先证明普通监督模型真的能从 support 获益，再谈 MAML。

回归任务：

```text
gain_sup = (MSE_zero_shot - MSE_finetuned) / MSE_zero_shot
```

分类任务可用任一主判据：

```text
loss_gain = (loss_zero_shot - loss_finetuned) / loss_zero_shot
AUROC_gain = AUROC_finetuned - AUROC_zero_shot
F1_gain = F1_finetuned - F1_zero_shot
```

第一轮推荐门槛：

- 回归任务：
  - `gain_sup >= 15%`
- 分类任务：
  - `loss_gain >= 15%`
  - 或 `AUROC_gain >= 0.05`
  - 或 `F1_gain >= 0.05`

如果这一步都过不去，则不进入 MAML 训练。

### 7.3 Layer 2: support-informativeness filter

这一层的中心不再是大 sweep，而是 support 是否真的传递 regime information。

必须检查：

- `correct support`
- `mismatched support`
- `weak support`

并补充最小 support-size 曲线：

- `support_size ∈ {1, 5, 10}`

通过标准：

- 正确 support 稳定优于错配 support；
- `support_size=10` 明显优于 `support_size=1`；
- 若两者都失败，则任务不值得进入 MAML 主线。

### 7.4 Layer 3: MAML-worthiness filter

只有前两层通过，才问 MAML 是否真的值得。

第一轮重点看：

- `MAML adapted` 是否明显优于 `MAML zero-shot`
- `MAML 1-step` 是否接近普通 few-step finetune
- `MAML` 是否对 support mismatch 更敏感
- 收益是否显著高于 `Phase 1` 中那种微弱 adaptation

## 8. Minimal Experiment Matrix

第一轮不要做大 sweep。最小矩阵固定为：

### 8.1 Baselines

- trivial baseline
- supervised zero-shot
- supervised finetune
- MAML zero-shot
- MAML adapted

### 8.2 Support size

```text
s ∈ {1, 5, 10}
```

### 8.3 Adaptation steps

```text
steps ∈ {0, 1, 5}
```

### 8.4 Support controls

- correct support
- mismatched regime support
- weak-coupling support

如果这个最小矩阵已经完全平坦，就没有必要继续细化到更大的 sweep。

## 9. Pass And Stop Criteria

### 9.1 Pass criteria

`Phase 2A` 第一轮目标不是拿到最强绝对指标，而是确认 MAML 机制是否被触发。

推荐验收条件：

1. supervised finetune 相比 supervised zero-shot 提升至少 `15%`
2. correct support 明显优于 mismatched support
3. `support_size=10` 明显优于 `support_size=1`
4. `MAML adapted` 明显优于 `MAML zero-shot`
5. `MAML` 在 `1~5` step 内比普通 finetune 更快或更稳定

若满足其中 `3-4` 条，说明该任务值得进入 `Phase 2B`。

### 9.2 Stop criteria

一旦出现以下情况，应停止扩展并回到任务定义：

- trivial baseline 仍过强；
- supervised finetune 都无法从 support 中明显获益；
- correct support 与 mismatched support 接近无差别；
- support-size 曲线近乎平坦；
- `MAML adapted` 仍只体现 shared initialization gain。

## 10. Expected Outputs Of Phase 2A

当前阶段的输出物应围绕单一机制验证闭环，而不是继续扩展候选池。

至少包括：

1. 一份清楚的 `Phase 2A` 任务定义
2. 一套最小 screening results
3. 一组 correct / mismatched / weak support 对照
4. 一组 supervised 与 MAML 的 few-shot 对比
5. 一个明确 verdict：
   - `advance to Phase 2B`
   - `revise task construction`
   - `audit implementation/protocol first`

## 11. Phase 2B And 2C Extensions

若 `Phase 2A` 成功，再沿以下方向扩展：

### 11.1 Phase 2B

迁移到更真实的 event-conditioned CSI task，例如：

- 真实遮挡 onset / offset
- 人员进入 / 离开
- 恢复阶段风险

### 11.2 Phase 2C

若真实事件候选仍不足，再尝试：

- cross-domain split
- hardware / building / session hybrid task
- event + domain joint task

但这两类扩展都不应抢在 `Phase 2A` 前面执行。

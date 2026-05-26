# Phase 2A Closing Experiment

## 1. Goal

本文件不是新一轮 `Phase 2A` 任务设计，也不是继续为 MAML 调参。

当前唯一目标是用一个最小 closing experiment 回答下面这个问题：

> support 到底有没有可利用的信息，只是 gradient-based adaptation 用不好；
> 还是 support 本身就没有为 query 提供额外有效信息？

这一步完成后，`Phase 2A` 即收尾，不再继续扩展当前 semi-synthetic event family。

## 2. Why A Closing Experiment Is Needed

前序 `Phase 2A` 已经完成多轮迭代，包括：

- 事件几何调整
- 回归 / 分类目标切换
- per-episode latent shift 注入
- head-only / bias-only 微调
- 学习率与微调步数调整
- train/eval split、support/query 对齐、分类 loss 等 protocol 修复

当前稳定现象是：

- `L0` 可以通过，说明任务并非完全 trivial
- `L1` 持续失败
- zero-shot 通常已经较强
- few-shot finetune 几乎总是无收益或负收益
- MAML 与 supervised finetune 均未表现出 support-driven adaptation

因此，当前不再问 “如何让 MAML 成功”，而是先问：

> 当前 family 中，support 是否真的包含 query 需要但 query 自身没有的信息？

## 3. Decision To Make

closing experiment 只在以下两种解释之间作区分。

### Case A: support has usable information

support 中包含 query 需要的 latent information，只是：

- SGD finetune 不适合当前任务
- MAML 不适合当前 task family
- 当前 support 表达方式不适合梯度适应

若得到这一结论，最终表述应是：

> 当前 family 更像 context inference / latent estimation 问题，而不是 gradient-based few-shot adaptation 问题。

### Case B: support does not add useful information

即使给模型 access to support，query 性能也没有明显提升。

若得到这一结论，最终表述应是：

> 当前 family 不满足 `Phase 2A` 对 support-informative task 的要求，应停止沿该方向继续投入。

## 4. Minimal Closing Experiments

closing experiment 只做两个非 MAML baseline，不再训练新的 MAML 变体。

### 4.1 Experiment 1: Oracle Latent Upper Bound

#### Question

如果直接把真实 latent task information 提供给模型，query 预测是否会明显提升？

#### Rationale

这是当前 family 的信息上界检查。

如果连 oracle latent 都不能明显提升 query 结果，则说明：

- 任务标签主要由 query 自身决定
- latent regime 并未真正改变 decision rule
- support 没有成为必要信息源

#### Setup

比较以下三种输入条件：

1. `query-only`
   - 只输入 query window
2. `query + oracle regime_id`
   - 显式输入真实 regime family
3. `query + oracle full latent`
   - 若生成器中存在更细粒度 latent 参数，如 depth / duration / recovery_rate，则直接输入这些参数

#### Metrics

沿用当前 `Phase 2A` 主指标：

- `MSE`
- `NMSE`
- `Pearson r`

若主任务为分类，也可补充：

- `AUROC`
- `F1`

#### Interpretation

- 若 `oracle regime_id` 或 `oracle full latent` 明显优于 `query-only`
  - 说明 latent information 的确有价值
- 若提升极小
  - 说明当前 task family 的 query 基本已自足，support 并非必要信息源

### 4.2 Experiment 2: Support-Conditioned Inference Baseline

#### Question

如果不用 SGD 微调，而是直接把 support 编码成 context，query 性能是否会提升？

#### Rationale

这一步用于判断：

> support 有信息，只是 gradient adaptation 机制不对；
> 还是 support 本身就没用。

#### Setup

构造一个极小 baseline：

- `support encoder`
  - 对 support windows 做 pooling / averaging / 小型 GRU 编码
- `context vector z`
  - 作为 support summary
- `query predictor`
  - 输入 `query window + z`
  - 输出当前 target

推荐先用最小实现，而不是复杂 architecture：

1. support frame embeddings mean-pool
2. query encoder + concatenated pooled support embedding
3. MLP / linear head

当前不引入 attention-heavy 或 transformer-heavy 结构，避免把 closing experiment 扩展成新模型项目。

#### Baselines

至少比较：

1. `query-only`
2. `query + pooled support`
3. `query + mismatched pooled support`

#### Interpretation

- 若 `query + pooled support` 明显优于 `query-only`
  - 说明 support 有信息，但当前问题更像 context inference，不适合 MAML / SGD
- 若 `query + pooled support` 与 `query-only` 接近
  - 说明 support 在当前 family 下几乎无额外信息

## 5. Interpretation Matrix

closing experiment 完成后，按下表给出最终 verdict。

| oracle latent | support-conditioned inference | 结论 |
|---|---|---|
| 无提升 | 无提升 | support 本身没用；当前 `Phase 2A` family 应终止 |
| 有提升 | 无提升 | latent 有信息，但当前 support 表达 / 构造不足；当前 support design 失败 |
| 无提升 | 有提升 | 结果应视为异常，优先复查实现 |
| 有提升 | 有提升 | support 有信息，但问题更像 context inference，不适合 gradient-based MAML |

最可能的两种终点是：

- `support 本身没用`
- `support 有信息，但这是 context inference，不是 MAML`

## 6. Stop Rule

完成以下内容后，`Phase 2A` 即正式收尾：

- 一个 `oracle latent` 上界结果
- 一个 `support-conditioned inference` baseline 结果
- 一个最终 verdict
- 一段明确的 pivot recommendation

当前明确不再做：

- 新一轮 synthetic family 设计
- 更大规模超参数 sweep
- GRU vs Transformer 模型容量比较
- 更多 SGD finetune policy 调参

## 7. Deliverables

closing experiment 至少应输出：

1. 一份结果摘要表
   - `query-only`
   - `query + oracle regime_id`
   - `query + oracle full latent`（若可行）
   - `query + pooled support`
   - `query + mismatched pooled support`

2. 一段最终结论
   - support 是否有信息
   - 若有，是不是仅适合 context inference
   - 当前 family 是否正式终止

3. 一段后续建议
   - 停止 `Phase 2A`
   - 或转向 `Phase 2B`
   - 或将后续问题重定义为 support-conditioned inference，而非 MAML

## 8. Recommended Final Framing

若 closing experiment 仍显示 support 无法带来稳定提升，建议最终表述为：

> Phase 2A successfully answered its intended research question in the negative:
> under the current semi-synthetic event family, support does not induce useful gradient-based adaptation, and may not provide materially useful query information at all.
> Therefore this family is not a suitable benchmark for MAML-style few-shot adaptation.

若 support-conditioned inference 有效而 MAML 无效，则建议最终表述为：

> Phase 2A shows that support can contain useful latent information, but the task is better framed as context inference rather than gradient-based few-shot adaptation.
> This rules out the current family as a good MAML benchmark, even if it remains useful for conditional prediction research.

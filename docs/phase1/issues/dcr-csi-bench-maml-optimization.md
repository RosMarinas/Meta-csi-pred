# DCR: CSI-Bench MAML Optimization And Evaluation Semantics

## Trigger

`report/csi_bench_maml_analysis.md` 总结了一个稳定现象：在 CSI-Bench 多 horizon 实验中，MAML 即使增加 outer-loop 预算，仍显著落后于 supervised baseline。当前线程需要确认这是不是单纯调参问题，还是已经触及评估语义和任务设计的设计层限制。

## Current Approved Design

当前任务文档和设计文档的核心假设是：

- `task.md` 把项目目标定义为“未知环境中的少样本快速适配”。
- `docs/phase1/model-design.md` 第 6.3 节把 first-order MAML 设为第一版默认方案。
- `docs/phase1/evaluation-design.md` 要求 MAML 与 supervised fine-tuning 在 held-out 环境 C 上做 few-shot 适配，并使用同一份 query 保证可比性。

这些文档默认认为：

- 当前 CSI-Bench A/B/C 划分能够提供足够的 task-level domain shift；
- first-order MAML 是一个可接受的第一版近似；
- 评估实现能够支持公平比较不同方法的 adaptation 预算。

## Disputed Point

实验结果与代码检查表明，上述三个默认前提至少有两个在当前仓库中并不成立：

1. 当前评估并未对齐 MAML 与 supervised 的 adaptation 步数。
2. 当前代码并不支持通过配置切换 full MAML / second-order MAML。
3. 当前 CSI-Bench task 构造只从每条 trace 的固定前缀切出 support/query，task 多样性主要来自 trace 本身，而不是显式构造的结构性变化。

因此，继续把“增加 outer steps”当作主优化方向，已经偏离当前证据。

## Evidence Checked

### Result-level facts

- `runs/csi_bench_subset/metrics.json` 中，support=10 时 MAML 的 NMSE 为：
  - 50ms: `0.593`
  - 100ms: `0.593`
  - 200ms: `0.551`
  - 500ms: `0.599`
- 同一组结果里 supervised finetuned 的 NMSE 为：
  - 50ms: `0.085`
  - 100ms: `0.098`
  - 200ms: `0.068`
  - 500ms: `0.106`
- `runs/csi_bench_fewshot/metrics.json` 中，100ms horizon 下 MAML 在 support size `1/3/5/10/20` 的 NMSE 都是 `0.593`，MAE 都是 `0.858`。这说明当前 adaptation 对 support 数量变化几乎不敏感。
- `runs/csi_bench_maml_budget/metrics.json` 与 `runs/csi_bench_maml_deep/metrics.json` 证明增加预算有收益，但无法接近 supervised：
  - Budget B 在 100ms 上把 MAML NMSE 从 `0.593` 降到 `0.568`
  - Deep C 在 50ms/500ms 上有改善，但在 100ms 上回退到 `0.603`

### Code-level facts

- `src/cli/evaluate.py` 中，supervised 适配步数取自 `evaluation.fine_tune_steps` 的默认值 `5`，而 MAML 适配步数直接取自 `maml.inner_steps`。当前多组配置里它默认是 `1`。因此当前仓库中的主对比是 `supervised: 5 steps` 对 `MAML: 1 step`。
- `src/models/maml.py` 的 inner loop 使用 `torch.autograd.grad(..., create_graph=False)`，并在参数更新时执行 `grad.detach()`。这意味着当前实现固定为 first-order 近似。
- `src/cli/train_maml.py` 没有把 `config["maml"]["first_order"]` 传入训练逻辑；`src/models/maml.py` 的 `maml_meta_train()` 也没有 `first_order` 参数。也就是说，配置里的 `maml.first_order` 当前只是声明，不是有效开关。
- 多个配置文件包含 `evaluation.inner_steps`，但 `src/cli/evaluate.py` 没有消费这个字段。当前仓库不能仅通过修改配置，对同一 checkpoint 做系统化的 MAML eval-step sweep。

### Design-level facts

- `task.md` 强调项目主任务应落在“跳出相干时间后的动态场景预测”和“未知复杂环境中的快速适配”。
- 但当前 CSI-Bench 子集的结果中，supervised zero-shot 与 finetuned 几乎重合，而 MAML 对 support size 不敏感。这更接近“跨环境直接泛化已经足够强，task 之间适配空间不足”的现象，而不是“first-order MAML 只差再多跑一点”。

## Finding

当前 CSI-Bench MAML 落后 supervised，不应再被解释为单一的“训练预算不足”。更准确的结论是：

1. **当前主对比并不公平。**
   MAML 的评估适配步数少于 supervised，因此现有结果不能直接用来判断 “MAML initialization 是否一定不如 supervised pretrain”。

2. **当前代码不支持关键消融。**
   报告中“尝试 `first_order=False`”这个建议在概念上正确，但仓库实现还不支持该实验。

3. **当前 CSI-Bench 子集可能不满足 meta-learning 的强前提。**
   如果 A/B/C 的统计差异不足，supervised zero-shot 就会表现得非常强，而 MAML 也难以学出真正依赖 support 的快速适配行为。

4. **优化优先级应从“继续堆 outer steps”转向“先校正实验语义，再增加 task 难度”。**

## Options

### Option A: Continue budget scaling only

做法：

- 继续增加 `num_outer_steps`
- 继续扩大 `meta_batch_size`
- 保持现有 task 构造与 first-order 实现

优点：

- 工程改动最小

缺点：

- 已有结果表明边际收益递减
- 不能解决评估不公平
- 不能验证二阶梯度是否重要
- 不能验证 task 同质性是否才是主瓶颈

### Option B: Fix evaluation semantics first

做法：

- 显式区分：
  - supervised eval finetune steps
  - MAML eval adaptation steps
  - MAML train inner steps
- 对同一 checkpoint 做公平的 step-matched 对比

优点：

- 最快澄清“是 initialization 弱，还是评估预算不公平”
- 改动小，收益高

缺点：

- 即使结果更公平，也未必能让 MAML 追上 supervised

### Option C: Add true second-order support

做法：

- 在 `maml_meta_train()` 中增加 `first_order` 开关
- `first_order=False` 时保留 inner-loop 对 meta-parameters 的依赖

优点：

- 才能真正验证“full MAML 是否优于当前近似”

缺点：

- 计算/显存成本更高
- 如果 task 本身同质，这个改动也可能收益有限

### Option D: Increase task diversity in CSI-Bench

做法：

- 不再只用单一 `history_context_ms`
- 引入不同 horizon / history 组合形成 task family
- 在 A/B 中显式构造更有差异的 segment 或 trace 组

优点：

- 更直接检验 meta-learning 是否适配这个问题

缺点：

- 已经触及 task 定义，需要更新设计文档
- 需要重新解释不同 task family 的可比性

## Recommendation

推荐按以下顺序推进：

1. **先执行 Option B。**
   先把评估语义校正，避免继续用不公平对比指导后续优化。

2. **随后执行 Option C。**
   在代码真正支持 `first_order=False` 后，再判断二阶信号是否能改善 MAML。

3. **若 MAML 仍然对 support size 不敏感，再执行 Option D。**
   这时应把问题正式上升为“当前 CSI-Bench task 定义不足以体现 few-shot adaptation 价值”。

4. **不建议单独继续扩 outer budget。**
   它可以作为配套变量，但不应再作为主优化路线。

## Required Document Updates

至少需要补充或修改以下文档：

1. `docs/phase1/evaluation-design.md`
   - 明确区分训练 inner steps 与评估 adaptation steps
   - 明确 supervised 与 MAML 的对比必须 step-matched

2. `docs/phase1/model-design.md`
   - 标注当前实现固定为 first-order
   - 将 full MAML / second-order support 列为后续可验证分支，而不是“配置可切换”

3. 新增实现说明文档
   - 记录当前 CSI-Bench MAML 的已确认瓶颈
   - 标记哪些配置字段当前未生效
   - 给出后续实验顺序

## Execution Impact

在上述文档更新完成前，不建议直接开展以下“广义优化”工作：

- 大规模追加 MAML 训练预算
- 继续基于 `maml.first_order` 配置做结论
- 继续基于 `evaluation.inner_steps` 配置假设评估已经覆盖不同 adaptation 步数

可以继续的工作：

- 增加最小实现改动，使评估步数语义显式化
- 增加 second-order 开关及其测试
- 设计新的 CSI-Bench task family 消融

## Validation Plan

按风险从低到高，建议的验证顺序是：

1. 增加一个最小实验开关，使 MAML eval adaptation steps 与 supervised finetune steps 可独立配置且可对齐。
2. 在现有 checkpoint 上复跑公平对比：
   - `MAML eval steps = 1/5`
   - `supervised finetune steps = 1/5`
3. 为 `first_order=False` 增加实现与回归测试，确认 query loss 能通过 inner loop 影响 meta-init。
4. 在相同预算下比较 first-order vs second-order。
5. 若 support-size 曲线仍近乎平坦，再重做 task 构造设计评审，并更新 `task.md` / `docs/phase1/evaluation-design.md`。

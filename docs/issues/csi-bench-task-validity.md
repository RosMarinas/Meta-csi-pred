# Issue: CSI-Bench Task Validity For Meta-Learning

## Summary

当前 CSI-Bench 管线在工程上是可用的，但**当前 task 定义并不适合作为 MAML 是否有效的强判据**。

更准确地说，问题不只是 “A/B/C 完全相同”。代码和结果更支持下面这个判断：

- raw 环境之间存在一些统计差异；
- 但当前训练/评估协议使用的 **episode 构造过于固定、过于局部、过于平稳**；
- 结果是 task 内 support 对 query 的适配信号很弱，task 间差异也没有被组织成 MAML 能利用的结构化变化；
- 因此 supervised zero-shot 已足够强，而 MAML 无论增预算、对齐步数还是改成二阶，收益都非常有限。

## Why This Is An Issue

项目当前要回答的问题是：

> 在未见环境中，少量 support 是否能帮助模型快速适应并优于普通预训练 + 微调？

如果当前 task 本身几乎不包含“需要适应”的信号，那么：

- MAML 失败并不能说明 meta-learning 对 CSI 预测无用；
- supervised 成功也不能说明当前任务对 few-shot adaptation 有区分度；
- 后续继续堆预算会把算力花在一个弱 benchmark 上。

## Evidence

### 1. 当前 MAML task 只取每条 trace 的单个固定前缀 episode

代码位置：[src/cli/train_maml.py](/Users/polaris/Documents/Graduate/Course/Wireless_Communication/project/src/cli/train_maml.py:15)

当前 `_tasks()` 的行为是：

- 每条 trace 只生成一个 task；
- support 固定取 `x_env[:support_size]`；
- query 固定取 `x_env[support_size + guard_gap : support_size + guard_gap + query_size]`；
- 不做多 anchor 采样，不做随机起点，不使用 trace 后半段的其他可适配片段。

在当前 CSI-Bench 配置下：

- `support_size = 10`
- `query_size = 16`
- 每条 trace 真正参与梯度的窗口只有 `26` 个
- 满足切片所需的前缀长度是 `126`
- 单条 trace 实际可生成窗口大约是 `446`

也就是说，**每条 trace 里大部分可用时间结构没有进入 MAML episode 设计**。

### 2. support-query 切片的局部漂移很小

基于当前 `configs/csi_bench_multihorizon.yaml`，对归一化后的实际 task 切片做了轻量统计：

- A 任务的 support/query 均值漂移约 `0.0103`
- B 任务约 `0.0109`
- C 任务约 `0.0256`

同时这些 task 切片本身的标准差大约在：

- A: `0.986`
- B: `1.001`
- C: `1.244`

这说明当前 episode 的 support 和 query **整体上非常接近平稳同分布切片**。在这种设定下，support 对 query 的“快速适配”空间天然偏小。

### 3. 结果层面，adaptation 信号几乎不存在

相关报告：

- [report/csi_bench_maml_analysis.md](/Users/polaris/Documents/Graduate/Course/Wireless_Communication/project/report/csi_bench_maml_analysis.md)
- [report/csi_bench_validation_report.md](/Users/polaris/Documents/Graduate/Course/Wireless_Communication/project/report/csi_bench_validation_report.md)

已确认现象：

- support size 从 `1 -> 20`，MAML 指标几乎不变；
- 把 MAML eval adaptation steps 从 `1 -> 5`，只能带来很小改善；
- 把 first-order 改成 second-order，100ms 上也只改善约 `1.4%`；
- 增加 outer-loop budget 仍然明显落后 supervised。

这些现象共同指向：

> 当前失败的不是“某一个 MAML 超参数”，而是当前任务定义没有提供足够强的 adaptation 需求。

### 4. 但 raw 环境又不是“完全一样”

对原始/归一化 trace 做简单摘要特征后，基于环境质心的最近邻识别准确率约为：

- raw trace: `0.87`
- normalized trace: `0.87`
- normalized task slices: `0.83`

这说明 A/B/C **并非完全不可区分**。因此更合适的表述不是“环境没差异”，而是：

> 当前 episode design 没有把这些差异转化成 support 能帮助 query 的 few-shot 适配问题。

## Likely Root Cause

当前 CSI-Bench MAML benchmark 更像是在测试：

- 固定物理时间参数下；
- 固定前缀 support；
- 大 guard gap；
- 短 query slice；
- 局部平稳片段上的统一映射学习。

这更利于：

- 学到一个强的 shared predictor；
- 让 supervised zero-shot 直接泛化；
- 让 MAML 的 support 更新失去存在感。

因此，问题更接近：

**task construction is weak for meta-learning**,  
而不是  
**MAML implementation is broken**。

## Recommendation

### A. 先把 “task 是否有效” 变成显式验收问题

后续任何 CSI-Bench meta-learning task，至少应满足下面两条中的一条：

1. support size 增加能稳定提升 MAML 或 finetune 效果；
2. supervised zero-shot 与 few-shot adaptation 之间存在可见差距。

如果这两条都不成立，就不应把该 task 当成 meta-learning 主 benchmark。

### B. 提升 task 区分度，而不是只提升训练预算

优先考虑：

1. **多 anchor episode**
   - 每条 trace 生成多个 task，而不是只取固定前缀
   - 随机或滑动选择 support/query 起点

2. **按动态性选段**
   - 先对 trace 打动态分数
   - 只用变化更强的 segment 构造 MAML task

3. **构造 task family**
   - 混合不同 `history_context_ms`
   - 混合不同 `prediction_horizon_ms`
   - 让 task 间差异来自“预测难度和动态机制”，而不是只来自 trace id

4. **更强的 held-out split**
   - 尽量使用跨建筑、跨采集条件、跨频段或跨 session 的切分
   - 避免只在已经很接近的环境子集上做 A/B/C 映射

### C. 把 task validity 的诊断做成固定报告

建议以后每次定义新 task 时，都固定输出：

- raw / normalized trace summary
- support-query drift summary
- support-size sweep
- zero-shot vs finetune gap
- 每条 trace 可生成 task 数与实际采样覆盖率

这样可以在大规模训练前，先判断 task 是否值得做 meta-learning。

## Proposed Next Steps

1. 新增一个 task-diagnostics 脚本或 notebook，固化上述统计。
2. 先做 “多 anchor + 动态选段” 的最小版本，不改模型，只改 task 构造。
3. 用同一套模型预算复跑：
   - supervised zero-shot
   - supervised finetune
   - first-order MAML
   - second-order MAML
4. 只有在 support-size 曲线开始有响应后，再继续做大规模 MAML 调参。

## Non-Goal

这个 issue **不是** 要证明：

- MAML 在 CSI 预测上一定无效；
- A/B/C 原始环境完全没有差异；
- 当前实现一定要被推翻重写。

它要解决的是更上游的问题：

> 我们现在拿来评估 MAML 的 CSI-Bench task，是否真的在考“few-shot adaptation”。

# CSI-Bench Few-Shot Adaptation Summary

Date: 2026-05-26

## 1. Executive Summary

当前 CSI-Bench MotionSourceRecognition 子集上的 MAML / few-shot adaptation 实验可以阶段性收口。

经过 fixed-prefix、multi-anchor、adaptation-step sweep、unnormalized、strided support 等实验后，结论已经比较稳定：

- 改善 MAML 的主要杠杆是 **task construction**，不是更大的 outer-loop budget。
- Multi-anchor + dynamic segment selection 能把 MAML 100ms NMSE 从 `0.593` 降到约 `0.233`。
- 关闭 z-score normalization 后，MAML NMSE 可进一步降到约 `0.122`，adaptation gain 从约 `2.7%` 提高到约 `10%`。
- 但 support-size 曲线始终近乎平坦，`support_size=1` 到 `20` 的 NMSE 变化通常小于 `0.002`。
- MAML zero-shot 已经非常接近 adapted result，说明初始化承担了绝大部分性能，support-driven adaptation 贡献很小。
- supervised zero-shot / finetuned 仍显著优于 MAML，说明当前任务上的共享预测器已经足够强。

因此，当前问题不再值得继续通过 MAML 超参数优化推进。更重要的问题是：

> 当前 CSI-Bench task 是否真的在考察 few-shot adaptation？

现有证据支持的答案是：**不充分**。

## 2. Evidence Snapshot

### 2.1 Task construction 是最大杠杆

| Experiment | Key Change | MAML NMSE | Adaptation Signal |
|---|---|---:|---:|
| Fixed prefix | one prefix task per trace | 0.593 | not diagnostic |
| Multi-anchor | `tasks_per_trace=20`, `dynamic_select=true` | 0.233 | 2.7% |
| Multi-anchor sweep | zero-shot + steps `[1,3,5,10]` | 0.230 | 2.7% |
| Unnormalized | `normalize=false` | 0.122 | 10.0% |
| Strided support | `support_spacing=10` | 0.114 | 9.6% |

Multi-anchor training fixed the biggest engineering weakness: fixed-prefix episodes used too little of each trace and likely under-trained the meta-initialization.

However, the improvement mostly came from a better shared initialization, not from stronger support-driven adaptation.

### 2.2 Support size remains non-diagnostic

Across normalized, unnormalized, and strided settings:

- `support_size=1` already reaches almost the same result as `support_size=20`.
- The first adaptation step contributes less than about `1.5%`.
- More adaptation steps help slightly, but the gain is step-driven rather than data-volume-driven.

This is the strongest evidence that the current support set is not carrying much task-specific information.

## 3. Interpretation

The simple interpretation is:

> Few-shot adaptation is not really active in the current CSI-Bench setup.

That statement is reasonable, but it needs one refinement.

It is not that support data contains no information at all. In the unnormalized setting, support can expose trace-specific amplitude scale, which explains why adaptation gain rises to about `10%`. But that is a relatively shallow form of adaptation. It looks more like scale calibration than learning a new task-specific prediction rule.

The deeper issue is that current support examples do not appear to identify a meaningfully different `p(y|x)` for each environment or trace. A shared predictor trained on A/B already transfers well to C. MAML therefore learns a strong zero-shot initializer, and the inner loop has little left to do.

## 4. Is The User's Hypothesis Right?

The hypothesis is mostly right:

> The few-shot support data does not represent the key differences between environments.

More precisely:

- The macro environment label (`A/B/C`) is probably not the dominant source of prediction-function variation.
- Many differences between rooms or collection environments may change marginal CSI scale/statistics, but not enough to change the local mapping from recent amplitude history to near-future amplitude.
- The predictive difficulty is more likely tied to **events over time**: human motion, blockage, entering/leaving, abrupt path changes, or other non-stationary transitions.
- If those events follow similar temporal patterns across environments, supervised training can learn a shared dynamics predictor.
- In that case, the few-shot support prefix is not a compact descriptor of “which environment-specific prediction rule should be used.”

So this is not only a cross-environment problem. It is also a temporal task-definition problem.

The current task mostly asks:

> Given a local CSI history window, predict a future CSI amplitude under a mostly shared temporal dynamic.

A MAML-friendly task would need to ask:

> Given a few examples from a new condition, infer how this condition changes the prediction rule.

Those are different problems.

## 5. Did Preprocessing Or Scene Selection Flatten The Difference?

Partly yes.

Z-score normalization fitted on training environments removes global scale and offset information. That makes sense for stable supervised learning, but it can remove exactly the kind of trace-specific calibration signal that MAML can exploit. The unnormalized experiment supports this: MAML NMSE improves and adaptation gain grows.

But normalization is not the whole story. Even without normalization:

- support-size sensitivity remains flat;
- MAML zero-shot remains close to adapted;
- supervised remains much stronger.

This means preprocessing may suppress one adaptation channel, but it is not the root cause by itself. The more fundamental issue is that the selected CSI-Bench task does not create enough task-specific prediction functions.

Scene selection may also matter. If the chosen A/B/C environments differ mostly in absolute amplitude statistics while sharing similar motion patterns and channel evolution rules, then a shared predictor will dominate. A stronger split would use differences that change the dynamics themselves, such as building, hardware, frequency band, mobility profile, obstruction pattern, or session condition.

## 6. Would Other Physical Metrics Change The Result?

Possibly.

CSI amplitude NMSE is a smooth regression target. It rewards learning the common local temporal structure. That makes it friendly to supervised zero-shot generalization.

MAML may become more meaningful if the target is more task-dependent, for example:

- link-level decision thresholds;
- MCS / rate selection proxy;
- outage or blockage classification;
- abrupt transition detection;
- subcarrier-group reliability;
- prediction of degradation events rather than raw amplitude.

Those targets can turn small physical differences into different decision boundaries. In that setting, support examples from a new environment may actually identify how the local channel statistics map to a decision-relevant quantity.

This is not guaranteed. It should be treated as a new hypothesis, not as a conclusion from the current amplitude-prediction experiments.

## 7. When Would MAML Actually Help?

MAML is most likely to help when tasks differ in the function they require, not merely in input samples.

Promising scenarios:

1. **Cross-domain channel dynamics**
   Different buildings, layouts, hardware, carrier frequencies, antenna placements, mobility regimes, or sampling conditions.

2. **Event-conditioned prediction**
   Tasks centered around blockage, human crossing, entering/leaving, or abrupt motion changes where support examples reveal the current event regime.

3. **Decision-level objectives**
   Rate/MCS/outage/reliability targets where local calibration changes the decision rule.

4. **Controlled synthetic task families**
   Synthetic CSI-like traces where each task has a known latent parameter, such as Doppler scale, blockage duration, path-loss offset, transition timing, or noise process.

5. **Low-capacity or constrained adaptation regimes**
   If a shared model cannot fit all task families at once, adaptation becomes necessary rather than cosmetic.

## 8. Recommendation

For the current CSI-Bench amplitude-prediction setting, stop optimizing MAML for now.

The current experiments are sufficient to say:

- the implementation is no longer the primary blocker;
- task construction matters and has been improved;
- few-shot support-driven adaptation still does not emerge strongly;
- the current task is better understood as shared temporal prediction than meta-learning.

Recommended next work:

1. Keep the current MAML results as a negative/diagnostic finding.
2. Move to a new question: **what task distribution makes adaptation necessary?**
3. Build a controlled synthetic task family to prove the implementation can adapt when task-specific dynamics exist.
4. In parallel, inspect CSI-Bench or another dataset for stronger splits or event labels that change the prediction rule.
5. If staying with real CSI, consider decision-level targets rather than raw amplitude NMSE.

## 9. Final Position

This is an acceptable result.

The project learned something useful: under the current CSI-Bench amplitude forecasting protocol, MAML mostly learns a shared predictor. The few-shot support set does not encode enough task-specific information to justify continued MAML tuning.

The next scientifically useful step is not another MAML optimization pass. It is designing or selecting a task distribution where “fast adaptation” is actually required.

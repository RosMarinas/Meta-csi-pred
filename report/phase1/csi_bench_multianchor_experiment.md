# Multi-Anchor Task Construction Experiment

Date: 2026-05-26
Config: `configs/csi_bench_multianchor.yaml`

## Changes From Baseline

| Setting | Baseline | Multi-Anchor |
|---|---|---|
| `tasks_per_trace` | 1 (implicit) | 20 |
| `dynamic_select` | false (implicit) | true |
| Task count (train) | ~200 | ~4000 |
| Coverage ratio | 0.3% | 6.3% |
| Drift sampling | fixed prefix only | top-k by variance |
| All other params | identical | identical |

## Results: 100ms Horizon

### Core Metrics

| Method | NMSE | MAE | Pearson |
|---|---|---|---|
| **MAML adapted (new)** | **0.233** | **0.527** | **0.903** |
| MAML adapted (old) | 0.593 | 0.858 | 0.651 |
| Supervised zero-shot | 0.100 | 0.334 | 0.949 |
| Supervised finetuned | 0.097 | 0.327 | 0.950 |
| Persistence | 0.674 | 0.668 | 0.597 |

### Improvement Summary

| Metric | Old → New | Change |
|---|---|---|
| MAML NMSE | 0.593 → 0.233 | **2.5× better** |
| MAML Pearson | 0.651 → 0.903 | +0.25 |
| Gap to supervised (NMSE ratio) | 6.0× → 2.3× | **2.6× narrower** |

### Support-Size Sweep (new task construction)

| Support Size | MAML NMSE | MAML Pearson |
|---|---|---|
| 1 | 0.2334 | 0.9024 |
| 3 | 0.2332 | 0.9025 |
| 5 | 0.2330 | 0.9026 |
| 10 | 0.2329 | 0.9026 |
| 20 | 0.2329 | 0.9027 |

Support-size curve remains flat. The 5-step adaptation on even 1 support sample reaches essentially the same performance as 20 samples.

## Analysis

### What Changed

1. **Task construction was the dominant bottleneck.** The original fixed-prefix episode design used only 26 of ~446 available windows per trace, and always from the same low-dynamics prefix region. Switching to multi-anchor + dynamic selection gave a 2.5× NMSE improvement with zero budget increase (same 1000 outer steps, same model).

2. **MAML is now clearly useful.** Pearson correlation of 0.903 is far above persistence (0.597). The meta-initialization learned by MAML transfers to environment C and produces reasonable predictions after finetuning.

3. **Pre-training coverage matters more than training budget.** The previous "budget scaling" experiments spent 5× more outer steps for marginal gains (0.593 → 0.43 at best). Here, fixing task construction with the SAME budget got us to 0.233 — better than ANY previous MAML result regardless of budget.

### What Didn't Change

1. **Support-size insensitivity persists.** From support=1 to support=20, NMSE barely moves (0.2334 → 0.2329). This means the adaptation step isn't extracting more information from more support examples. Possible causes:
   - 5 adaptation steps may be saturating on just 1 support sample
   - The meta-initialization is good enough that the model barely needs to adapt
   - The support examples within a trace are too correlated (adjacent windows at 10ms stride)

2. **supervised zero-shot is still better than MAML adapted (2.3× gap).** The supervised model's pretraining on A+B generalizes to C without any finetuning (NMSE=0.100), while MAML needs 5 steps of adaptation to reach 0.233.

## Interpretation

The improvement from fixing task construction confirms the root cause analysis in `docs/phase1/issues/csi-bench-task-validity.md`: **the bottleneck was task construction, not MAML implementation or training budget.**

However, the flat support-size curve suggests the current task design still doesn't fully test few-shot adaptation:
- Within a trace, adjacent windows are highly correlated (10ms stride at 100Hz)
- Support examples are not independent draws from a distribution — they're consecutive frames
- The "adaptation" signal is weak because support and query come from the same stationary segment

The task now tests "can MAML learn a good initialization from diverse trace segments" (which it does), but still doesn't strongly test "can MAML rapidly adapt from few examples" (which would require support-size sensitivity).

## Next Steps

1. **Add MAML zero-shot baseline** — evaluate the raw MAML model without adaptation, to separate initialization quality from adaptation effectiveness
2. **Increase adaptation steps** — test whether more inner-loop steps on larger support sets eventually separates the support-size curve
3. **Reduce guard_gap or remove it** — the current gap of 100 windows (~1 second) may be too large for meaningful support→query relationship
4. **Further increase tasks_per_trace** — at 20 tasks/trace, coverage is still only 6.3%; try 50 or 100
5. **Multi-horizon with new task construction** — verify the improvement generalizes to other horizons

## Artifacts

| Path | Content |
|---|---|
| `configs/csi_bench_multianchor.yaml` | Experiment config |
| `runs/csi_bench_multianchor/checkpoints/` | Trained models |
| `runs/csi_bench_multianchor/metrics.json` | Evaluation metrics |
| `src/cli/train_maml.py` | Updated `_tasks()` function |
| `src/config/schema.py` | New `tasks_per_trace`, `dynamic_select` fields |
| `src/evaluation/task_diagnostics.py` | Task validity gate (new module) |

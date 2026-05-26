# Task Construction Evolution: Comprehensive Comparison

Date: 2026-05-26
Horizon: 100ms. All MAML: 1000 outer steps, mb=2, inner_lr=0.01.

## 100ms Horizon Results

### Adaptation Behavior Across Task Designs

| Experiment | MAML Zero-Shot | MAML Adapted (10-step, s=20) | Adapt. Gain | Sup. Zero-Shot | Gap Ratio |
|---|---|---|---|---|---|
| Fixed prefix (norm) | NMSE=0.593 | — | — | NMSE=0.101 | 5.9× |
| Multi-anchor (norm) | NMSE=0.236 | NMSE=0.230 | 2.7% | NMSE=0.100 | 2.3× |
| Multi-anchor (unnorm) | NMSE=0.136 | NMSE=0.122 | 10.0% | NMSE=0.045 | 3.0× |
| + Strided (unnorm) | NMSE=0.126 | NMSE=0.114 | 9.6% | NMSE=0.039 | 3.2× |

### Support-Size Sensitivity (10-step adaptation)

| Support Size | Fixed prefix | Multi-anchor (norm) | Multi-anchor (unnorm) | + Strided |
|---|---|---|---|---|
| 1 | — | 0.2310 | 0.1233 | 0.1150 |
| 3 | — | 0.2306 | 0.1231 | 0.1149 |
| 5 | — | 0.2303 | 0.1231 | 0.1145 |
| 10 | — | 0.2300 | 0.1226 | 0.1141 |
| 20 | 0.593 | 0.2299 | 0.1220 | 0.1139 |
| Δ(s=1→20) | — | 0.0011 | 0.0013 | 0.0011 |

Support-size curve is near-flat in ALL conditions.

## What Worked

1. **Multi-anchor + dynamic_select → 2.5× NMSE improvement.** The single biggest lever. Fixed-prefix task construction was starving MAML of training diversity. Increasing task coverage from 0.3% to 6.3% of available windows gave a dramatic improvement.

2. **Disabling normalization → 3.5× larger adaptation gain.** Raw amplitudes carry trace-specific scale information that z-score normalization removes. MAML can learn to adapt to trace-specific scales, creating a measurable (though still small) adaptation signal.

3. **Evaluation diagnostics (zero-shot baseline + step sweep) → clear separation of initialization vs adaptation.** The zero-shot baseline revealed that ~97% of MAML's performance comes from initialization quality, not from support-driven adaptation.

## What Didn't Work

1. **Support-size sensitivity never emerged.** In all conditions, increasing support from 1 to 20 examples changes NMSE by < 0.002. Consecutive 10ms-apart windows provide almost no additional information beyond the first example.

2. **Strided support (sp=10) didn't help adaptation.** Giving support windows 100ms spacing (reducing temporal redundancy) improved absolute MSE but didn't change the adaptation behavior — the gain is still driven by step count, not data quantity.

3. **Adaptation gain remains small even in best case.** The maximum gain is 10% (MSE reduction), achieved only with 10 inner-loop steps. The first adaptation step contributes almost nothing (< 1.5% gain in all conditions).

## Root Cause Analysis

The CSI amplitude prediction problem under the current setup is fundamentally **stationary** across traces and environments:

- Within a trace: p(y|x) is temporally stable (support and query have nearly identical distributions)
- Across traces: p(y|x) is nearly invariant (A/B/C are statistically very similar)
- The prediction mapping x→y is well-approximated by a shared function

Under these conditions:
- A shared predictor (supervised) solves the problem directly
- MAML learns the same shared predictor as its initialization (hence strong zero-shot)
- The inner loop can only improve by fitting trace-specific amplitude scales (hence small, step-driven gain)
- Support size doesn't matter because 1 example already captures the trace's scale

For MAML's "fast few-shot adaptation" to matter, the task needs **task-specific p(y|x)** — different tasks must require genuinely different prediction functions. This requires either:
- Cross-domain tasks (different environments/buildings/frequencies)
- Non-stationary prediction targets (predicting through channel state transitions)
- Task families with different structures (mixed horizons, contexts, noise models)

## Next Steps

1. **Cross-environment task families.** Mix environments within the same meta-training batch so MAML must learn to adapt to environment-specific channel characteristics.

2. **Synthetic toy data with controlled task diversity.** Verify MAML implementation on problems where adaptation is known to be necessary.

3. **Model capacity ablation.** Test whether a larger model would show more adaptation benefit (if the shared predictor can't fit all tasks, adaptation becomes necessary).

## Artifacts

| Path | Content |
|---|---|
| `configs/csi_bench_multianchor.yaml` | Multi-anchor config (baseline improvement) |
| `configs/csi_bench_multianchor_sweep.yaml` | Step sweep evaluation |
| `configs/csi_bench_unnorm.yaml` | Unnormalized experiment |
| `configs/csi_bench_strided.yaml` | Strided support experiment |
| `runs/csi_bench_multianchor/` | Multi-anchor checkpoints + metrics |
| `runs/csi_bench_multianchor_sweep/` | Step sweep metrics |
| `runs/csi_bench_unnorm/` | Unnormalized checkpoints + metrics |
| `runs/csi_bench_strided/` | Strided checkpoints + metrics |
| `report/csi_bench_multianchor_experiment.md` | Multi-anchor report |
| `report/csi_bench_adaptation_sweep.md` | Adaptation sweep report |
| `report/csi_bench_task_evolution.md` | This report |

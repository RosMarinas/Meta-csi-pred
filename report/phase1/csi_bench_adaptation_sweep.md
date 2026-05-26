# MAML Adaptation Step Sweep Report

Date: 2026-05-26
Config: `configs/csi_bench_multianchor_sweep.yaml`
Models: multi-anchor checkpoints from `runs/csi_bench_multianchor/`

## Sweep Grid

- Support sizes: [1, 3, 5, 10, 20]
- MAML adaptation steps: [0 (zero-shot), 1, 3, 5, 10]
- All other settings identical

## Core Finding: Initialization Dominates Adaptation

### MAML Zero-Shot vs Best Adapted

| Method | NMSE | MAE | Pearson |
|---|---|---|---|
| MAML zero-shot | 0.2364 | 0.5309 | 0.9014 |
| MAML adapted (steps=10, s=20) | 0.2299 | 0.5226 | 0.9037 |
| **Adaptation gain** | **-0.0065** | | |

**Adaptation improves NMSE by only 2.7% relative.** The meta-initialization is doing ~97% of the work.

### Full Sweep Matrix (NMSE)

| Support ↓ / Steps → | 0 (zero-shot) | 1 | 3 | 5 | 10 |
|---|---|---|---|---|---|
| 1 | 0.2364 | 0.2357 | 0.2345 | 0.2334 | 0.2310 |
| 3 | 0.2364 | 0.2357 | 0.2344 | 0.2332 | 0.2306 |
| 5 | 0.2364 | 0.2357 | 0.2343 | 0.2330 | 0.2303 |
| 10 | 0.2364 | 0.2356 | 0.2342 | 0.2329 | 0.2300 |
| 20 | 0.2364 | 0.2356 | 0.2342 | 0.2329 | 0.2299 |

### What This Table Says

1. **Horizontal axis (steps):** Going from 1→10 steps reduces NMSE by ~0.006. Adaptation steps have a small but measurable effect.

2. **Vertical axis (support size):** Going from s=1 to s=20 reduces NMSE by < 0.001. Support size doesn't matter at all.

3. **Zero-shot vs adapted gap:** The jump from zero-shot to 1-step adaptation is only 0.0007 NMSE. This means the **first gradient step contributes almost nothing** — the meta-initialization is already at a near-optimal point for the query loss.

### Comparison with Old Results (fixed prefix, s=10, steps=5)

| Metric | Old MAML | New MAML zero-shot | New MAML adapted |
|---|---|---|---|
| NMSE | 0.593 | 0.236 | 0.233 |
| Pearson | 0.651 | 0.901 | 0.903 |

The entire improvement from 0.593 → 0.236 comes from **better meta-initialization**, not from adaptation. The old task construction (fixed prefix, low coverage) prevented MAML from learning a good shared representation. Once that's fixed, MAML learns well — but adaptation still doesn't show up.

### For Reference: Supervised Baselines

| Method | NMSE |
|---|---|
| Supervised zero-shot | 0.1004 |
| Supervised finetuned (s=20) | 0.0972 |
| Finetune gain | -0.0032 (3.2%) |

Supervised finetuning also barely helps. The shared predictor from A+B already generalizes nearly perfectly to C.

## Diagnosis

The flat adaptation landscape has two contributing factors:

### 1. Support examples are nearly redundant

At 100Hz with 10ms stride, consecutive windows overlap heavily. 20 support examples cover only 200ms of data — effectively one correlated chunk, not 20 independent measurements. This explains why support-size doesn't matter: the "information content" saturates at 1 example.

### 2. guard_gap = 100 windows (~1 second) is large

Support and query are separated by a full second of CSI data. Under z-score normalization, the local statistics drift very little over this interval, so the support provides almost no signal about query-specific conditions. The mapping learned during meta-training already handles this stationary regime.

## Next Experiment: Reduce guard_gap

The hypothesis: a smaller guard_gap creates a tighter support→query coupling where:
- Support is more informative about query conditions
- Adaptation can exploit short-timescale dynamics
- Support-size sensitivity might emerge
- MAML adaptation steps should produce larger gains

Suggested config: `guard_gap: 5` instead of 100.

## Artifacts

| Path | Content |
|---|---|
| `configs/csi_bench_multianchor_sweep.yaml` | Sweep evaluation config |
| `runs/csi_bench_multianchor_sweep/metrics.json` | Full sweep metrics |
| `src/cli/evaluate.py` | Updated with MAML zero-shot + step sweep |

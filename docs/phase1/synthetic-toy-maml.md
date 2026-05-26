# Synthetic Toy MAML Demo

## Purpose

This is a tiny artificial-data demo for exercising the existing MAML path end to end. It is meant to show that the pipeline can prepare task-like synthetic traces, train the supervised and MAML checkpoints, and evaluate adaptation on held-out environment C.

This dataset is not a scientific result and should not be used to claim CSI prediction performance.

## Dataset Construction

The opt-in profile is `data.synthetic_profile: toy_maml_events`.

Default synthetic generation is unchanged. When the toy profile is enabled, `generate_synthetic_traces()` attaches one controlled event to every generated segment:

- `trend_shift`: a gradual additive amplitude ramp.
- `occlusion`: a multiplicative fade.

The event mechanisms are shared across environments A/B/C, while event type, start frame, duration, and magnitude vary by environment and segment. The variation is deterministic from the training seed, so repeated runs with the same config produce the same trace metadata and amplitudes.

The quick config is [configs/synthetic_toy_maml.yaml](../../configs/synthetic_toy_maml.yaml). It uses 8 segments per environment, 160 frames, 8 subcarriers, one 100 ms horizon, and small GRU/MAML settings so it runs quickly.

Example trace metadata from the current run:

```text
environment=A segment=segment-0
event_type=trend_shift
event_start_frame=46
event_duration=20
event_magnitude=0.25
synthetic_profile=toy_maml_events
```

## Why This Is Toy-Only

The event functions are hand-designed and low-dimensional. They do not model real CSI propagation, hardware effects, human motion, multi-path structure, or environment distribution shift. The split into A/B train and C held-out is only a convenient task-family proxy.

Use this only to validate code paths and presentation intuition. Any real CSI-Bench experiment should use a task-suitable subset workflow, not the full dataset, and should define tasks from real scenarios before training.

## Expected MAML Intuition

The toy profile creates repeated event mechanisms with changed parameters. In principle, MAML should learn an initialization that adapts quickly from a small support set when the query segment has a related event pattern.

For this tiny setup, that intuition is only illustrative. The current config uses a 10-frame, 100 ms horizon so persistence is less trivial than the original 1-frame smoke run, but the traces are still smooth enough that persistence remains a strong baseline.

## How To Run

```bash
uv run python -m src.cli.prepare_data --config configs/synthetic_toy_maml.yaml
uv run python -m src.cli.train_supervised --config configs/synthetic_toy_maml.yaml
uv run python -m src.cli.train_maml --config configs/synthetic_toy_maml.yaml
uv run python -m src.cli.evaluate --config configs/synthetic_toy_maml.yaml
```

The evaluation writes metrics to `runs/synthetic_toy_maml/metrics.json`.

## Current Observed Result

Commands run on 2026-05-25:

```bash
uv run python -m src.cli.prepare_data --config configs/synthetic_toy_maml.yaml
uv run python -m src.cli.train_supervised --config configs/synthetic_toy_maml.yaml
uv run python -m src.cli.train_maml --config configs/synthetic_toy_maml.yaml
uv run python -m src.cli.evaluate --config configs/synthetic_toy_maml.yaml
```

The run prepared 24 traces and produced both checkpoints:

- `runs/synthetic_toy_maml/checkpoints/supervised_horizon_10.pt`
- `runs/synthetic_toy_maml/checkpoints/maml_horizon_10.pt`

Observed 100 ms horizon metrics with support size 12:

| Method | MAE | MSE | NMSE | Pearson corr |
| --- | ---: | ---: | ---: | ---: |
| persistence | 1.1691 | 1.7592 | 0.3230 | 0.9740 |
| supervised zero-shot | 2.3854 | 6.9892 | 1.2833 | 0.7680 |
| supervised fine-tuned | 2.2807 | 6.4284 | 1.1803 | 0.7687 |
| MAML adapted | 1.9489 | 4.7014 | 0.8632 | 0.7593 |

MAML adapted beats the supervised fine-tuned baseline in this toy setting, but it does not beat persistence. The useful result is narrow: the opt-in toy profile can exercise synthetic event generation, processed-cache invalidation, checkpoint creation, MAML adaptation, and evaluation without requiring CSI-Bench conversion or long tuning.

## Limitations

- Only one 100 ms horizon is evaluated.
- Event metadata is controlled but simplistic.
- The current model and MAML step counts are deliberately tiny.
- The held-out C task is artificial and not evidence of real domain adaptation.
- Persistence remains strong because the synthetic traces are still smooth and low-dimensional.

## Transition To CSI-Bench

Future CSI-Bench work should not convert or train on the full dataset by default. Start with a task-suitable subset: choose a small set of scenarios, environments, or captures that define support/query tasks clearly, validate the adapter and cache behavior, then scale only after the task definition is stable.

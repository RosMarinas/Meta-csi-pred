from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from src.cli.prepare_data import load_or_prepare_traces
from src.cli.train_supervised import build_model, checkpoint_path, normalize_traces_for_training, prediction_horizon_ms, trace_windows
from src.config.schema import load_config, merge_default_config, save_config, validate_guard_gap
from src.data.traces import CsiTrace
from src.training.checkpoints import save_checkpoint
from src.training.meta_train import maml_meta_train


def _tasks(config: dict[str, Any], traces: list[CsiTrace]) -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []
    support_size = int(config["maml"]["support_size"])
    query_size = int(config["maml"]["query_size"])
    guard_gap = validate_guard_gap(config)
    needed = support_size + guard_gap + query_size
    for trace in traces:
        if trace.environment_id == "C":
            continue
        x_env, y_env = trace_windows(config, trace)
        if x_env.shape[0] < needed:
            continue
        tasks.append(
            {
                "task_id": f"{trace.source}/{trace.environment_id}/{trace.segment_id}",
                "support_X": x_env[:support_size],
                "support_y": y_env[:support_size],
                "query_X": x_env[support_size + guard_gap : support_size + guard_gap + query_size],
                "query_y": y_env[support_size + guard_gap : support_size + guard_gap + query_size],
            }
        )
    if not tasks:
        raise ValueError("no traces have enough windows for MAML support/query split")
    return tasks


def train_maml(config: dict[str, Any]) -> Path:
    traces = load_or_prepare_traces(config)
    traces, normalizer = normalize_traces_for_training(config, traces)
    tasks = _tasks(config, traces)
    model = build_model(config)
    history = maml_meta_train(
        model,
        tasks,
        num_outer_steps=int(config["maml"]["num_outer_steps"]),
        meta_batch_size=int(config["maml"]["meta_batch_size"]),
        inner_lr=float(config["maml"]["inner_lr"]),
        outer_lr=float(config["maml"]["outer_lr"]),
        inner_steps=int(config["maml"]["inner_steps"]),
        seed=int(config["training"]["seed"]),
        first_order=bool(config["maml"].get("first_order", True)),
    )

    ph_ms = prediction_horizon_ms(config)
    path = checkpoint_path(config, "maml")
    extra: dict[str, Any] = {
        "meta_history": history,
        "prediction_horizon_ms": ph_ms,
        "history_context_ms": config["data"].get("history_context_ms"),
        "sampling_rate_hz": config["data"].get("sampling_rate_hz"),
    }
    if normalizer is not None:
        extra["normalization"] = {
            "mean": normalizer.mean.tolist(),
            "std": normalizer.std.tolist(),
            "eps": normalizer.eps,
            "source": "train_environments",
        }
    save_checkpoint(path, model, config=config, extra=extra)
    save_config(Path(config["evaluation"]["output_dir"]) / "config.yaml", config)
    return path


def run(config_path: str | Path) -> Path:
    return train_maml(merge_default_config(load_config(config_path)))


def main() -> None:
    parser = argparse.ArgumentParser(description="Train first-order MAML smoke model.")
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    print(run(args.config))


if __name__ == "__main__":
    main()

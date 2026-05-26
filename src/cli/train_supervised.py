from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np

from src.cli.prepare_data import load_or_prepare_traces
from src.config.schema import load_config, merge_default_config, save_config
from src.data.normalization import ZScoreNormalizer, fit_zscore_normalizer
from src.data.traces import CsiTrace
from src.data.windows import make_supervised_windows
from src.models.predictors import build_predictor
from src.training.checkpoints import save_checkpoint
from src.training.supervised import train_supervised as train_supervised_loop


def build_model(config: dict[str, Any]):
    return build_predictor(config)


def trace_windows(config: dict[str, Any], trace: CsiTrace) -> tuple[np.ndarray, np.ndarray]:
    sampling_rate_hz = config["data"].get("sampling_rate_hz")
    dataset = make_supervised_windows(
        trace,
        int(config["data"]["history_window"]),
        int(config["data"]["prediction_horizon"]),
        sampling_rate_hz=sampling_rate_hz,
        history_context_ms=config["data"].get("history_context_ms"),
        prediction_horizon_ms=prediction_horizon_ms(config) if sampling_rate_hz is not None else None,
    )
    if len(dataset) == 0:
        raise ValueError(f"trace is too short for requested windows: {trace.environment_id}/{trace.segment_id}")
    return dataset.X.astype(np.float32), dataset.y.astype(np.float32)


def train_environment_ids(config: dict[str, Any]) -> set[str]:
    return {str(env) for env in config["data"]["environments"] if str(env) != "C"}


def normalize_traces_for_training(
    config: dict[str, Any],
    traces: list[CsiTrace],
) -> tuple[list[CsiTrace], ZScoreNormalizer | None]:
    if not bool(config.get("data", {}).get("normalize", True)):
        return traces, None

    train_envs = train_environment_ids(config)
    train_traces = [trace for trace in traces if trace.environment_id in train_envs]
    if not train_traces:
        raise ValueError("no training traces found for normalization")

    normalizer = fit_zscore_normalizer(train_traces)
    return [normalizer.transform_trace(trace) for trace in traces], normalizer


def supervised_arrays(config: dict[str, Any], traces: list[CsiTrace]) -> tuple[np.ndarray, np.ndarray]:
    train_envs = train_environment_ids(config)
    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    for trace in traces:
        if trace.environment_id not in train_envs:
            continue
        x_env, y_env = trace_windows(config, trace)
        xs.append(x_env)
        ys.append(y_env)
    if not xs:
        raise ValueError("no training traces found outside held-out environment C")
    return np.concatenate(xs), np.concatenate(ys)


def checkpoint_path(config: dict[str, Any], name: str = "supervised") -> Path:
    checkpoint_dir = Path(config["training"]["checkpoint_dir"])
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    horizon = config["data"].get("prediction_horizon", 1)
    return checkpoint_dir / f"{name}_horizon_{horizon}.pt"


def prediction_horizon_ms(config: dict[str, Any]) -> float:
    """Derive the prediction_horizon_ms used by the current config."""
    sr = float(config["data"].get("sampling_rate_hz", 100))
    ph = int(config["data"].get("prediction_horizon", 1))
    return ph * 1000.0 / sr


def train_supervised(config: dict[str, Any]) -> Path:
    traces = load_or_prepare_traces(config)
    traces, normalizer = normalize_traces_for_training(config, traces)
    x_train, y_train = supervised_arrays(config, traces)
    model = build_model(config)
    gradient_clip_norm = config["training"]["gradient_clip_norm"]
    history = train_supervised_loop(
        model,
        x_train,
        y_train,
        num_epochs=int(config["training"]["num_epochs"]),
        batch_size=int(config["training"]["batch_size"]),
        learning_rate=float(config["training"]["learning_rate"]),
        gradient_clip_norm=None if gradient_clip_norm is None else float(gradient_clip_norm),
        seed=int(config["training"]["seed"]),
    )

    ph_ms = prediction_horizon_ms(config)
    path = checkpoint_path(config)
    extra: dict[str, Any] = {
        "train_loss": history,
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
    return train_supervised(merge_default_config(load_config(config_path), config_path))


def main() -> None:
    parser = argparse.ArgumentParser(description="Train supervised GRU baseline.")
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    print(run(args.config))


if __name__ == "__main__":
    main()

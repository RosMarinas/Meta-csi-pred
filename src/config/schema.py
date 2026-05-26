from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import yaml


DEFAULT_CONFIG: dict[str, Any] = {
    "data": {
        "source": "synthetic",
        "processed_dir": "data/processed/synthetic_smoke",
        "synthetic_family": "regime_switching_v1",
        "sampling_rate_hz": 100,
        "history_context_ms": 100,
        "prediction_horizons_ms": [10, 20, 50, 100],
        # history_window and prediction_horizon are derived from the physical-time
        # fields above by derive_frame_params() during merge_default_config().
        "num_subcarriers": 64,
        "num_timesteps": 96,
        "segments_per_env": 2,
        "environments": ["A", "B", "C"],
        "normalize": True,
        "noise_std": 0.08,
        "temporal_amplitude": 0.8,
        "synthetic_num_channels": 16,
        "synthetic_future_steps": 8,
        # Phase 2A fields
        "feature_dim": 6,
        "target_type": "future_max_drop",
        "threshold": "per_trace_median",
        "background_sources": ["sub_Fan", "sub_Human", "sub_IRobot", "sub_Pet"],
        "num_regimes": 5,
        "support_sizes_eval": [1, 5, 10],
        "adaptation_steps_eval": [0, 1, 5],
    },
    "model": {
        "type": "gru",
        "hidden_size": 64,
        "num_layers": 1,
        "dropout": 0.0,
    },
    "training": {
        "seed": 0,
        "batch_size": 64,
        "learning_rate": 1e-3,
        "num_epochs": 5,
        "gradient_clip_norm": 1.0,
        "checkpoint_dir": "runs/synthetic_smoke/checkpoints",
    },
    "maml": {
        "meta_batch_size": 2,
        "support_size": 10,
        "query_size": 16,
        "inner_steps": 1,
        "inner_lr": 1e-2,
        "outer_lr": 1e-3,
        "num_outer_steps": 20,
        "first_order": True,
        "tasks_per_trace": 1,
        "dynamic_select": False,
        "support_spacing": 1,
    },
    "evaluation": {
        "support_sizes": [10, 20],
        "inner_steps": [1, 5],
        "guard_gap": 20,
        "output_dir": "runs/synthetic_smoke",
        "maml_adaptation_steps": 5,
        "supervised_finetune_steps": 5,
    },
}


def load_config(path: str | Path) -> dict[str, Any]:
    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as handle:
        if config_path.suffix.lower() == ".json":
            data = json.load(handle)
        elif config_path.suffix.lower() in {".yaml", ".yml"}:
            data = yaml.safe_load(handle) or {}
        else:
            raise ValueError(f"Unsupported config format: {config_path.suffix}")
    if not isinstance(data, dict):
        raise ValueError("config root must be a mapping")
    return data


def _merge_defaults(defaults: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    merged = copy.deepcopy(defaults)
    for key, value in config.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge_defaults(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def derive_frame_params(
    sampling_rate_hz: float,
    history_context_ms: float,
    prediction_horizons_ms: list[float],
) -> dict[str, Any]:
    """Derive frame-based parameters from physical-time parameters.

    Returns a dict with:
        frame_interval_ms (float): ms per frame at the given sampling rate.
        history_window (int): number of frames covering history_context_ms.
        prediction_horizons_frames (list[int]): frame counts for each
            prediction_horizon_ms; each value is at least 1.
    """
    frame_interval_ms = 1000.0 / sampling_rate_hz
    history_window = max(1, round(history_context_ms / frame_interval_ms))
    horizons_frames = [max(1, round(ms / frame_interval_ms)) for ms in prediction_horizons_ms]
    return {
        "frame_interval_ms": frame_interval_ms,
        "history_window": history_window,
        "prediction_horizons_frames": horizons_frames,
    }


def required_guard_gap(config: dict[str, Any]) -> int:
    data = config["data"]
    horizons = data.get("prediction_horizons_frames")
    if horizons:
        prediction_horizon = max(int(horizon) for horizon in horizons)
    else:
        prediction_horizon = int(data["prediction_horizon"])
    return int(data["history_window"]) + prediction_horizon


def validate_guard_gap(config: dict[str, Any]) -> int:
    guard_gap = int(config["evaluation"].get("guard_gap", 0))
    minimum = required_guard_gap(config)
    if guard_gap < minimum:
        raise ValueError(
            f"guard_gap must be at least history_window + prediction_horizon "
            f"({minimum}); got {guard_gap}"
        )
    return guard_gap


def merge_default_config(config: dict[str, Any], config_path: str | Path | None = None) -> dict[str, Any]:
    merged = _merge_defaults(DEFAULT_CONFIG, config)

    data = merged.get("data", {})
    sr = data.get("sampling_rate_hz")
    hctx = data.get("history_context_ms")
    phms = data.get("prediction_horizons_ms")
    if sr is not None and hctx is not None and phms is not None:
        derived = derive_frame_params(sr, hctx, phms)
        if "history_window" in data and int(data["history_window"]) != int(derived["history_window"]):
            raise ValueError(
                f"history_window must match history_context_ms/sampling_rate_hz "
                f"({derived['history_window']}); got {data['history_window']}"
            )
        if "prediction_horizons_frames" in data and list(data["prediction_horizons_frames"]) != list(derived["prediction_horizons_frames"]):
            raise ValueError(
                f"prediction_horizons_frames must match prediction_horizons_ms/sampling_rate_hz "
                f"({derived['prediction_horizons_frames']}); got {data['prediction_horizons_frames']}"
            )
        if "prediction_horizon" in data and int(data["prediction_horizon"]) != int(derived["prediction_horizons_frames"][0]):
            raise ValueError(
                f"prediction_horizon must match first derived prediction_horizons_ms frame "
                f"({derived['prediction_horizons_frames'][0]}); got {data['prediction_horizon']}"
            )
        data["frame_interval_ms"] = derived["frame_interval_ms"]
        data["history_window"] = derived["history_window"]
        data["prediction_horizons_frames"] = derived["prediction_horizons_frames"]
        if "prediction_horizon" not in data:
            data["prediction_horizon"] = derived["prediction_horizons_frames"][0]

    # Auto-derive output / checkpoint dirs from config filename when not
    # explicitly set, so every experiment gets its own unique directory.
    if config_path is not None:
        stem = Path(config_path).stem
        if merged["evaluation"]["output_dir"] == DEFAULT_CONFIG["evaluation"]["output_dir"]:
            merged["evaluation"]["output_dir"] = f"runs/{stem}"
        if merged["training"]["checkpoint_dir"] == DEFAULT_CONFIG["training"]["checkpoint_dir"]:
            merged["training"]["checkpoint_dir"] = f"runs/{stem}/checkpoints"
    return merged


def save_config(path: str | Path, config: dict[str, Any]) -> Path:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        if output_path.suffix.lower() == ".json":
            json.dump(config, handle, indent=2, sort_keys=True)
        elif output_path.suffix.lower() in {".yaml", ".yml"}:
            yaml.safe_dump(config, handle, sort_keys=False)
        else:
            raise ValueError(f"Unsupported config format: {output_path.suffix}")
    return output_path

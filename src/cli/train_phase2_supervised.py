"""Phase 2A supervised training CLI.

Trains a ScreeningGRU on Phase 2A episodes where each training sample is a
(history_window, feature_dim) window paired with a scalar risk target (e.g.
future_max_drop or threshold_crossing).

Usage:
    uv run python -m src.cli.train_phase2_supervised --config configs/phase2_event_train.yaml
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np

from src.cli.prepare_data import load_or_prepare_traces
from src.config.schema import load_config, merge_default_config, save_config
from src.evaluation.screening import build_screening_model
from src.evaluation.support_controls import (
    _window_features,
    extract_episodes_from_traces,
    filter_episodes_by_split,
)
from src.training.checkpoints import save_checkpoint
from src.training.supervised import train_supervised as train_supervised_loop


# ---------------------------------------------------------------------------
# Training-data helpers
# ---------------------------------------------------------------------------


def build_phase2a_training_data(
    episodes: list,
    history_window: int = 10,
    split: str | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract (history_window, feature_dim) -> scalar target pairs.

    For each episode, every frame index that has a pre-computed target value
    yields one training sample:
      - ``X``: feature window ending at that frame
      - ``y``: the pre-computed risk target for that frame

    Args:
        episodes: Phase 2A :class:`EpisodeData` objects.
        history_window: Number of history frames per windowed sample.

    Returns:
        ``(X, y)`` where ``X`` has shape ``(N, history_window, D)`` and
        ``y`` has shape ``(N, 1)`` to match the model output dimension.
    """
    X_list: list[np.ndarray] = []
    y_list: list[np.ndarray] = []
    for ep in filter_episodes_by_split(episodes, split):
        X_ep = _window_features(ep.features, ep.indices, history_window)
        X_list.append(X_ep)
        y_list.append(np.asarray(ep.targets, dtype=np.float64).ravel())

    if not X_list:
        raise ValueError("no training data could be extracted from episodes")

    y_flat = np.concatenate(y_list, axis=0).astype(np.float32)
    return (
        np.concatenate(X_list, axis=0).astype(np.float32),
        y_flat.reshape(-1, 1),  # (N, 1) to match model output dim
    )


# ---------------------------------------------------------------------------
# Checkpoint path
# ---------------------------------------------------------------------------


def checkpoint_path(config: dict[str, Any], name: str = "supervised") -> Path:
    checkpoint_dir = Path(config["training"]["checkpoint_dir"])
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    return checkpoint_dir / f"{name}_phase2.pt"


# ---------------------------------------------------------------------------
# Train orchestrator
# ---------------------------------------------------------------------------


def train_supervised(config: dict[str, Any]) -> Path:
    """Run Phase 2A supervised training end-to-end.

    Args:
        config: Merged experiment configuration.

    Returns:
        Path to the saved checkpoint.
    """
    traces = load_or_prepare_traces(config)
    episodes = extract_episodes_from_traces(traces)
    if not episodes:
        raise ValueError("no Phase 2A episodes found in traces")

    data_config = config.get("data", {})
    history_window = int(data_config.get("history_window", 10))

    X_train, y_train = build_phase2a_training_data(
        episodes, history_window=history_window, split="train",
    )

    model = build_screening_model(config)

    gradient_clip_norm = config["training"].get("gradient_clip_norm")
    target_type = str(data_config.get("target_type", "future_max_drop"))
    loss_history = train_supervised_loop(
        model,
        X_train,
        y_train,
        num_epochs=int(config["training"]["num_epochs"]),
        batch_size=int(config["training"]["batch_size"]),
        learning_rate=float(config["training"]["learning_rate"]),
        gradient_clip_norm=None if gradient_clip_norm is None else float(gradient_clip_norm),
        seed=int(config["training"]["seed"]),
        loss_name="bce" if target_type == "threshold_crossing" else "mse",
    )

    path = checkpoint_path(config)
    extra: dict[str, Any] = {
        "train_loss": loss_history,
        "num_episodes": len(episodes),
        "num_samples": len(X_train),
        "history_window": history_window,
    }
    save_checkpoint(path, model, config=config, extra=extra)
    save_config(Path(config["evaluation"]["output_dir"]) / "config.yaml", config)
    return path


def run(config_path: str | Path) -> Path:
    """Load config, merge defaults, and train."""
    return train_supervised(merge_default_config(load_config(config_path), config_path))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train Phase 2A supervised GRU on semi-synthetic episodes.",
    )
    parser.add_argument("--config", required=True, help="Path to experiment config YAML.")
    args = parser.parse_args()
    print(run(args.config))


if __name__ == "__main__":
    main()

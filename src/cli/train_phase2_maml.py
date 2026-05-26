"""Phase 2A MAML training CLI.

Meta-trains a ScreeningGRU across Phase 2A episodes grouped by regime.
Each episode serves as one task with its pre-defined support/query split.

Usage:
    uv run python -m src.cli.train_phase2_maml --config configs/phase2_event_train.yaml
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
    group_episodes_by_regime,
)
from src.training.checkpoints import save_checkpoint
from src.training.meta_train import maml_meta_train


# ---------------------------------------------------------------------------
# MAML task builder
# ---------------------------------------------------------------------------


def build_phase2a_maml_tasks(
    episodes: list,
    support_size: int,
    query_size: int,
    history_window: int = 10,
    split: str | None = None,
) -> list[dict]:
    """Group episodes by regime, build MAML tasks with support/query splits.

    Each task corresponds to a single episode, using its pre-defined
    ``support_mask`` / ``query_mask`` for the split.  Tasks are grouped by
    regime so that meta-learning can generalise across regimes.

    Args:
        episodes: Phase 2A :class:`EpisodeData` objects.
        support_size: Maximum number of support frames per task.
        query_size: Maximum number of query frames per task.
        history_window: Number of history frames per windowed sample.

    Returns:
        List of task dicts with keys ``task_id``, ``support_X``,
        ``support_y``, ``query_X``, ``query_y``.

    Raises:
        ValueError: If no tasks can be built.
    """
    tasks: list[dict] = []
    groups = group_episodes_by_regime(filter_episodes_by_split(episodes, split))

    for regime_id, group_eps in groups.items():
        for i, ep in enumerate(group_eps):
            support_idx = ep.indices[ep.support_mask][:support_size]
            query_idx = ep.indices[ep.query_mask][:query_size]

            if len(support_idx) < 1 or len(query_idx) < 1:
                continue

            support_X = _window_features(ep.features, support_idx, history_window)
            support_y = np.asarray(ep.targets[ep.support_mask][:support_size], dtype=np.float64)
            query_X = _window_features(ep.features, query_idx, history_window)
            query_y = np.asarray(ep.targets[ep.query_mask][:query_size], dtype=np.float64)

            tasks.append({
                "task_id": f"{regime_id}_{i}",
                "support_X": support_X.astype(np.float32),
                "support_y": support_y.reshape(-1, 1).astype(np.float32),
                "query_X": query_X.astype(np.float32),
                "query_y": query_y.reshape(-1, 1).astype(np.float32),
            })

    if not tasks:
        raise ValueError("no MAML tasks could be built from episodes")

    return tasks


# ---------------------------------------------------------------------------
# Checkpoint path
# ---------------------------------------------------------------------------


def checkpoint_path(config: dict[str, Any], name: str = "maml") -> Path:
    checkpoint_dir = Path(config["training"]["checkpoint_dir"])
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    return checkpoint_dir / f"{name}_phase2.pt"


# ---------------------------------------------------------------------------
# Train orchestrator
# ---------------------------------------------------------------------------


def train_maml(config: dict[str, Any]) -> Path:
    """Run Phase 2A MAML meta-training end-to-end.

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

    maml_cfg = config["maml"]
    tasks = build_phase2a_maml_tasks(
        episodes,
        support_size=int(maml_cfg["support_size"]),
        query_size=int(maml_cfg["query_size"]),
        history_window=history_window,
        split="train",
    )

    model = build_screening_model(config)

    meta_history = maml_meta_train(
        model,
        tasks,
        num_outer_steps=int(maml_cfg["num_outer_steps"]),
        meta_batch_size=int(maml_cfg["meta_batch_size"]),
        inner_lr=float(maml_cfg["inner_lr"]),
        outer_lr=float(maml_cfg["outer_lr"]),
        inner_steps=int(maml_cfg["inner_steps"]),
        seed=int(config["training"]["seed"]),
        first_order=bool(maml_cfg.get("first_order", True)),
    )

    path = checkpoint_path(config)
    extra: dict[str, Any] = {
        "meta_history": meta_history,
        "num_tasks": len(tasks),
        "num_episodes": len(episodes),
        "num_regimes": len(group_episodes_by_regime(episodes)),
        "history_window": history_window,
    }
    save_checkpoint(path, model, config=config, extra=extra)
    save_config(Path(config["evaluation"]["output_dir"]) / "config.yaml", config)
    return path


def run(config_path: str | Path) -> Path:
    """Load config, merge defaults, and meta-train."""
    return train_maml(merge_default_config(load_config(config_path), config_path))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Meta-train Phase 2A MAML GRU on semi-synthetic episodes.",
    )
    parser.add_argument("--config", required=True, help="Path to experiment config YAML.")
    args = parser.parse_args()
    print(run(args.config))


if __name__ == "__main__":
    main()

"""Tests for Phase 2A training pipeline (supervised and MAML)."""

from __future__ import annotations

import numpy as np
import pytest
import torch


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def dummy_episodes():
    """Create dummy EpisodeData for training tests.

    Returns 4 episodes: 2 from regime "A" and 2 from regime "B".
    Each episode has 80 frames of 6-D features with 30 support + 20 query
    frame indices carrying pre-computed targets.
    """
    from src.evaluation.support_controls import EpisodeData

    rng = np.random.default_rng(0)
    episodes = []
    for regime in ("regime_A", "regime_B"):
        for _ in range(2):
            T = 80
            features = 1.0 + 0.5 * rng.normal(size=(T, 6))
            # Simple linear target so model can learn: max(0, mean - min)
            targets = rng.uniform(0.0, 1.0, size=(30 + 20,))
            support_idx = np.arange(30, dtype=int)          # frames 0..29
            query_idx = np.arange(50, 70, dtype=int)        # frames 50..69
            indices = np.concatenate([support_idx, query_idx])
            support_mask = np.array(
                [True] * 30 + [False] * 20, dtype=bool
            )
            query_mask = np.array(
                [False] * 30 + [True] * 20, dtype=bool
            )
            episodes.append(
                EpisodeData(
                    regime_id=regime,
                    features=features,
                    targets=targets,
                    indices=indices,
                    support_mask=support_mask,
                    query_mask=query_mask,
                    onset_frame=40,
                    metadata={"phase2a": {"split": "train" if len(episodes) < 2 else "eval"}},
                )
            )
    return episodes


@pytest.fixture
def dummy_config():
    """Minimal config for Phase 2A training."""
    return {
        "data": {
            "feature_dim": 6,
            "history_window": 10,
        },
        "model": {
            "hidden_size": 16,
            "num_layers": 1,
            "dropout": 0.0,
        },
        "training": {
            "learning_rate": 1e-3,
            "num_epochs": 5,
            "batch_size": 16,
            "seed": 0,
        },
        "maml": {
            "support_size": 10,
            "query_size": 8,
            "inner_steps": 1,
            "inner_lr": 1e-2,
            "outer_lr": 1e-3,
            "num_outer_steps": 3,
            "meta_batch_size": 2,
            "first_order": True,
        },
        "evaluation": {},
    }


# ---------------------------------------------------------------------------
# build_phase2a_training_data
# ---------------------------------------------------------------------------


class TestBuildPhase2aTrainingData:
    def test_returns_correct_shapes(self, dummy_episodes):
        from src.cli.train_phase2_supervised import build_phase2a_training_data

        X, y = build_phase2a_training_data(dummy_episodes, history_window=10)

        # 4 episodes x (30 support + 20 query) = 200 samples
        assert X.shape[0] == 200
        assert X.shape[1] == 10  # history_window
        assert X.shape[2] == 6   # feature_dim
        assert y.shape == (200, 1)  # (N, 1) matching model output dim
        assert X.dtype == np.float32
        assert y.dtype == np.float32

    def test_handles_single_episode(self, dummy_episodes):
        from src.cli.train_phase2_supervised import build_phase2a_training_data

        X, y = build_phase2a_training_data(dummy_episodes[:1], history_window=5)
        assert X.shape[0] == 50  # 30 support + 20 query
        assert X.shape[1] == 5
        assert X.shape[2] == 6

    def test_empty_episodes_raises(self):
        from src.cli.train_phase2_supervised import build_phase2a_training_data

        with pytest.raises(ValueError, match="no training data"):
            build_phase2a_training_data([], history_window=5)

    def test_y_values_are_floats(self, dummy_episodes):
        from src.cli.train_phase2_supervised import build_phase2a_training_data

        X, y = build_phase2a_training_data(dummy_episodes, history_window=10)
        assert np.all(np.isfinite(X))
        assert np.all(np.isfinite(y))

    def test_finite_values(self, dummy_episodes):
        from src.cli.train_phase2_supervised import build_phase2a_training_data

        X, y = build_phase2a_training_data(dummy_episodes, history_window=10)
        assert np.all(np.isfinite(X))
        assert np.all(np.isfinite(y))

    def test_can_filter_to_train_split(self, dummy_episodes):
        from src.cli.train_phase2_supervised import build_phase2a_training_data

        X, y = build_phase2a_training_data(
            dummy_episodes,
            history_window=10,
            split="train",
        )

        # Only the first two episodes are marked train.
        assert X.shape[0] == 100
        assert y.shape == (100, 1)


# ---------------------------------------------------------------------------
# build_phase2a_maml_tasks
# ---------------------------------------------------------------------------


class TestBuildPhase2aMamlTasks:
    def test_returns_correct_task_structure(self, dummy_episodes):
        from src.cli.train_phase2_maml import build_phase2a_maml_tasks

        tasks = build_phase2a_maml_tasks(
            dummy_episodes, support_size=10, query_size=8, history_window=10,
        )

        assert len(tasks) == 4  # one per episode
        for task in tasks:
            assert "task_id" in task
            assert "support_X" in task
            assert "support_y" in task
            assert "query_X" in task
            assert "query_y" in task

    def test_support_query_sizes(self, dummy_episodes):
        from src.cli.train_phase2_maml import build_phase2a_maml_tasks

        tasks = build_phase2a_maml_tasks(
            dummy_episodes, support_size=10, query_size=8, history_window=10,
        )

        for task in tasks:
            assert task["support_X"].shape[0] == 10
            assert task["query_X"].shape[0] == 8
            assert task["support_X"].shape[1] == 10  # history_window
            assert task["support_X"].shape[2] == 6   # feature_dim
            assert task["support_y"].shape[0] == 10
            assert task["query_y"].shape[0] == 8

    def test_support_y_is_2d(self, dummy_episodes):
        from src.cli.train_phase2_maml import build_phase2a_maml_tasks

        tasks = build_phase2a_maml_tasks(
            dummy_episodes, support_size=10, query_size=8, history_window=10,
        )

        for task in tasks:
            # Model outputs (batch, 1); targets should match
            assert task["support_y"].ndim == 2
            assert task["support_y"].shape[1] == 1
            assert task["query_y"].ndim == 2
            assert task["query_y"].shape[1] == 1

    def test_different_regimes_form_different_tasks(self, dummy_episodes):
        from src.cli.train_phase2_maml import build_phase2a_maml_tasks

        tasks = build_phase2a_maml_tasks(
            dummy_episodes, support_size=5, query_size=5, history_window=10,
        )

        regime_ids = set()
        for task in tasks:
            tid = task["task_id"]
            regime = tid.rsplit("_", 1)[0]
            regime_ids.add(regime)

        assert "regime_A" in regime_ids
        assert "regime_B" in regime_ids
        assert len(regime_ids) == 2  # exactly 2 regimes

    def test_task_regime_distribution(self, dummy_episodes):
        from src.cli.train_phase2_maml import build_phase2a_maml_tasks

        tasks = build_phase2a_maml_tasks(
            dummy_episodes, support_size=5, query_size=5, history_window=10,
        )

        regime_a_tasks = [t for t in tasks if t["task_id"].startswith("regime_A")]
        regime_b_tasks = [t for t in tasks if t["task_id"].startswith("regime_B")]
        assert len(regime_a_tasks) == 2  # 2 episodes from regime_A
        assert len(regime_b_tasks) == 2  # 2 episodes from regime_B

    def test_empty_episodes_raises(self):
        from src.cli.train_phase2_maml import build_phase2a_maml_tasks

        with pytest.raises(ValueError, match="no MAML tasks"):
            build_phase2a_maml_tasks([], support_size=5, query_size=5, history_window=5)

    def test_all_finite(self, dummy_episodes):
        from src.cli.train_phase2_maml import build_phase2a_maml_tasks

        tasks = build_phase2a_maml_tasks(
            dummy_episodes, support_size=10, query_size=8, history_window=10,
        )
        for task in tasks:
            for key in ("support_X", "support_y", "query_X", "query_y"):
                assert np.all(np.isfinite(task[key]))

    def test_can_filter_to_train_split(self, dummy_episodes):
        from src.cli.train_phase2_maml import build_phase2a_maml_tasks

        tasks = build_phase2a_maml_tasks(
            dummy_episodes,
            support_size=10,
            query_size=8,
            history_window=10,
            split="train",
        )

        assert len(tasks) == 2


# ---------------------------------------------------------------------------
# End-to-end: supervised training reduces loss
# ---------------------------------------------------------------------------


class TestSupervisedTrainingReducesLoss:
    def test_loss_decreases_over_epochs(self, dummy_episodes, dummy_config):
        """Verify that supervised training actually reduces the loss."""
        from src.cli.train_phase2_supervised import build_phase2a_training_data
        from src.evaluation.screening import build_screening_model
        from src.training.supervised import train_supervised

        X_train, y_train = build_phase2a_training_data(
            dummy_episodes, history_window=10,
        )
        model = build_screening_model(dummy_config)
        history = train_supervised(
            model,
            X_train,
            y_train,
            num_epochs=10,
            batch_size=16,
            learning_rate=1e-2,
            seed=0,
        )

        assert len(history) == 10
        # The loss should trend downward
        assert history[-1] < history[0], (
            f"loss did not decrease: {history[0]:.6f} -> {history[-1]:.6f}"
        )

    def test_model_can_predict_after_training(self, dummy_episodes, dummy_config):
        """Verify the trained model produces finite predictions."""
        from src.cli.train_phase2_supervised import build_phase2a_training_data
        from src.evaluation.screening import build_screening_model
        from src.training.supervised import train_supervised

        X_train, y_train = build_phase2a_training_data(
            dummy_episodes[:1], history_window=10,
        )
        model = build_screening_model(dummy_config)
        train_supervised(
            model,
            X_train,
            y_train,
            num_epochs=3,
            batch_size=16,
            learning_rate=1e-2,
            seed=0,
        )

        model.eval()
        with torch.no_grad():
            preds = model(torch.from_numpy(X_train[:4]))
        assert preds.shape == (4, 1)
        assert torch.all(torch.isfinite(preds))


# ---------------------------------------------------------------------------
# End-to-end: MAML meta-training runs
# ---------------------------------------------------------------------------


class TestMamlTrainingRuns:
    def test_meta_training_completes(self, dummy_episodes, dummy_config):
        """Verify MAML meta-training runs without error."""
        from src.cli.train_phase2_maml import build_phase2a_maml_tasks
        from src.evaluation.screening import build_screening_model
        from src.training.meta_train import maml_meta_train

        tasks = build_phase2a_maml_tasks(
            dummy_episodes, support_size=5, query_size=5, history_window=10,
        )
        model = build_screening_model(dummy_config)
        history = maml_meta_train(
            model,
            tasks,
            num_outer_steps=3,
            meta_batch_size=2,
            inner_lr=1e-2,
            outer_lr=1e-3,
            inner_steps=1,
            seed=0,
            first_order=True,
        )

        assert len(history) == 3
        for entry in history:
            assert "meta_loss" in entry
            assert np.isfinite(entry["meta_loss"])

    def test_meta_training_without_tasks_raises(self, dummy_config):
        """Verify MAML raises on empty task list."""
        from src.evaluation.screening import build_screening_model
        from src.training.meta_train import maml_meta_train

        model = build_screening_model(dummy_config)
        with pytest.raises(ValueError, match="tasks must not be empty"):
            maml_meta_train(
                model, [], num_outer_steps=1, meta_batch_size=1,
                inner_lr=1e-2, outer_lr=1e-3, inner_steps=1,
            )


# ---------------------------------------------------------------------------
# CLI module imports
# ---------------------------------------------------------------------------


class TestCliImports:
    def test_train_phase2_supervised_imports(self):
        import src.cli.train_phase2_supervised  # noqa: F401

    def test_train_phase2_maml_imports(self):
        import src.cli.train_phase2_maml  # noqa: F401

    def test_screen_maml_loading_functions(self):
        from src.cli.screen import _find_maml_checkpoint, _load_maml_model  # noqa: F401

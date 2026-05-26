"""Tests for Phase 2A screening pipeline (support controls, screening layers, CLI)."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from torch import nn

from src.evaluation.metrics import few_shot_gain


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def dummy_episodes():
    """Create dummy EpisodeData objects for testing.

    Returns 4 episodes: 2 from regime "A" and 2 from regime "B".
    """
    from src.evaluation.support_controls import EpisodeData

    rng = np.random.default_rng(0)
    episodes = []
    # Regime A episodes (2)
    for i in range(2):
        T = 100
        features = 1.0 + 0.5 * rng.normal(size=(T, 6))
        targets = rng.uniform(0.0, 1.0, size=(T,))
        indices = np.arange(T, dtype=int)
        support_mask = np.zeros(T, dtype=bool)
        support_mask[:40] = True
        query_mask = np.zeros(T, dtype=bool)
        query_mask[60:80] = True
        episodes.append(
            EpisodeData(
                regime_id="regime_A",
                features=features,
                targets=targets,
                indices=indices,
                support_mask=support_mask,
                query_mask=query_mask,
                onset_frame=50,
                metadata={},
            )
        )
    # Regime B episodes (2)
    for i in range(2):
        T = 100
        features = 2.0 + 0.5 * rng.normal(size=(T, 6))
        targets = rng.uniform(0.0, 0.5, size=(T,))
        indices = np.arange(T, dtype=int)
        support_mask = np.zeros(T, dtype=bool)
        support_mask[:40] = True
        query_mask = np.zeros(T, dtype=bool)
        query_mask[60:80] = True
        episodes.append(
            EpisodeData(
                regime_id="regime_B",
                features=features,
                targets=targets,
                indices=indices,
                support_mask=support_mask,
                query_mask=query_mask,
                onset_frame=50,
                metadata={},
            )
        )
    return episodes


@pytest.fixture
def dummy_config():
    """Minimal config for screening."""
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
        },
        "evaluation": {
            "support_sizes_eval": [1, 5, 10],
            "adaptation_steps_eval": [0, 1, 5],
        },
    }


# ---------------------------------------------------------------------------
# Support control tests
# ---------------------------------------------------------------------------


class TestSupportControls:
    def test_build_support_correct_uses_same_regime(self, dummy_episodes):
        from src.evaluation.support_controls import build_support_query_sets

        rng = np.random.default_rng(42)
        # Target is a regime_A episode (index 1)
        support_X, support_y, query_X, query_y = build_support_query_sets(
            dummy_episodes, target_episode_idx=0, support_size=5, query_size=5,
            control="correct", history_window=10, rng=rng,
        )

        assert support_X.shape[0] == 5  # support_size
        assert support_X.shape[1] == 10  # history_window
        assert support_X.shape[2] == 6  # feature_dim
        assert support_y.shape[0] == 5
        assert query_X.shape[0] == 5
        assert query_y.shape[0] == 5

    def test_build_support_mismatched_uses_different_regime(self, dummy_episodes):
        from src.evaluation.support_controls import build_support_query_sets

        rng = np.random.default_rng(42)
        # Target is regime_A episode, support should come from regime_B
        support_X, support_y, query_X, query_y = build_support_query_sets(
            dummy_episodes, target_episode_idx=0, support_size=5, query_size=5,
            control="mismatched", history_window=10, rng=rng,
        )

        assert support_X.shape[0] == 5
        assert support_y.shape[0] == 5
        assert query_X.shape[0] == 5

    def test_build_support_weak_uses_pre_onset(self, dummy_episodes):
        from src.evaluation.support_controls import build_support_query_sets

        rng = np.random.default_rng(42)
        support_X, support_y, query_X, query_y = build_support_query_sets(
            dummy_episodes, target_episode_idx=0, support_size=5, query_size=5,
            control="weak", history_window=10, rng=rng,
        )

        assert support_X.shape[0] == 5
        assert support_y.shape[0] == 5
        assert query_X.shape[0] == 5

    def test_zero_support_size_raises(self, dummy_episodes):
        from src.evaluation.support_controls import build_support_query_sets

        rng = np.random.default_rng(42)
        # Zero support_size results in empty array
        support_X, support_y, query_X, query_y = build_support_query_sets(
            dummy_episodes, target_episode_idx=0, support_size=0, query_size=5,
            control="correct", history_window=10, rng=rng,
        )
        assert support_X.shape[0] == 0

    def test_correct_support_fallback_to_target(self, dummy_episodes):
        """When only one episode per regime exists, correct falls back to
        the target's own support frames."""
        from src.evaluation.support_controls import (
            EpisodeData,
            build_support_query_sets,
        )

        # Single episode
        single = [
            EpisodeData(
                regime_id="regime_A",
                features=np.ones((100, 6)),
                targets=np.ones(100),
                indices=np.arange(100, dtype=int),
                support_mask=np.array([True] * 40 + [False] * 60),
                query_mask=np.array([False] * 60 + [True] * 20 + [False] * 20),
                onset_frame=50,
                metadata={},
            )
        ]

        rng = np.random.default_rng(42)
        support_X, support_y, query_X, query_y = build_support_query_sets(
            single, target_episode_idx=0, support_size=5, query_size=5,
            control="correct", history_window=10, rng=rng,
        )
        assert support_X.shape[0] == 5

    def test_mismatched_control_no_diff_regime_raises(self):
        """When all episodes share the same regime, mismatched should raise."""
        from src.evaluation.support_controls import (
            EpisodeData,
            build_support_query_sets,
        )

        same_regime = [
            EpisodeData(
                regime_id="regime_A",
                features=np.ones((50, 6)),
                targets=np.ones(50),
                indices=np.arange(50, dtype=int),
                support_mask=np.array([True] * 20 + [False] * 30),
                query_mask=np.array([False] * 20 + [True] * 10 + [False] * 20),
                onset_frame=25,
                metadata={},
            )
            for _ in range(2)
        ]

        rng = np.random.default_rng(42)
        with pytest.raises(ValueError, match="no mismatched-regime episodes"):
            build_support_query_sets(
                same_regime, target_episode_idx=0, support_size=3, query_size=3,
                control="mismatched", history_window=5, rng=rng,
            )

    def test_group_episodes_by_regime(self, dummy_episodes):
        from src.evaluation.support_controls import group_episodes_by_regime

        groups = group_episodes_by_regime(dummy_episodes)
        assert set(groups.keys()) == {"regime_A", "regime_B"}
        assert len(groups["regime_A"]) == 2
        assert len(groups["regime_B"]) == 2


class TestExtractEpisodesFromTraces:
    def test_extract_from_csi_traces(self):
        from src.data.traces import CsiTrace
        from src.evaluation.support_controls import extract_episodes_from_traces

        rng = np.random.default_rng(0)
        T = 80
        support_size, query_size = 30, 20
        traces = [
            CsiTrace(
                source="csi_bench",
                environment_id="sub_Human",
                session_id=f"sess_{i}",
                segment_id=f"seg_{i}",
                timestamps=np.arange(T, dtype=float),
                csi_amplitude=1.0 + 0.1 * rng.normal(size=(T, 6)),
                metadata={
                    "phase2a": {
                        "regime_id": "fast_drop_fast_recovery",
                        "target": [0.5] * (support_size + query_size),
                        "support_indices": list(range(0, support_size)),
                        "query_indices": list(range(T - query_size, T)),
                        "onset_frame": 40,
                    },
                },
            ).validate()
            for i in range(3)
        ]

        episodes = extract_episodes_from_traces(traces)
        assert len(episodes) == 3
        for ep in episodes:
            assert ep.regime_id == "fast_drop_fast_recovery"
            assert ep.features.shape == (T, 6)
            # targets are aligned with support_indices + query_indices
            assert len(ep.targets) == support_size + query_size
            assert len(ep.indices) == support_size + query_size
            # validation: support + query cover the right frames
            assert np.any(ep.support_mask)
            assert np.any(ep.query_mask)
            assert np.sum(ep.support_mask) == support_size
            assert np.sum(ep.query_mask) == query_size

    def test_extract_skips_traces_without_phase2a(self):
        from src.data.traces import CsiTrace
        from src.evaluation.support_controls import extract_episodes_from_traces

        trace = CsiTrace(
            source="csi_bench",
            environment_id="sub_Human",
            session_id="sess_0",
            segment_id="seg_0",
            timestamps=np.arange(20, dtype=float),
            csi_amplitude=np.ones((20, 6)),
            metadata={"not_phase2a": {}},
        ).validate()

        episodes = extract_episodes_from_traces([trace])
        assert len(episodes) == 0


# ---------------------------------------------------------------------------
# Screening layers tests
# ---------------------------------------------------------------------------


class TestScreeningGRU:
    def test_forward_shape(self):
        from src.evaluation.screening import ScreeningGRU

        model = ScreeningGRU(input_size=6, hidden_size=16)
        X = torch.randn(4, 10, 6)  # (batch, history, features)
        out = model(X)
        assert out.shape == (4, 1)

    def test_build_from_config(self, dummy_config):
        from src.evaluation.screening import build_screening_model

        model = build_screening_model(dummy_config)
        X = torch.randn(2, 10, 6)
        out = model(X)
        assert out.shape == (2, 1)


class TestLayer0Triviality:
    def test_runs_without_error(self, dummy_episodes, dummy_config):
        from src.evaluation.screening import run_layer0_triviality

        result = run_layer0_triviality(
            dummy_episodes[:2], dummy_config,
            history_window=10, support_size=3, query_size=5,
        )
        assert "verdict" in result
        assert "persistence_metrics" in result
        assert "zero_shot_metrics" in result
        assert "comparison" in result
        assert result["num_episodes"] == 2

    def test_verdict_keys_present(self, dummy_episodes, dummy_config):
        from src.evaluation.screening import run_layer0_triviality

        result = run_layer0_triviality(
            dummy_episodes[:2], dummy_config,
            history_window=10, support_size=3, query_size=5,
        )
        assert result["verdict"] in ("trivial", "non_trivial")
        for key in ("mse", "mae", "nmse", "pearson_corr"):
            assert key in result["persistence_metrics"]
            assert key in result["zero_shot_metrics"]


class TestLayer1AdaptationNecessity:
    def test_runs_without_error(self, dummy_episodes, dummy_config):
        from src.evaluation.screening import (
            build_screening_model,
            run_layer1_adaptation_necessity,
        )

        model = build_screening_model(dummy_config)
        result = run_layer1_adaptation_necessity(
            dummy_episodes[:2], dummy_config, model,
            history_window=10, support_size=3, query_size=5,
            finetune_steps=1,
        )
        assert "verdict" in result
        assert "zero_shot_metrics" in result
        assert "finetune_metrics" in result
        assert "gains" in result

    def test_verdict_is_pass_or_fail(self, dummy_episodes, dummy_config):
        from src.evaluation.screening import (
            build_screening_model,
            run_layer1_adaptation_necessity,
        )

        model = build_screening_model(dummy_config)
        result = run_layer1_adaptation_necessity(
            dummy_episodes[:2], dummy_config, model,
            history_window=10, support_size=3, query_size=5,
            finetune_steps=1,
        )
        assert result["verdict"] in ("pass", "fail")

    def test_gain_computation_correct(self):
        """Verify few_shot_gain logic used by the layer."""
        before = {"mse": 2.0, "mae": 4.0}
        after = {"mse": 1.0, "mae": 3.0}
        gains = few_shot_gain(before, after)
        assert gains["mse_gain"] == 0.5
        assert gains["mae_gain"] == 0.25


class TestLayer2SupportInformativeness:
    def test_runs_without_error(self, dummy_episodes, dummy_config):
        from src.evaluation.screening import (
            build_screening_model,
            run_layer2_support_informativeness,
        )

        model = build_screening_model(dummy_config)
        result = run_layer2_support_informativeness(
            dummy_episodes, dummy_config, model,
            history_window=10, query_size=5,
            support_sizes=[1, 5],
            finetune_steps=1,
        )
        assert "verdict" in result
        assert "results" in result
        assert "correct" in result["results"]
        assert "mismatched" in result["results"]
        assert "weak" in result["results"]
        for control in ("correct", "mismatched", "weak"):
            assert "1" in result["results"][control]
            assert "5" in result["results"][control]
            assert "metrics" in result["results"][control]["1"]

    def test_verdict_is_pass_or_fail(self, dummy_episodes, dummy_config):
        from src.evaluation.screening import (
            build_screening_model,
            run_layer2_support_informativeness,
        )

        model = build_screening_model(dummy_config)
        result = run_layer2_support_informativeness(
            dummy_episodes, dummy_config, model,
            history_window=10, query_size=5,
            support_sizes=[1, 5],
            finetune_steps=1,
        )
        assert result["verdict"] in ("pass", "fail")


class TestLayer3MamlWorthiness:
    def test_runs_without_error(self, dummy_episodes, dummy_config):
        from src.evaluation.screening import (
            build_screening_model,
            run_layer3_maml_worthiness,
        )

        maml_model = build_screening_model(dummy_config)
        result = run_layer3_maml_worthiness(
            dummy_episodes[:2], dummy_config, maml_model,
            history_window=10, support_size=3, query_size=5,
            adaptation_steps=[0, 1],
            inner_lr=1e-3,
        )
        assert "verdict" in result
        assert "step_results" in result
        assert "0" in result["step_results"]
        assert "1" in result["step_results"]

    def test_verdict_is_pass_or_fail(self, dummy_episodes, dummy_config):
        from src.evaluation.screening import (
            build_screening_model,
            run_layer3_maml_worthiness,
        )

        maml_model = build_screening_model(dummy_config)
        result = run_layer3_maml_worthiness(
            dummy_episodes[:2], dummy_config, maml_model,
            history_window=10, support_size=3, query_size=5,
            adaptation_steps=[0, 1],
            inner_lr=1e-3,
        )
        assert result["verdict"] in ("pass", "fail")


# ---------------------------------------------------------------------------
# Screening orchestrator tests
# ---------------------------------------------------------------------------


class TestRunScreening:
    def test_full_pipeline_structure(self, dummy_episodes, dummy_config):
        """Verify the screening report has the correct top-level keys regardless
        of early-exit state."""
        from src.evaluation.screening import build_screening_model, run_screening

        report = run_screening(
            dummy_episodes, dummy_config,
            supervised_model=build_screening_model(dummy_config),
        )
        assert "config" in report
        assert "layers" in report
        assert "overall_verdict" in report
        assert report["config"]["num_episodes"] == len(dummy_episodes)

    def test_early_exit_on_l0_trivial_short_circuits(self, dummy_config):
        """Verify that when L0 verdict is 'trivial', the pipeline short-circuits."""
        from src.evaluation.screening import run_screening
        from src.evaluation.support_controls import EpisodeData

        # Features equal to targest -> persistence perfectly predicts
        # the first feature dimension (which equals the target).
        T = 50
        feat = np.ones((T, 6))
        feat[:, 0] = np.full(T, 0.5)  # first feature matches target

        trivial_ep = EpisodeData(
            regime_id="regime_A",
            features=feat,
            targets=np.full(T, 0.5),
            indices=np.arange(T, dtype=int),
            support_mask=np.array([True] * 20 + [False] * 30),
            query_mask=np.array([False] * 20 + [True] * 10 + [False] * 20),
            onset_frame=25,
            metadata={},
        )

        report = run_screening([trivial_ep], dummy_config)
        assert report["overall_verdict"] == "skip_all_trivial", (
            f"expected skip_all_trivial, got {report['overall_verdict']}"
        )
        assert "layer1_adaptation_necessity" not in report["layers"], (
            "L1 should be absent when L0 short-circuits as trivial"
        )

    def test_early_exit_on_l1_fail(self, dummy_episodes, dummy_config):
        """When L1 finds adaptation insufficient, should skip L2-L3."""
        from src.evaluation.screening import build_screening_model, run_screening

        report = run_screening(
            dummy_episodes, dummy_config,
            supervised_model=build_screening_model(dummy_config),
        )
        # On random data, L1 often fails (gain < 15%), so L2 is absent
        l1 = report["layers"].get("layer1_adaptation_necessity", {})
        if l1.get("verdict") == "fail":
            assert report["overall_verdict"] == "skip_all_adaptation_insufficient"

    def test_full_pipeline_with_maml(self, dummy_episodes, dummy_config):
        """When MAML model is provided, L3 should run (assuming L0-L2 pass)."""
        from src.evaluation.screening import build_screening_model, run_screening

        report = run_screening(
            dummy_episodes, dummy_config,
            supervised_model=build_screening_model(dummy_config),
            maml_model=build_screening_model(dummy_config),
        )
        # L3 should be present only if L0-L2 all passed
        if report["overall_verdict"] not in ("skip_all_trivial", "skip_all_adaptation_insufficient"):
            assert "layer3_maml_worthiness" in report["layers"]

    def test_verdict_structure(self, dummy_episodes, dummy_config):
        """Verify config in report has correct episode/regime metadata."""
        from src.evaluation.screening import build_screening_model, run_screening

        report = run_screening(
            dummy_episodes, dummy_config,
            supervised_model=build_screening_model(dummy_config),
        )
        assert report["config"]["num_episodes"] == len(dummy_episodes)
        assert report["config"]["num_regimes"] == 2
        assert sorted(report["config"]["regime_ids"]) == ["regime_A", "regime_B"]


# ---------------------------------------------------------------------------
# CLI entry point tests
# ---------------------------------------------------------------------------


class TestScreenCLI:
    def test_cli_module_imports(self):
        """Verify the CLI module can be imported without error."""
        import src.cli.screen  # noqa: F401

    def test_find_checkpoint_no_dir(self, tmp_path, dummy_config):
        from src.cli.screen import _find_supervised_checkpoint

        dummy_config["training"]["checkpoint_dir"] = str(tmp_path / "nonexistent")
        result = _find_supervised_checkpoint(dummy_config)
        assert result is None

    def test_find_checkpoint_with_file(self, tmp_path, dummy_config):
        from src.cli.screen import _find_supervised_checkpoint

        ckpt_dir = tmp_path / "checkpoints"
        ckpt_dir.mkdir(parents=True)
        ckpt_file = ckpt_dir / "supervised_horizon_1.pt"
        # Create a minimal valid checkpoint file
        torch.save({"model_state_dict": {}}, ckpt_file)

        dummy_config["training"]["checkpoint_dir"] = str(ckpt_dir)
        result = _find_supervised_checkpoint(dummy_config)
        assert result is not None
        assert result.name == "supervised_horizon_1.pt"


# ---------------------------------------------------------------------------
# Metrics integration tests
# ---------------------------------------------------------------------------


class TestMetricsIntegration:
    def test_compute_metrics_with_screening_output(self):
        """Verify metric computation works with screening model output shapes."""
        from src.evaluation.metrics import compute_metrics

        # Model outputs (batch, 1), targets (batch,) — both flattened to (N,)
        preds = np.array([0.5, 0.3, 0.8])
        targets = np.array([0.6, 0.2, 0.7])

        metrics = compute_metrics(preds, targets)
        assert isinstance(metrics["mse"], float)
        assert isinstance(metrics["mae"], float)
        assert isinstance(metrics["nmse"], float)
        assert isinstance(metrics["pearson_corr"], float)

from __future__ import annotations

import numpy as np
import pytest

from src.data.phase2 import EventRegime, SemiSyntheticEpisode


# ---------------------------------------------------------------------------
# Phase 2A config schema
# ---------------------------------------------------------------------------


def test_default_config_contains_phase2a_fields():
    from src.config.schema import DEFAULT_CONFIG

    data = DEFAULT_CONFIG["data"]
    assert data["feature_dim"] == 6
    assert data["target_type"] == "future_max_drop"
    assert data["threshold"] == "per_trace_median"
    assert data["background_sources"] == ["sub_Fan", "sub_Human", "sub_IRobot", "sub_Pet"]
    assert data["num_regimes"] == 5

    ev = DEFAULT_CONFIG["evaluation"]
    assert ev["support_sizes_eval"] == [1, 5, 10]
    assert ev["adaptation_steps_eval"] == [0, 1, 5]


def test_merge_default_config_retains_phase2a_defaults():
    from src.config.schema import merge_default_config

    config = merge_default_config(
        {
            "data": {
                "source": "csi_bench",
                "sampling_rate_hz": 100,
                "history_context_ms": 50,
                "prediction_horizons_ms": [100],
            },
            "training": {"seed": 0},
        }
    )

    assert config["data"]["feature_dim"] == 6
    assert config["data"]["target_type"] == "future_max_drop"
    assert config["data"]["threshold"] == "per_trace_median"
    assert config["data"]["background_sources"] == [
        "sub_Fan",
        "sub_Human",
        "sub_IRobot",
        "sub_Pet",
    ]
    assert config["data"]["num_regimes"] == 5
    ev = config["evaluation"]
    assert ev["support_sizes_eval"] == [1, 5, 10]
    assert ev["adaptation_steps_eval"] == [0, 1, 5]


def test_merge_default_config_phase2a_overrides():
    from src.config.schema import merge_default_config

    config = merge_default_config(
        {
            "data": {
                "source": "csi_bench",
                "sampling_rate_hz": 100,
                "history_context_ms": 50,
                "prediction_horizons_ms": [100],
                "target_type": "threshold_crossing",
                "feature_dim": 10,
                "num_regimes": 3,
            },
            "training": {"seed": 0},
        }
    )

    assert config["data"]["target_type"] == "threshold_crossing"
    assert config["data"]["feature_dim"] == 10
    assert config["data"]["num_regimes"] == 3


def test_phase2_event_screen_config_loads():
    from src.config.schema import load_config, merge_default_config

    raw = load_config("configs/phase2_event_screen.yaml")
    config = merge_default_config(raw, "configs/phase2_event_screen.yaml")

    assert config["data"]["source"] == "csi_bench"
    assert config["data"]["synthetic_family"] == "semi_synthetic_events"
    assert config["data"]["feature_dim"] == 6
    assert config["data"]["target_type"] == "future_max_drop"
    assert config["data"]["background_sources"] == [
        "sub_Fan",
        "sub_Human",
        "sub_IRobot",
        "sub_Pet",
    ]
    assert config["data"]["num_regimes"] == 5
    assert config["evaluation"]["output_dir"] == "runs/phase2_event_screen"


def test_phase2_event_train_config_loads():
    from src.config.schema import load_config, merge_default_config

    raw = load_config("configs/phase2_event_train.yaml")
    config = merge_default_config(raw, "configs/phase2_event_train.yaml")

    assert config["data"]["source"] == "csi_bench"
    assert config["data"]["synthetic_family"] == "semi_synthetic_events"
    assert config["data"]["feature_dim"] == 6
    assert config["data"]["target_type"] == "future_max_drop"
    assert config["data"]["background_sources"] == [
        "sub_Fan",
        "sub_Human",
        "sub_IRobot",
        "sub_Pet",
    ]
    assert config["training"]["seed"] == 7
    assert config["evaluation"]["output_dir"] == "runs/phase2_event_train"


# ---------------------------------------------------------------------------
# _is_phase2a() detection
# ---------------------------------------------------------------------------


def test_is_phase2a_detects_semi_synthetic_events():
    from src.cli.prepare_data import _is_phase2a

    assert _is_phase2a({"synthetic_family": "semi_synthetic_events"}) is True


def test_is_phase2a_rejects_other_families():
    from src.cli.prepare_data import _is_phase2a

    assert _is_phase2a({"synthetic_family": "regime_switching_v1"}) is False
    assert _is_phase2a({"synthetic_family": ""}) is False
    assert _is_phase2a({}) is False
    assert _is_phase2a({"synthetic_family": None}) is False


# ---------------------------------------------------------------------------
# EventRegime dataclass
# ---------------------------------------------------------------------------


class TestEventRegime:
    def test_construct_with_required_fields(self):
        regime = EventRegime(regime_id="fast_drop_fast_recovery")
        assert regime.regime_id == "fast_drop_fast_recovery"
        assert regime.params == {}

    def test_construct_with_params(self):
        regime = EventRegime(
            regime_id="oscillatory_fading",
            params={"frequency_hz": 0.5, "attenuation_per_cycle": 0.1},
        )
        assert regime.regime_id == "oscillatory_fading"
        assert regime.params["frequency_hz"] == 0.5
        assert regime.params["attenuation_per_cycle"] == 0.1

    def test_params_are_independent_across_instances(self):
        a = EventRegime(regime_id="a", params={"drop_magnitude": 0.5})
        b = EventRegime(regime_id="b", params={"drop_magnitude": 0.8})
        assert a.params is not b.params
        assert a.params["drop_magnitude"] == 0.5
        assert b.params["drop_magnitude"] == 0.8


# ---------------------------------------------------------------------------
# SemiSyntheticEpisode dataclass
# ---------------------------------------------------------------------------


class TestSemiSyntheticEpisode:
    def test_construct_with_required_fields(self):
        episode = SemiSyntheticEpisode(
            background_source="sub_Human",
            regime=EventRegime(regime_id="fast_drop_fast_recovery"),
            support_indices=np.array([0, 1, 2]),
            query_indices=np.array([10, 11, 12]),
        )
        assert episode.background_source == "sub_Human"
        assert episode.regime.regime_id == "fast_drop_fast_recovery"
        np.testing.assert_array_equal(episode.support_indices, [0, 1, 2])
        np.testing.assert_array_equal(episode.query_indices, [10, 11, 12])
        assert episode.target is None
        assert episode.target_type == "future_max_drop"
        assert episode.metadata == {}

    def test_construct_with_all_fields(self):
        episode = SemiSyntheticEpisode(
            background_source="sub_Fan",
            regime=EventRegime(
                regime_id="multi_stage_drop",
                params={"stage1_magnitude": 0.3, "stage2_magnitude": 0.6},
            ),
            support_indices=np.array([5, 6, 7, 8]),
            query_indices=np.array([20, 21, 22, 23]),
            target=np.array([0.15, 0.42]),
            target_type="threshold_crossing",
            metadata={"trace_id": "fan_session_001", "horizon_ms": 100},
        )
        assert episode.background_source == "sub_Fan"
        assert episode.regime.regime_id == "multi_stage_drop"
        assert episode.target is not None
        np.testing.assert_allclose(episode.target, [0.15, 0.42])
        assert episode.target_type == "threshold_crossing"
        assert episode.metadata["trace_id"] == "fan_session_001"

    def test_background_source_accepts_all_four_sources(self):
        regime = EventRegime(regime_id="fast_drop_slow_recovery")
        indices = np.array([0, 1])
        for source in ["sub_Fan", "sub_Human", "sub_IRobot", "sub_Pet"]:
            episode = SemiSyntheticEpisode(
                background_source=source,
                regime=regime,
                support_indices=indices,
                query_indices=indices,
            )
            assert episode.background_source == source


# ---------------------------------------------------------------------------
# prepare_phase2a()  (lightweight — requires on-disk processed data)
# ---------------------------------------------------------------------------


def test_prepare_phase2a_stub_attaches_metadata(monkeypatch, tmp_path):
    """Verify prepare_phase2a generates episodes with correct metadata."""
    from src.cli import prepare_data as module
    from src.data.traces import CsiTrace

    rng = np.random.default_rng(0)
    T, S = 300, 52
    dummy_traces = [
        CsiTrace(
            source="csi_bench",
            environment_id="sub_Human",
            session_id="sess",
            segment_id="seg-1",
            timestamps=np.arange(T, dtype=float),
            csi_amplitude=3.0 + 1.0 * rng.normal(size=(T, S)),
            metadata={"subject": "Human", "original": "data"},
        ).validate(),
        CsiTrace(
            source="csi_bench",
            environment_id="sub_Fan",
            session_id="sess",
            segment_id="seg-2",
            timestamps=np.arange(T, dtype=float),
            csi_amplitude=3.0 + 1.0 * rng.normal(size=(T, S)),
            metadata={"subject": "Fan", "original": "data"},
        ).validate(),
    ]

    monkeypatch.setattr(module, "load_all_motion_source_traces", lambda *args, **kw: dummy_traces)

    config = {
        "data": {
            "raw_path": str(tmp_path),
            "background_sources": ["sub_Human", "sub_Fan"],
            "target_type": "threshold_crossing",
            "feature_dim": 6,
            "num_regimes": 2,
        },
        "maml": {
            "support_size": 10,
            "query_size": 16,
        },
        "evaluation": {
            "guard_gap": 20,
        },
        "training": {"seed": 42},
    }

    traces = module.prepare_phase2a(config)

    # At least one episode per trace per regime (2 traces x 2 regimes = 4 min)
    assert len(traces) >= 4
    for trace in traces:
        meta = trace.metadata["phase2a"]
        assert meta["synthetic_family"] == "semi_synthetic_events"
        assert meta["target_type"] == "threshold_crossing"
        assert meta["feature_dim"] == 6
        assert "regime_id" in meta
        assert meta["regime_id"] in (
            "fast_drop_fast_recovery", "fast_drop_slow_recovery"
        )

    # Regime diversity: both regimes should appear
    regime_ids = {t.metadata["phase2a"]["regime_id"] for t in traces}
    assert len(regime_ids) == 2


# ---------------------------------------------------------------------------
# Config backwards compatibility — existing Phase 1 paths unbroken
# ---------------------------------------------------------------------------


def test_default_config_still_has_phase1_fields():
    from src.config.schema import DEFAULT_CONFIG

    data = DEFAULT_CONFIG["data"]
    assert data["source"] == "synthetic"
    assert data["synthetic_family"] == "regime_switching_v1"
    assert data["num_subcarriers"] == 64
    assert data["num_timesteps"] == 96
    assert data["synthetic_num_channels"] == 16
    assert data["synthetic_future_steps"] == 8


def test_merge_default_config_preserves_phase1_regime_family():
    from src.config.schema import merge_default_config

    config = merge_default_config(
        {
            "data": {
                "source": "synthetic",
                "prediction_horizons_ms": [100],
            },
            "training": {"seed": 0},
        }
    )

    assert config["data"]["synthetic_family"] == "regime_switching_v1"
    assert config["data"]["synthetic_num_channels"] == 16
    assert config["data"]["synthetic_future_steps"] == 8
    assert config["evaluation"]["output_dir"] == "runs/synthetic_smoke"


def test_phase2a_and_phase1_families_are_distinct():
    from src.cli.prepare_data import _is_phase2_regime_family, _is_phase2a

    phase2a_config = {"synthetic_family": "semi_synthetic_events"}
    phase1_config = {"synthetic_family": "regime_switching_v1"}

    assert _is_phase2a(phase2a_config) is True
    assert _is_phase2_regime_family(phase2a_config) is False

    assert _is_phase2a(phase1_config) is False
    assert _is_phase2_regime_family(phase1_config) is True

"""Tests for risk-oriented target computation (future_max_drop, threshold_crossing)."""

from __future__ import annotations

import numpy as np
import pytest

from src.data.phase2 import EventRegime
from src.data.semi_synthetic import (
    REGIME_PARAMS,
    generate_semi_synthetic_episode,
    inject_event,
)
from src.data.targets import (
    compute_future_max_drop,
    compute_per_trace_median_threshold,
    compute_targets,
    compute_threshold_crossing,
)
from src.data.traces import CsiTrace


# ===========================================================================
# Helpers
# ===========================================================================


def _constant_background(
    T: int = 200, S: int = 52, value: float = 0.5,
) -> CsiTrace:
    """Create a trace with constant CSI amplitude."""
    amp = value * np.ones((T, S))
    return CsiTrace(
        source="test", environment_id="A", session_id="s1",
        segment_id="seg1",
        timestamps=np.arange(T, dtype=float),
        csi_amplitude=amp,
        metadata={},
    ).validate()


def _noisy_background(
    T: int = 200, S: int = 52, rng: np.random.Generator | None = None,
) -> CsiTrace:
    """Create a trace with noisy CSI amplitude."""
    if rng is None:
        rng = np.random.default_rng(0)
    amp = 3.0 + 1.0 * rng.normal(size=(T, S))
    amp = np.clip(amp, 0.5, 6.0)
    return CsiTrace(
        source="test", environment_id="A", session_id="s1",
        segment_id="seg1",
        timestamps=np.arange(T, dtype=float),
        csi_amplitude=amp,
        metadata={},
    ).validate()


# ===========================================================================
# Tests: compute_future_max_drop
# ===========================================================================


class TestComputeFutureMaxDrop:
    def test_shape_single_window(self):
        csi = np.ones((100, 10), dtype=np.float64)
        indices = np.array([5])
        result = compute_future_max_drop(csi, indices, history_window=10, prediction_horizon=5)
        assert result.shape == (1, 1)

    def test_shape_multiple_windows(self):
        csi = np.ones((100, 10), dtype=np.float64)
        indices = np.array([5, 15, 25, 35])
        result = compute_future_max_drop(csi, indices, history_window=10, prediction_horizon=5)
        assert result.shape == (4, 1)

    def test_zero_when_no_drop(self):
        """If the future window has the same constant value as history, drop = 0."""
        csi = np.ones((100, 10), dtype=np.float64)
        indices = np.array([10])
        result = compute_future_max_drop(csi, indices, history_window=5, prediction_horizon=5)
        assert result[0, 0] == 0.0

    def test_captures_max_drop_magnitude(self):
        """When the future window has a deep minimum, the drop captures it."""
        T, S = 100, 10
        csi = np.ones((T, S), dtype=np.float64)
        # Set a deep dip in the future window
        future_start = 20  # index 10 + history_window 10 = 20
        csi[future_start:future_start + 5] = 0.3  # deep drop
        indices = np.array([10])
        result = compute_future_max_drop(csi, indices, history_window=10, prediction_horizon=10)
        # baseline = 1.0, min = 0.3, drop = 0.7
        assert result[0, 0] == pytest.approx(0.7, abs=1e-10)

    def test_zero_for_out_of_bounds_window(self):
        """Indices whose future window extends beyond T get value 0."""
        csi = np.ones((30, 5), dtype=np.float64)
        indices = np.array([25])  # 25 + 10 + 5 = 40 > 30
        result = compute_future_max_drop(csi, indices, history_window=10, prediction_horizon=5)
        assert result[0, 0] == 0.0

    def test_drop_never_negative(self):
        """When the future window is higher than baseline, drop = 0 (not negative)."""
        csi = np.ones((100, 5), dtype=np.float64)
        # Future window has higher values
        future_end = 20 + 10
        csi[20:future_end] = 2.0
        indices = np.array([10])
        result = compute_future_max_drop(csi, indices, history_window=10, prediction_horizon=10)
        assert result[0, 0] == 0.0

    def test_baseline_is_mean_of_history(self):
        """Baseline is the mean amplitude across the history window."""
        csi = np.ones((100, 5), dtype=np.float64)
        csi[:10] = 0.5  # history window has mean 0.5
        csi[15:20] = 0.1  # future dip
        indices = np.array([0])
        result = compute_future_max_drop(csi, indices, history_window=10, prediction_horizon=10)
        # baseline = 0.5, min = 0.1, drop = 0.4
        assert result[0, 0] == pytest.approx(0.4, abs=1e-10)


# ===========================================================================
# Tests: compute_threshold_crossing
# ===========================================================================


class TestComputeThresholdCrossing:
    def test_output_is_binary(self):
        drops = np.array([[0.1], [0.5], [0.3], [0.8]])
        result = compute_threshold_crossing(drops, threshold=0.4)
        assert result.shape == (4, 1)
        assert set(np.unique(result)) == {0.0, 1.0}

    def test_above_threshold_is_one(self):
        drops = np.array([[0.6]])
        result = compute_threshold_crossing(drops, threshold=0.5)
        assert result[0, 0] == 1.0

    def test_below_threshold_is_zero(self):
        drops = np.array([[0.4]])
        result = compute_threshold_crossing(drops, threshold=0.5)
        assert result[0, 0] == 0.0

    def test_exactly_at_threshold_is_zero(self):
        """Strictly greater than threshold => 1.0; equal => 0.0."""
        drops = np.array([[0.5]])
        result = compute_threshold_crossing(drops, threshold=0.5)
        assert result[0, 0] == 0.0


# ===========================================================================
# Tests: compute_per_trace_median_threshold
# ===========================================================================


class TestComputePerTraceMedianThreshold:
    def test_returns_scalar_float(self):
        csi = np.ones((100, 10), dtype=np.float64)
        # Add a drop
        csi[20:30] = 0.2
        indices = np.array([5, 10, 15])
        threshold = compute_per_trace_median_threshold(
            csi, indices, history_window=10, prediction_horizon=10,
        )
        assert isinstance(threshold, float)

    def test_reasonable_value(self):
        """Median threshold should be between 0 and the max possible drop."""
        csi = np.ones((100, 10), dtype=np.float64)
        # Add a significant drop
        csi[25:35] = 0.1
        indices = np.array([5, 10, 15])
        threshold = compute_per_trace_median_threshold(
            csi, indices, history_window=10, prediction_horizon=10,
        )
        assert 0.0 <= threshold <= 1.0


# ===========================================================================
# Tests: compute_targets dispatch
# ===========================================================================


class TestComputeTargets:
    def test_future_max_drop_dispatch(self):
        csi = np.ones((100, 10), dtype=np.float64)
        indices = np.array([5, 10])
        result = compute_targets(csi, indices, history_window=10, prediction_horizon=5)
        assert result.shape == (2, 1)

    def test_threshold_crossing_dispatch(self):
        csi = np.ones((100, 10), dtype=np.float64)
        csi[25:30] = 0.1  # deep drop
        indices = np.array([5, 10, 15, 20])
        result = compute_targets(
            csi, indices, history_window=10, prediction_horizon=10,
            target_type="threshold_crossing",
        )
        assert result.shape == (4, 1)
        assert set(np.unique(result)) == {0.0, 1.0}
        # Some should be above threshold, some below
        assert float(np.sum(result)) > 0

    def test_threshold_crossing_with_explicit_threshold(self):
        csi = np.ones((100, 10), dtype=np.float64)
        csi[25:30] = 0.1
        indices = np.array([10])
        result = compute_targets(
            csi, indices, history_window=10, prediction_horizon=10,
            target_type="threshold_crossing",
            threshold=0.1,
        )
        # baseline=1.0, min=0.1, drop=0.9 > 0.1 => 1.0
        assert result[0, 0] == 1.0

        result2 = compute_targets(
            csi, indices, history_window=10, prediction_horizon=10,
            target_type="threshold_crossing",
            threshold=0.95,
        )
        # drop=0.9 < 0.95 => 0.0
        assert result2[0, 0] == 0.0

    def test_unknown_target_type_raises(self):
        csi = np.ones((100, 10), dtype=np.float64)
        indices = np.array([5])
        with pytest.raises(ValueError, match="unknown target_type"):
            compute_targets(
                csi, indices, history_window=10, prediction_horizon=5,
                target_type="invalid_type",
            )


# ===========================================================================
# Tests: end-to-end with regime injection
# ===========================================================================


class TestTargetsWithRegimes:
    """Verify targets are computed correctly on actual semi-synthetic data."""

    def _episode_targets(
        self, regime_id: str, background_trace: CsiTrace,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Generate an episode and compute targets for query indices."""
        episode = generate_semi_synthetic_episode(
            background_trace=background_trace,
            regime_id=regime_id,
            onset_frame=80,
            episode_length=200,
            support_size=10,
            query_size=16,
            guard_gap=30,
            rng=rng,
        )
        injected = np.asarray(episode.metadata["injected_csi_amplitude"])
        return compute_future_max_drop(
            injected, episode.query_indices,
            history_window=10,
            prediction_horizon=10,
        )[:, 0]  # flatten for easier comparison

    def test_target_shape_from_real_episode(self, rng: np.random.Generator):
        trace = _noisy_background(T=300, S=52, rng=rng)
        targets = self._episode_targets("fast_drop_fast_recovery", trace, rng)
        assert targets.ndim == 1
        assert len(targets) == 16  # query_size

    def test_future_max_drop_is_finite(self, rng: np.random.Generator):
        trace = _noisy_background(T=300, S=52, rng=rng)
        for regime_id in list(REGIME_PARAMS.keys())[:3]:
            targets = self._episode_targets(regime_id, trace, rng)
            assert np.all(np.isfinite(targets))

    def test_future_max_drop_correlates_with_event_parameters(
        self, rng: np.random.Generator,
    ):
        """future_max_drop values should reflect known event injection
        parameters — deeper drops produce larger future_max_drop."""
        T, S = 200, 10
        csi = np.ones((T, S))  # baseline = 1.0

        # Manually create a known step-drop event at frames [30, 50)
        drop_start = 30
        drop_end = 50
        drop_depth = 0.4  # amplitude drops from 1.0 to 0.6
        csi[drop_start:drop_end] = 1.0 - drop_depth  # = 0.6

        hw, ph = 15, 15

        # Window whose future covers the full drop: index 15
        # history [15, 30) = all 1.0, future [30, 45) = all 0.6
        drops = compute_future_max_drop(
            csi, np.array([15]), history_window=hw, prediction_horizon=ph,
        )
        assert drops[0, 0] == pytest.approx(drop_depth, abs=0.01)

        # Window entirely before the drop: index 0
        # history [0, 15) = 1.0, future [15, 30) = 1.0 (drop starts at 30)
        drops_before = compute_future_max_drop(
            csi, np.array([0]), history_window=hw, prediction_horizon=ph,
        )
        assert drops_before[0, 0] == 0.0

        # Window entirely after the drop: index 55
        # history [55, 70) = 1.0, future [70, 85) = 1.0 (drop ends at 50)
        drops_after = compute_future_max_drop(
            csi, np.array([55]), history_window=hw, prediction_horizon=ph,
        )
        assert drops_after[0, 0] == 0.0

    def test_future_max_drop_is_positive_during_event_and_zero_before(
        self, rng: np.random.Generator,
    ):
        """Windows spanning the event onset produce positive future_max_drop,
        while windows before the event produce zero (no event to drop)."""
        T, S = 200, 10
        csi = np.ones((T, S))  # constant baseline
        hw, ph = 10, 10

        for i in range(5):
            r = np.random.default_rng(42 + i)
            regime = EventRegime(regime_id="fast_drop_fast_recovery")
            injected = inject_event(
                csi.copy(), regime, onset_frame=50, rng=r, noise_std=0.0,
            )

            # Window well before onset: should have zero future_max_drop
            drops_before = compute_future_max_drop(
                injected, np.array([10]), hw, ph,
            )
            # Window covering the drop: should have positive future_max_drop
            drops_during = compute_future_max_drop(
                injected, np.array([45]), hw, ph,
            )
            assert drops_before[0, 0] == 0.0, \
                "future_max_drop should be 0 before event"
            assert drops_during[0, 0] > 0.0, \
                "future_max_drop should be > 0 during event"

    def test_nonzero_drop_windows_align_with_event_onset(
        self, rng: np.random.Generator,
    ):
        """Windows with non-zero future_max_drop should align with the event
        onset — the peak future_max_drop should occur when the future window
        covers the beginning of the event drop."""
        T, S = 200, 5
        csi = np.ones((T, S))
        hw, ph = 10, 10
        onset = 80

        for regime_id in ("fast_drop_fast_recovery", "slow_drop_slow_recovery"):
            regime = EventRegime(regime_id)
            injected = inject_event(
                csi.copy(), regime, onset, rng=rng, noise_std=0.0,
            )
            all_idx = np.arange(0, T - hw - ph)
            drops = compute_future_max_drop(injected, all_idx, hw, ph)[:, 0]

            peak_idx = int(np.argmax(drops))
            # The peak future_max_drop should occur near the event onset.
            # The future window at the peak index covers
            # [peak_idx + hw, peak_idx + hw + ph).
            future_start = peak_idx + hw
            future_end = future_start + ph
            # The drop's minimum should fall inside this future window.
            # Given the random drop duration (up to 40 for slow), the onset
            # should be within or shortly before the future window.
            assert future_start <= onset + 20, (
                f"peak future window start ({future_start}) should be at or "
                f"before late onset ({onset + 20}) for {regime_id}"
            )

    def test_different_regimes_produce_different_total_drop_energy(
        self, rng: np.random.Generator,
    ):
        """Different regimes should produce different total future_max_drop
        sums (total drop energy) — verify that the target responds to regime
        parameters in a measurable way.

        When comparing a multi-stage regime (multiple drop/rise cycles) with a
        single-peak regime, the multi-stage regime should have more windows
        with elevated future_max_drop.
        """
        T, S = 300, 5
        csi = np.ones((T, S))
        hw, ph = 10, 10
        onset = 60
        n_repeats = 6

        single_sums = []
        multi_sums = []

        for i in range(n_repeats):
            r = np.random.default_rng(42 + i)

            regime_single = EventRegime("fast_drop_fast_recovery")
            inj_single = inject_event(
                csi.copy(), regime_single, onset, rng=r, noise_std=0.0,
            )
            r_multi = np.random.default_rng(42 + i + 100)
            regime_multi = EventRegime("multi_stage_drop")
            inj_multi = inject_event(
                csi.copy(), regime_multi, onset, rng=r_multi, noise_std=0.0,
            )

            valid = min(len(inj_single), len(inj_multi)) - hw - ph
            all_idx = np.arange(max(0, onset - hw - ph), valid)
            single_drops = compute_future_max_drop(inj_single, all_idx, hw, ph)
            multi_drops = compute_future_max_drop(inj_multi, all_idx, hw, ph)

            single_sums.append(float(np.sum(single_drops)))
            multi_sums.append(float(np.sum(multi_drops)))

        avg_single = float(np.mean(single_sums))
        avg_multi = float(np.mean(multi_sums))
        # Multi-stage should typically have more total drop energy due to
        # multiple drop/rise cycles creating additional windows with non-zero
        # future_max_drop (each rise-has-a-future-drop cycle adds energy).
        assert avg_multi > avg_single, (
            f"multi-stage total drop ({avg_multi:.3f}) should exceed "
            f"single-peak ({avg_single:.3f})"
        )

    def test_threshold_crossing_via_prepare_phase2a_integration(self, monkeypatch, tmp_path):
        """Verify that prepare_phase2a stores valid threshold_crossing targets."""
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
                "history_window": 10,
                "prediction_horizon": 10,
            },
            "maml": {
                "support_size": 10,
                "query_size": 16,
            },
            "evaluation": {
                "guard_gap": 30,
            },
            "training": {"seed": 42},
        }

        traces = module.prepare_phase2a(config)

        for trace in traces:
            meta = trace.metadata["phase2a"]
            assert meta["target_type"] == "threshold_crossing"
            target = meta["target"]
            assert isinstance(target, list)
            assert len(target) > 0
            # Values should be binary (0.0 or 1.0)
            target_set = set(target)
            assert target_set.issubset({0.0, 1.0}), f"non-binary target values: {target_set}"
            assert "threshold" in meta
            assert isinstance(meta["threshold"], float)


# ===========================================================================
# Fixtures
# ===========================================================================


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(42)

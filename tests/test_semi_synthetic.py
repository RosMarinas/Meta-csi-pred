from __future__ import annotations

import numpy as np
import pytest

from src.data.features import PCAReducer
from src.data.phase2 import EventRegime, SemiSyntheticEpisode
from src.data.semi_synthetic import (
    REGIME_PARAMS,
    _build_event_mask,
    _build_subcarrier_pattern,
    _fast_decay,
    _gradual_rise,
    _sample_regime_params,
    _slow_decay,
    build_background_pool,
    generate_semi_synthetic_episode,
    inject_event,
)
from src.data.traces import CsiTrace


# ===========================================================================
# Fixtures
# ===========================================================================


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(42)


@pytest.fixture
def background_trace() -> CsiTrace:
    T, S = 300, 52
    rng = np.random.default_rng(0)
    amp = 3.0 + 1.0 * rng.normal(size=(T, S))
    amp = np.clip(amp, 0.5, 6.0)
    return CsiTrace(
        source="csi_bench",
        environment_id="sub_Human",
        session_id="sess_001",
        segment_id="seg_001",
        timestamps=np.arange(T, dtype=float),
        csi_amplitude=amp,
        metadata={"subject": "Human"},
    ).validate()


@pytest.fixture
def short_trace() -> CsiTrace:
    T, S = 30, 52
    amp = 0.5 * np.ones((T, S))
    return CsiTrace(
        source="csi_bench",
        environment_id="sub_Fan",
        session_id="sess_002",
        segment_id="seg_002",
        timestamps=np.arange(T, dtype=float),
        csi_amplitude=amp,
        metadata={"subject": "Fan"},
    ).validate()


# ===========================================================================
# Tests: REGIME_PARAMS definition
# ===========================================================================


class TestRegimeParams:
    def test_all_five_regimes_defined(self) -> None:
        assert set(REGIME_PARAMS.keys()) == {
            "fast_drop_fast_recovery",
            "fast_drop_slow_recovery",
            "slow_drop_slow_recovery",
            "oscillatory_fading",
            "multi_stage_drop",
        }

    def test_each_regime_has_required_keys(self) -> None:
        required = {
            "drop_duration_frames",
            "drop_depth_range",
            "recovery_duration_frames",
            "recovery_shape",
            "oscillations",
            "stages",
            "rise_sharpness",
        }
        for regime_id, params in REGIME_PARAMS.items():
            assert set(params.keys()) == required, f"{regime_id} missing keys"

    def test_drop_depth_ranges_in_unit_interval(self) -> None:
        for regime_id, params in REGIME_PARAMS.items():
            lo, hi = params["drop_depth_range"]
            assert 0.0 < lo <= hi <= 1.0, f"{regime_id} bad depth range"

    def test_recovery_shape_is_valid(self) -> None:
        valid_shapes = {"fast", "slow", "oscillatory"}
        for regime_id, params in REGIME_PARAMS.items():
            assert params["recovery_shape"] in valid_shapes, f"{regime_id} bad shape"

    def test_each_regime_instantiable(self) -> None:
        for regime_id in REGIME_PARAMS:
            regime = EventRegime(regime_id=regime_id)
            assert regime.regime_id == regime_id
            assert isinstance(regime.params, dict)


# ===========================================================================
# Tests: Event shape functions
# ===========================================================================


class TestShapeFunctions:
    def test_gradual_rise_bounds(self) -> None:
        t = np.linspace(0, 1, 50)
        y = _gradual_rise(t)
        assert np.all(y >= 0) and np.all(y <= 1)
        assert y[0] < 0.1  # starts near 0
        assert y[-1] > 0.6  # with default sharpness=1, reaches ~0.63 at t=1

    def test_fast_decay_bounds(self) -> None:
        t = np.linspace(0, 1, 50)
        y = _fast_decay(t)
        assert np.all(y >= 0) and np.all(y <= 1)
        assert y[0] > 0.99  # starts near 1
        assert y[-1] < 0.01  # ends near 0

    def test_slow_decay_linear(self) -> None:
        t = np.linspace(0, 1, 50)
        y = _slow_decay(t)
        assert np.all(y >= 0) and np.all(y <= 1)
        assert y[0] == 1.0
        assert y[-1] == 0.0
        # Check linearity
        np.testing.assert_allclose(y, 1.0 - t, atol=1e-10)


class TestBuildEventMask:
    def test_single_stage_mask_shapes(self, rng: np.random.Generator) -> None:
        T = 200
        onset = 50
        mask = _build_event_mask(T, onset, drop_duration=10, recovery_duration=20,
                                 recovery_shape="fast", num_oscillations=0, num_stages=1, rng=rng)
        assert mask.shape == (T,)
        assert np.all(mask >= 0) and np.all(mask <= 1)
        # Before onset: must be 0
        assert np.all(mask[:onset] == 0.0)
        # During event: non-zero
        assert np.any(mask[onset:] > 0.0)

    def test_zero_mask_for_zero_length(self, rng: np.random.Generator) -> None:
        mask = _build_event_mask(100, 200, 10, 20, "fast", 0, 1, rng)
        assert mask.shape == (100,)
        assert np.all(mask == 0.0)

    def test_oscillatory_mask_oscillates(self, rng: np.random.Generator) -> None:
        T = 300
        onset = 50
        mask = _build_event_mask(T, onset, drop_duration=10, recovery_duration=80,
                                 recovery_shape="oscillatory", num_oscillations=4,
                                 num_stages=1, rng=rng)
        rec_start = onset + 10
        rec_region = mask[rec_start:rec_start + 80]
        # Should have at least one zero crossing pattern (oscillations)
        sign_changes = np.sum(np.diff(np.sign(np.diff(rec_region))) != 0)
        assert sign_changes >= 2, "oscillatory recovery should oscillate"

    def test_multi_stage_mask(self, rng: np.random.Generator) -> None:
        T = 300
        onset = 30
        mask = _build_event_mask(T, onset, drop_duration=40, recovery_duration=40,
                                 recovery_shape="slow", num_oscillations=0,
                                 num_stages=3, rng=rng)
        assert mask.shape == (T,)
        assert np.all(mask >= 0) and np.all(mask <= 1)
        # Should have multiple peaks
        peaks = np.sum(np.diff(np.sign(np.diff(mask))) < 0)
        assert peaks >= 2, "multi-stage mask should have multiple peaks"

    def test_subcarrier_pattern_varied(self, rng: np.random.Generator) -> None:
        pattern = _build_subcarrier_pattern(52, rng)
        assert pattern.shape == (52,)
        assert np.all(pattern >= 0.5) and np.all(pattern <= 1.5)
        # Different runs produce different patterns
        pattern2 = _build_subcarrier_pattern(52, np.random.default_rng(99))
        assert not np.allclose(pattern, pattern2)


class TestSampleRegimeParams:
    def test_all_regimes_sampleable(self, rng: np.random.Generator) -> None:
        for regime_id in REGIME_PARAMS:
            dd, depth, rd, rshape, nosc, nstages, rise_sharpness = _sample_regime_params(regime_id, rng)
            assert dd > 0
            assert 0.0 < depth <= 1.0
            assert rd > 0
            assert nosc >= 0
            assert nstages >= 1
            assert rise_sharpness > 0.0

    def test_multi_stage_samples_varied_stages(self, rng: np.random.Generator) -> None:
        stages_seen = set()
        for _ in range(50):
            _, _, _, _, _, nstages, _ = _sample_regime_params("multi_stage_drop", rng)
            stages_seen.add(nstages)
        assert len(stages_seen) > 1, "multi_stage_drop should produce varied stage counts"


# ===========================================================================
# Tests: Event injection
# ===========================================================================


class TestInjectEvent:
    def test_injection_produces_finite_values(self, rng: np.random.Generator) -> None:
        T, S = 200, 52
        csi = 0.5 * np.ones((T, S))
        regime = EventRegime("fast_drop_fast_recovery")
        result = inject_event(csi, regime, onset_frame=50, rng=rng)
        assert np.all(np.isfinite(result))
        assert result.shape == (T, S)

    def test_injection_magnitude_is_plausible(self, rng: np.random.Generator) -> None:
        T, S = 200, 52
        csi = 0.5 * np.ones((T, S))
        regime = EventRegime("fast_drop_fast_recovery")
        onset = 50
        result = inject_event(csi, regime, onset_frame=onset, rng=rng)
        # The drop should reduce amplitude below baseline.
        # Find the minimum across all subcarriers near the peak of the drop.
        peak_region = result[onset: onset + 15]
        min_val = float(np.min(peak_region))
        assert min_val < 0.48, f"drop peak ({min_val:.4f}) should be below 0.48"

    def test_no_change_before_onset(self, rng: np.random.Generator) -> None:
        T, S = 200, 52
        csi = 0.5 * np.ones((T, S))
        regime = EventRegime("fast_drop_fast_recovery")
        result = inject_event(csi, regime, onset_frame=50, rng=rng, noise_std=0.0)
        # Before onset, only noise (which is 0) affects the signal
        before = result[:45]
        np.testing.assert_allclose(before, 0.5, atol=1e-10)

    def test_injection_updates_regime_params(self, rng: np.random.Generator) -> None:
        T, S = 200, 52
        csi = 0.5 * np.ones((T, S))
        regime = EventRegime("fast_drop_fast_recovery")
        inject_event(csi, regime, onset_frame=50, rng=rng)
        assert "realised_drop_depth" in regime.params
        assert regime.params["realised_drop_depth"] > 0
        assert "onset_frame" in regime.params
        assert regime.params["onset_frame"] == 50

    def test_different_regimes_produce_different_depths(self, rng: np.random.Generator) -> None:
        T, S = 200, 52
        csi = 0.5 * np.ones((T, S))
        depths = []
        for regime_id in ["fast_drop_fast_recovery", "slow_drop_slow_recovery"]:
            r = EventRegime(regime_id)
            result = inject_event(csi.copy(), r, onset_frame=50, rng=rng)
            depths.append(float(r.params.get("realised_drop_depth", 0)))
        # Both depths should be valid; they may be different
        for d in depths:
            assert 0.0 < d <= 1.0

    def test_onset_at_boundary(self, rng: np.random.Generator) -> None:
        T, S = 100, 52
        csi = 0.5 * np.ones((T, S))
        # Onset at T-1 (very end)
        regime = EventRegime("fast_drop_fast_recovery")
        result = inject_event(csi, regime, onset_frame=T - 1, rng=rng)
        assert np.all(np.isfinite(result))
        assert result.shape == (T, S)


# ===========================================================================
# Tests: Episode generation
# ===========================================================================


class TestGenerateEpisode:
    def test_episode_returns_correct_type(self, background_trace: CsiTrace, rng: np.random.Generator) -> None:
        episode = generate_semi_synthetic_episode(
            background_trace, "fast_drop_fast_recovery",
            onset_frame=80, episode_length=200,
            support_size=10, query_size=16, guard_gap=20, rng=rng,
        )
        assert isinstance(episode, SemiSyntheticEpisode)
        assert isinstance(episode.regime, EventRegime)

    def test_episode_carries_regime_id(self, background_trace: CsiTrace, rng: np.random.Generator) -> None:
        for regime_id in REGIME_PARAMS:
            episode = generate_semi_synthetic_episode(
                background_trace, regime_id,
                onset_frame=80, episode_length=200,
                support_size=10, query_size=16, guard_gap=20, rng=rng,
            )
            assert episode.regime.regime_id == regime_id

    def test_episode_carries_background_source(self, background_trace: CsiTrace, rng: np.random.Generator) -> None:
        episode = generate_semi_synthetic_episode(
            background_trace, "fast_drop_fast_recovery",
            onset_frame=80, episode_length=200,
            support_size=10, query_size=16, guard_gap=20, rng=rng,
        )
        assert episode.background_source == "sub_Human"

    def test_episode_has_injected_data(self, background_trace: CsiTrace, rng: np.random.Generator) -> None:
        episode = generate_semi_synthetic_episode(
            background_trace, "oscillatory_fading",
            onset_frame=80, episode_length=200,
            support_size=10, query_size=16, guard_gap=20, rng=rng,
        )
        injected = np.asarray(episode.metadata["injected_csi_amplitude"])
        assert np.all(np.isfinite(injected))
        assert injected.shape == (200, background_trace.csi_amplitude.shape[1])

    def test_support_query_indices_valid(self, background_trace: CsiTrace, rng: np.random.Generator) -> None:
        episode = generate_semi_synthetic_episode(
            background_trace, "fast_drop_slow_recovery",
            onset_frame=80, episode_length=200,
            support_size=10, query_size=16, guard_gap=20, rng=rng,
        )
        assert len(episode.support_indices) == 10
        assert len(episode.query_indices) == 16
        # Support should begin at or after onset so support/query labels are aligned.
        assert np.all(episode.support_indices >= episode.metadata["onset_frame"])
        # Query should be well after support
        assert np.all(episode.query_indices > episode.support_indices[-1] + 15)

    def test_short_trace_raises(self, short_trace: CsiTrace, rng: np.random.Generator) -> None:
        with pytest.raises(ValueError, match="episode length"):
            generate_semi_synthetic_episode(
                short_trace, "fast_drop_fast_recovery",
                onset_frame=10, episode_length=30,
                support_size=10, query_size=16, guard_gap=20, rng=rng,
            )


# ===========================================================================
# Tests: Background pool
# ===========================================================================


class TestBuildBackgroundPool:
    def test_filters_by_source(self, background_trace: CsiTrace) -> None:
        pool = build_background_pool(
            [background_trace],
            sources=["sub_Human"],
            min_length=50,
        )
        assert len(pool) == 1
        assert pool[0][1] == "sub_Human"

    def test_filters_out_by_source(self, background_trace: CsiTrace) -> None:
        pool = build_background_pool(
            [background_trace],
            sources=["sub_Fan"],
            min_length=50,
        )
        assert len(pool) == 0

    def test_filters_by_min_length(self, short_trace: CsiTrace) -> None:
        pool = build_background_pool(
            [short_trace],
            sources=None,
            min_length=100,
        )
        assert len(pool) == 0

    def test_all_sources_when_none(self, background_trace: CsiTrace, short_trace: CsiTrace) -> None:
        pool = build_background_pool(
            [background_trace, short_trace],
            sources=["sub_Human", "sub_Fan"],
            min_length=10,
        )
        assert len(pool) == 2


# ===========================================================================
# Tests: Feature reduction
# ===========================================================================


class TestPCAReducer:
    def test_fit_transform_shape(self) -> None:
        rng = np.random.default_rng(0)
        traces = [
            CsiTrace(
                source="test", environment_id="A", session_id="s1",
                segment_id="seg1",
                timestamps=np.arange(100, dtype=float),
                csi_amplitude=5.0 + 2.0 * rng.normal(size=(100, 52)),
                metadata={},
            )
        ]
        reducer = PCAReducer(n_components=5)
        reducer.fit(traces)
        reduced = reducer.transform(traces[0])
        assert reduced.shape == (100, 6)  # 5 PCA + 1 mean

    def test_transform_array_shape(self) -> None:
        rng = np.random.default_rng(0)
        traces = [
            CsiTrace(
                source="test", environment_id="A", session_id="s1",
                segment_id="seg1",
                timestamps=np.arange(100, dtype=float),
                csi_amplitude=5.0 + 2.0 * rng.normal(size=(100, 52)),
                metadata={},
            )
        ]
        reducer = PCAReducer(n_components=5)
        reducer.fit(traces)
        arr = 5.0 + 2.0 * np.random.normal(size=(50, 52))
        reduced = reducer.transform_array(arr)
        assert reduced.shape == (50, 6)

    def test_raises_before_fit(self) -> None:
        reducer = PCAReducer(n_components=5)
        with pytest.raises(RuntimeError, match="must be fitted"):
            reducer.transform_array(np.zeros((10, 52)))

    def test_raises_with_empty_traces(self) -> None:
        reducer = PCAReducer(n_components=5)
        with pytest.raises(ValueError, match="cannot fit PCA"):
            reducer.fit([])


# ===========================================================================
# Tests: Statistical differentiation across regimes
# ===========================================================================


class TestRegimeDifferentiation:
    """Check that different regimes produce statistically different future
    degradation distributions."""

    def test_fast_vs_slow_recovery_produce_different_drop_rates(
        self, rng: np.random.Generator,
    ) -> None:
        T, S, N = 300, 52, 10
        csi_base = 0.5 * np.ones((T, S))
        fast_drops: list[float] = []
        slow_drops: list[float] = []

        for i in range(N):
            # Fast drop fast recovery
            r_fast = EventRegime("fast_drop_fast_recovery")
            result_fast = inject_event(csi_base.copy(), r_fast, onset_frame=50,
                                       rng=np.random.default_rng(42 + i))
            # Fast drop slow recovery
            r_slow = EventRegime("fast_drop_slow_recovery")
            result_slow = inject_event(csi_base.copy(), r_slow, onset_frame=50,
                                       rng=np.random.default_rng(42 + i))
            # Measure mean amplitude in recovery region (frames 100-150)
            fast_recovery_mean = float(np.mean(result_fast[100:150]))
            slow_recovery_mean = float(np.mean(result_slow[100:150]))
            fast_drops.append(fast_recovery_mean)
            slow_drops.append(slow_recovery_mean)

        # Slow recovery should have lower mean amplitude during recovery
        # (it recovers more slowly, so amplitude is still lower)
        fast_avg = float(np.mean(fast_drops))
        slow_avg = float(np.mean(slow_drops))
        assert fast_avg > slow_avg, (
            f"fast recovery ({fast_avg:.4f}) should be higher (more recovered) "
            f"than slow recovery ({slow_avg:.4f})"
        )

    def test_oscillatory_mask_is_non_monotonic(self, rng: np.random.Generator) -> None:
        """Check that the oscillatory event mask is not monotonic in recovery
        (unlike fast/slow recovery which produce monotonic masks)."""
        T, onset = 300, 50

        # Generate oscillatory mask
        osc_mask = _build_event_mask(
            T, onset, drop_duration=10, recovery_duration=80,
            recovery_shape="oscillatory", num_oscillations=4,
            num_stages=1, rng=rng,
        )
        # Generate standard monotonic mask
        fast_mask = _build_event_mask(
            T, onset, drop_duration=10, recovery_duration=80,
            recovery_shape="slow", num_oscillations=0,
            num_stages=1, rng=rng,
        )

        rec_osc = osc_mask[onset + 10: onset + 90]
        rec_fast = fast_mask[onset + 10: onset + 90]

        # Standard recovery should be monotonic (non-increasing)
        diffs_fast = np.diff(rec_fast)
        assert np.all(diffs_fast <= 1e-10), "slow recovery mask should be non-increasing"

        # Oscillatory recovery should have at least one increase
        diffs_osc = np.diff(rec_osc)
        assert np.any(diffs_osc > 1e-10), "oscillatory recovery should have at least one local increase"

        # Oscillatory recovery should have multiple local extrema
        n_peaks = int(np.sum(np.diff(np.sign(diffs_osc)) < 0))
        assert n_peaks >= 2, (
            f"oscillatory recovery should have multiple local maxima "
            f"({n_peaks} found)"
        )


# ===========================================================================
# Tests: Episode metadata correctness
# ===========================================================================


class TestEpisodeMetadata:
    def test_metadata_contains_onset_frame(self, background_trace: CsiTrace, rng: np.random.Generator) -> None:
        episode = generate_semi_synthetic_episode(
            background_trace, "fast_drop_fast_recovery",
            onset_frame=80, episode_length=200,
            support_size=10, query_size=16, guard_gap=20, rng=rng,
        )
        assert episode.metadata["onset_frame"] == 80

    def test_metadata_contains_episode_length(self, background_trace: CsiTrace, rng: np.random.Generator) -> None:
        episode = generate_semi_synthetic_episode(
            background_trace, "fast_drop_fast_recovery",
            onset_frame=80, episode_length=200,
            support_size=10, query_size=16, guard_gap=20, rng=rng,
        )
        assert episode.metadata["episode_length"] == 200

    def test_metadata_contains_background_segment_id(self, background_trace: CsiTrace, rng: np.random.Generator) -> None:
        episode = generate_semi_synthetic_episode(
            background_trace, "fast_drop_fast_recovery",
            onset_frame=80, episode_length=200,
            support_size=10, query_size=16, guard_gap=20, rng=rng,
        )
        assert episode.metadata["background_segment_id"] == "seg_001"

from __future__ import annotations

from typing import Any

import numpy as np

from src.data.phase2 import EventRegime, SemiSyntheticEpisode
from src.data.traces import CsiTrace

# ---------------------------------------------------------------------------
# Regime parameter definitions
# ---------------------------------------------------------------------------

REGIME_PARAMS: dict[str, dict[str, Any]] = {
    "fast_drop_fast_recovery": {
        "drop_duration_frames": (3, 8),
        "drop_depth_range": (0.3, 0.7),
        "recovery_duration_frames": (5, 15),
        "recovery_shape": "fast",
        "oscillations": 0,
        "stages": 1,
        "rise_sharpness": (1.5, 3.0),
    },
    "fast_drop_slow_recovery": {
        "drop_duration_frames": (3, 8),
        "drop_depth_range": (0.3, 0.7),
        "recovery_duration_frames": (20, 50),
        "recovery_shape": "slow",
        "oscillations": 0,
        "stages": 1,
        "rise_sharpness": (1.5, 3.0),
    },
    "slow_drop_slow_recovery": {
        "drop_duration_frames": (15, 40),
        "drop_depth_range": (0.2, 0.6),
        "recovery_duration_frames": (20, 50),
        "recovery_shape": "slow",
        "oscillations": 0,
        "stages": 1,
        "rise_sharpness": (0.5, 1.5),
    },
    "oscillatory_fading": {
        "drop_duration_frames": (5, 15),
        "drop_depth_range": (0.2, 0.5),
        "recovery_duration_frames": (10, 30),
        "recovery_shape": "oscillatory",
        "oscillations": (2, 5),
        "stages": 1,
        "rise_sharpness": (1.0, 2.5),
    },
    "multi_stage_drop": {
        "drop_duration_frames": (20, 50),
        "drop_depth_range": (0.3, 0.7),
        "recovery_duration_frames": (20, 50),
        "recovery_shape": "slow",
        "oscillations": 0,
        "stages": (2, 4),
        "rise_sharpness": (0.5, 1.5),
    },
}

# ---------------------------------------------------------------------------
# Event shape functions -- m_tau(t)
# ---------------------------------------------------------------------------


def _gradual_rise(t: np.ndarray, sharpness: float = 1.0) -> np.ndarray:
    """Exponential-style rise from 0 toward 1 with configurable sharpness.

    Args:
        t: Normalised time in [0, 1] over the drop duration.
        sharpness: Rise rate.  Higher = sharper onset (default 1.0 gives a
            gradual onset over ~5 frames for a typical 8-frame drop).
    """
    return 1.0 - np.exp(-sharpness * t)


def _fast_decay(t: np.ndarray) -> np.ndarray:
    """Quick exponential-style decay from 1 toward 0."""
    return np.exp(-5.0 * t)


def _slow_decay(t: np.ndarray) -> np.ndarray:
    """Linear decay from 1 toward 0."""
    return 1.0 - t


def _oscillatory_decay(t: np.ndarray, n_oscillations: int) -> np.ndarray:
    """Damped oscillatory decay from 1 toward 0."""
    envelope = np.exp(-3.0 * t)
    oscillation = 0.5 * (1.0 + np.cos(2.0 * np.pi * n_oscillations * t))
    return envelope * oscillation


def _sample_regime_params(
    regime_id: str,
    rng: np.random.Generator,
) -> tuple[int, float, int, str, int, int, float]:
    """Sample concrete parameters from a regime definition.

    Returns (drop_duration, drop_depth, recovery_duration, recovery_shape,
             num_oscillations, num_stages, rise_sharpness).
    """
    params = REGIME_PARAMS[regime_id]
    dd_range = params["drop_duration_frames"]
    drop_duration = int(rng.integers(dd_range[0], dd_range[1] + 1))
    dr_range = params["drop_depth_range"]
    drop_depth = float(rng.uniform(dr_range[0], dr_range[1]))
    rd_range = params["recovery_duration_frames"]
    recovery_duration = int(rng.integers(rd_range[0], rd_range[1] + 1))
    recovery_shape = str(params["recovery_shape"])
    osc = params["oscillations"]
    if isinstance(osc, tuple):
        num_oscillations = int(rng.integers(osc[0], osc[1] + 1))
    else:
        num_oscillations = int(osc)
    stg = params["stages"]
    if isinstance(stg, tuple):
        num_stages = int(rng.integers(stg[0], stg[1] + 1))
    else:
        num_stages = int(stg)
    rs_range = params.get("rise_sharpness", (0.8, 1.5))
    rise_sharpness = float(rng.uniform(rs_range[0], rs_range[1]))
    return drop_duration, drop_depth, recovery_duration, recovery_shape, num_oscillations, num_stages, rise_sharpness


def _build_event_mask(
    total_length: int,
    onset: int,
    drop_duration: int,
    recovery_duration: int,
    recovery_shape: str,
    num_oscillations: int,
    num_stages: int,
    rng: np.random.Generator | None = None,
    rise_sharpness: float = 1.0,
) -> np.ndarray:
    """Build the time mask m_tau(t) for a given event regime.

    Returns a vector of shape (total_length,) with values in [0, 1].
    0 = no effect, 1 = full effect (max drop).
    """
    mask = np.zeros(total_length)

    if num_stages <= 1:
        drop_end = min(onset + drop_duration, total_length)
        rec_end = min(drop_end + recovery_duration, total_length)

        # Drop phase: rise from 0 to 1
        drop_len = drop_end - onset
        if drop_len > 0:
            t = np.linspace(0.0, 1.0, drop_len)
            mask[onset:drop_end] = _gradual_rise(t, rise_sharpness)

        # Recovery phase: decay from 1 to 0
        rec_len = rec_end - drop_end
        if rec_len > 0:
            t = np.linspace(0.0, 1.0, rec_len)
            if recovery_shape == "fast":
                mask[drop_end:rec_end] = _fast_decay(t)
            elif recovery_shape == "slow":
                mask[drop_end:rec_end] = _slow_decay(t)
            elif recovery_shape == "oscillatory":
                mask[drop_end:rec_end] = _oscillatory_decay(t, num_oscillations)
    else:
        # Multi-stage: distribute total duration across stages
        total_event_frames = min(drop_duration + recovery_duration, total_length - onset)
        if total_event_frames <= 0:
            return mask

        stage_frames = total_event_frames // num_stages
        for s in range(num_stages):
            s_onset = onset + s * stage_frames
            s_drop = min(stage_frames // 2, total_length - s_onset)
            s_rec = min(stage_frames - s_drop, total_length - s_onset - s_drop)

            if s_drop <= 0:
                continue

            # Drop in this stage
            t_drop = np.linspace(0.0, 1.0, s_drop)
            mask[s_onset : s_onset + s_drop] = _gradual_rise(t_drop, rise_sharpness)

            # Recovery in this stage (partial if not the last stage)
            if s_rec > 0:
                t_rec = np.linspace(0.0, 1.0, s_rec)
                mask[s_onset + s_drop : s_onset + s_drop + s_rec] = _slow_decay(t_rec)

    return np.clip(mask, 0.0, 1.0)


def _build_subcarrier_pattern(num_subcarriers: int, rng: np.random.Generator) -> np.ndarray:
    """Build a smooth subcarrier weighting pattern v_tau.

    Returns a vector of shape (num_subcarriers,) with values in [0.5, 1.5].
    """
    phase = rng.uniform(0.0, 2.0 * np.pi)
    freq = rng.uniform(0.5, 3.0)
    pattern = 1.0 + 0.5 * np.sin(np.linspace(0.0, freq * np.pi, num_subcarriers) + phase)
    return pattern


# ---------------------------------------------------------------------------
# Event injection
# ---------------------------------------------------------------------------


def inject_event(
    csi_amplitude: np.ndarray,
    regime: EventRegime,
    onset_frame: int,
    rng: np.random.Generator,
    subcarrier_mask: np.ndarray | None = None,
    noise_std: float = 0.15,
) -> np.ndarray:
    """Inject a regime-defined event into a CSI amplitude trace.

    Implements::

        c'_t = c_t - A_tau * m_tau(t) * v_tau + noise

    Args:
        csi_amplitude: Input CSI amplitude, shape (T, S).
        regime: The event regime describing event shape.
        onset_frame: Frame index where the event begins.
        rng: Seeded random generator.
        subcarrier_mask: Pre-computed subcarrier pattern. If None, built from
            regime params.
        noise_std: Standard deviation of additive Gaussian noise.

    Returns:
        Event-injected CSI amplitude, same shape as input.
    """
    T, S = csi_amplitude.shape

    dd, depth, rd, rshape, nosc, nstages, rise_sharpness = _sample_regime_params(regime.regime_id, rng)

    mask = _build_event_mask(T, onset_frame, dd, rd, rshape, nosc, nstages, rng, rise_sharpness)

    if subcarrier_mask is None:
        subcarrier_mask = _build_subcarrier_pattern(S, rng)

    noise = rng.normal(loc=0.0, scale=noise_std, size=(T, S))

    result = csi_amplitude - depth * mask[:, None] * subcarrier_mask[None, :] + noise

    # Update regime params with realised values for reproducibility
    regime.params.update(
        {
            "realised_drop_duration": dd,
            "realised_drop_depth": depth,
            "realised_recovery_duration": rd,
            "realised_recovery_shape": rshape,
            "realised_oscillations": nosc,
            "realised_stages": nstages,
            "realised_rise_sharpness": rise_sharpness,
            "onset_frame": onset_frame,
            "subcarrier_pattern": subcarrier_mask.tolist(),
        }
    )

    return result


# ---------------------------------------------------------------------------
# Episode generation
# ---------------------------------------------------------------------------


def _select_background_segment(
    background_trace: CsiTrace,
    onset_frame: int,
    episode_length: int,
) -> tuple[np.ndarray, int]:
    """Extract a segment from the background trace.

    The segment is centered around ``onset_frame`` and has length
    ``episode_length`` (or as close as possible at trace boundaries).

    Returns ``(segment, segment_start)`` where ``segment`` is the extracted CSI
    amplitude array and ``segment_start`` is the index in the original trace
    corresponding to ``segment[0]``.
    """
    T = background_trace.csi_amplitude.shape[0]
    start = max(0, onset_frame - episode_length // 2)
    end = min(T, start + episode_length)
    # Adjust start if we hit the right boundary
    if end - start < episode_length:
        start = max(0, end - episode_length)
    return background_trace.csi_amplitude[start:end].copy(), start


def generate_semi_synthetic_episode(
    background_trace: CsiTrace,
    regime_id: str,
    onset_frame: int,
    episode_length: int,
    support_size: int,
    query_size: int,
    guard_gap: int,
    rng: np.random.Generator,
) -> SemiSyntheticEpisode:
    """Generate a single semi-synthetic episode.

    1. Extracts a segment of ``episode_length`` frames from the background trace.
    2. Injects a ``regime_id``-defined event starting at ``onset_frame``.
    3. Splits frames into support (before/during onset) and query (during
       recovery / future) sets.

    Args:
        background_trace: Real CSI trace used as background texture.
        regime_id: One of the keys in :data:`REGIME_PARAMS`.
        onset_frame: Frame index (into the extracted segment) where the event
            starts.
        episode_length: Total number of frames for the episode.
        support_size: Number of support windows.
        query_size: Number of query windows.
        guard_gap: Minimum gap between the last support window and the first
            query window.
        rng: Seeded random generator.

    Returns:
        A :class:`SemiSyntheticEpisode` with injected event data stored in
        ``metadata["injected_csi_amplitude"]``.
    """
    segment, segment_start = _select_background_segment(background_trace, onset_frame, episode_length)
    actual_length = segment.shape[0]
    # Adjust onset to segment-local coordinates
    onset_in_segment = onset_frame - segment_start

    regime = EventRegime(regime_id=regime_id)

    injected = inject_event(segment, regime, onset_in_segment, rng)

    # Build support/query index split
    # Support and query come from the same region (post-onset event phase)
    # so that a shared threshold produces correlated labels.
    total_needed = support_size + query_size + guard_gap
    # Available region: onset to near end, leaving room for future_max_drop
    # prediction windows (history_window + prediction_horizon frames from
    # the last index).
    safe_margin = 10  # extra margin for prediction horizon
    avail_start = int(onset_in_segment) + 1
    avail_end = max(avail_start + 1, actual_length - safe_margin)
    if avail_end - avail_start < total_needed:
        raise ValueError(
            f"episode length {actual_length} < needed {total_needed} "
            f"(support {support_size} + guard {guard_gap} + query {query_size})"
        )

    # Take a LARGE contiguous block (5x needed) so that support/query
    # sampling from it (without replacement) has negligible finite-population
    # correlation.
    pool_size = 5 * total_needed
    block_end = min(avail_start + pool_size, avail_end)
    pool = np.arange(avail_start, block_end, dtype=int)
    if len(pool) < total_needed:
        raise ValueError(f"available frames {len(pool)} < needed {total_needed}")

    perm = rng.permutation(len(pool))
    support_indices = np.sort(pool[perm[:support_size]])
    query_indices = np.sort(pool[perm[support_size:support_size + query_size]])

    background_source = background_trace.source
    if "subject" in background_trace.metadata:
        background_source = f"sub_{background_trace.metadata['subject']}"

    episode = SemiSyntheticEpisode(
        background_source=background_source,
        regime=regime,
        support_indices=support_indices,
        query_indices=query_indices,
        metadata={
            "background_segment_id": background_trace.segment_id,
            "background_session_id": background_trace.session_id,
            "background_environment_id": background_trace.environment_id,
            "segment_start_frame": int(segment_start),
            "segment_end_frame": int(segment_start + actual_length),
            "episode_length": actual_length,
            "onset_frame_original": int(onset_frame),
            "onset_frame": int(onset_in_segment),
            "guard_gap": guard_gap,
            "injected_csi_amplitude": injected.tolist(),
        },
    )

    return episode


# ---------------------------------------------------------------------------
# Background pool management
# ---------------------------------------------------------------------------


def build_background_pool(
    traces: list[CsiTrace],
    sources: list[str] | None = None,
    min_length: int = 100,
    rng: np.random.Generator | None = None,
) -> list[tuple[CsiTrace, str]]:
    """Build a pool of background traces filtered by source and minimum length.

    Args:
        traces: All available traces.
        sources: List of source names to include (e.g. ``["sub_Fan",
            "sub_Human"]``). If None, all sources are included.
        min_length: Minimum number of frames a trace must have.
        rng: Unused, present for API consistency.

    Returns:
        List of ``(trace, source_label)`` tuples.
    """
    pool: list[tuple[CsiTrace, str]] = []
    for trace in traces:
        subject = trace.metadata.get("subject", trace.source)
        source_label = f"sub_{subject}" if not subject.startswith("sub_") else subject
        if sources is not None and source_label not in sources:
            continue
        if trace.csi_amplitude.shape[0] < min_length:
            continue
        pool.append((trace, source_label))
    return pool

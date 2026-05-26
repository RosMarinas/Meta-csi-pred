"""Risk-oriented target computation for Phase 2A semi-synthetic episodes.

Provides:
  - future_max_drop: regression target — the maximum fading depth in a future
    window relative to the baseline (mean history amplitude).
  - threshold_crossing: classification target — whether future_max_drop exceeds
    a per-trace median threshold.
"""

from __future__ import annotations

import numpy as np


def _valid_indices_mask(
    query_indices: np.ndarray,
    history_window: int,
    prediction_horizon: int,
    total_length: int,
) -> np.ndarray:
    """Return a boolean mask over ``query_indices`` whose windows fit in bounds."""
    future_ends = query_indices + history_window + prediction_horizon
    return future_ends <= total_length


def compute_future_max_drop(
    csi_amplitude: np.ndarray,
    query_indices: np.ndarray,
    history_window: int,
    prediction_horizon: int,
) -> np.ndarray:
    """Compute future_max_drop for each query window.

    For each index *i*:
      1. History window = ``csi_amplitude[i : i + history_window]``
      2. Future  window = ``csi_amplitude[i + history_window
                          : i + history_window + prediction_horizon]``
      3. ``baseline``   = mean of the history window (all time x subcarriers)
      4. ``future_min`` = minimum of the future window
      5. ``drop = max(0, baseline - future_min)``

    Args:
        csi_amplitude: Injected CSI amplitude, shape ``(T, S)``.
        query_indices: Frame indices (into ``csi_amplitude``) that serve as
            window start positions, shape ``(N,)``.
        history_window: Number of history frames per window.
        prediction_horizon: Number of future frames to look ahead.

    Returns:
        Array of shape ``(N, 1)``.  Windows whose future window would extend
        beyond ``T`` are assigned a value of 0.
    """
    T = csi_amplitude.shape[0]
    N = len(query_indices)
    results = np.zeros((N, 1), dtype=np.float64)

    for row, i in enumerate(query_indices):
        hist_end = i + history_window
        future_end = hist_end + prediction_horizon

        if future_end > T:
            continue

        baseline = float(np.mean(csi_amplitude[i:hist_end]))
        future_min = float(np.min(csi_amplitude[hist_end:future_end]))
        results[row] = max(0.0, baseline - future_min)

    return results


def compute_threshold_crossing(
    future_max_drop: np.ndarray,
    threshold: float,
) -> np.ndarray:
    """Convert future_max_drop to a binary classification target.

    Returns ``1.0`` where ``future_max_drop > threshold``, else ``0.0``.

    Args:
        future_max_drop: Array output from :func:`compute_future_max_drop`.
        threshold: Scalar threshold.

    Returns:
        Binary array of the same shape as ``future_max_drop``.
    """
    return (future_max_drop > threshold).astype(np.float64)


def compute_per_trace_median_threshold(
    csi_amplitude: np.ndarray,
    query_indices: np.ndarray,
    history_window: int,
    prediction_horizon: int,
) -> float:
    """Compute the median of ``future_max_drop`` values across a trace.

    Only windows whose future window fits inside the trace are included in
    the median computation.

    This is the default threshold for :func:`compute_threshold_crossing`.

    Returns:
        Median future_max_drop value.
    """
    drops = compute_future_max_drop(
        csi_amplitude, query_indices, history_window, prediction_horizon,
    )
    valid = _valid_indices_mask(
        query_indices, history_window, prediction_horizon, csi_amplitude.shape[0],
    )
    if not np.any(valid):
        return 0.0
    return float(np.median(drops[valid]))


def compute_targets(
    csi_amplitude: np.ndarray,
    query_indices: np.ndarray,
    history_window: int,
    prediction_horizon: int,
    target_type: str = "future_max_drop",
    threshold: float | None = None,
) -> np.ndarray:
    """Dispatch to the correct target computation.

    Args:
        csi_amplitude: Injected CSI amplitude, shape ``(T, S)``.
        query_indices: Frame indices for window start positions.
        history_window: Number of history frames per window.
        prediction_horizon: Number of future frames to look ahead.
        target_type:
            ``"future_max_drop"`` (regression) or ``"threshold_crossing"``
            (classification).
        threshold: Threshold for ``threshold_crossing``.  If ``None`` and
            ``target_type`` is ``"threshold_crossing"``, the per-trace median
            is computed and used.

    Returns:
        Array of shape ``(len(query_indices), 1)``.

    Raises:
        ValueError: On unknown ``target_type``.
    """
    future_max_drop = compute_future_max_drop(
        csi_amplitude, query_indices, history_window, prediction_horizon,
    )

    if target_type == "future_max_drop":
        return future_max_drop
    elif target_type == "threshold_crossing":
        if threshold is None:
            valid = _valid_indices_mask(
                query_indices, history_window, prediction_horizon,
                csi_amplitude.shape[0],
            )
            threshold = float(np.median(future_max_drop[valid])) if np.any(valid) else 0.0
        return compute_threshold_crossing(future_max_drop, threshold)
    else:
        raise ValueError(f"unknown target_type: {target_type!r}")

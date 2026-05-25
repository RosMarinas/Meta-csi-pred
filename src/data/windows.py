from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from src.data.traces import CsiTrace


@dataclass
class WindowedDataset:
    X: np.ndarray
    y: np.ndarray
    metadata: list[dict[str, Any]]

    def __len__(self) -> int:
        return int(self.X.shape[0])


def make_supervised_windows(
    trace: CsiTrace,
    history_window: int,
    prediction_horizon: int,
    stride: int = 1,
    sampling_rate_hz: float | None = None,
    history_context_ms: float | None = None,
    prediction_horizon_ms: float | None = None,
) -> WindowedDataset:
    if history_window <= 0:
        raise ValueError("history_window must be positive")
    if prediction_horizon <= 0:
        raise ValueError("prediction_horizon must be positive")
    if stride <= 0:
        raise ValueError("stride must be positive")

    trace.validate()
    timestamps = np.asarray(trace.timestamps)
    csi = np.asarray(trace.csi_amplitude)
    time_length, num_subcarriers = csi.shape
    max_start = time_length - history_window - prediction_horizon

    if max_start < 0:
        return WindowedDataset(
            X=np.empty((0, history_window, num_subcarriers), dtype=csi.dtype),
            y=np.empty((0, num_subcarriers), dtype=csi.dtype),
            metadata=[],
        )

    frame_interval_ms = 1000.0 / sampling_rate_hz if sampling_rate_hz else None

    starts = list(range(0, max_start + 1, stride))
    X = np.empty((len(starts), history_window, num_subcarriers), dtype=csi.dtype)
    y = np.empty((len(starts), num_subcarriers), dtype=csi.dtype)
    metadata: list[dict[str, Any]] = []

    meta_base: dict[str, Any] = {
        "source": trace.source,
        "environment_id": trace.environment_id,
        "session_id": trace.session_id,
        "segment_id": trace.segment_id,
        "history_window": history_window,
        "prediction_horizon": prediction_horizon,
    }
    if sampling_rate_hz is not None:
        meta_base["sampling_rate_hz"] = sampling_rate_hz
        meta_base["frame_interval_ms"] = frame_interval_ms
    if history_context_ms is not None:
        meta_base["history_context_ms"] = history_context_ms
    if prediction_horizon_ms is not None:
        meta_base["prediction_horizon_ms"] = prediction_horizon_ms

    for row, start in enumerate(starts):
        target_index = start + history_window + prediction_horizon - 1
        X[row] = csi[start : start + history_window]
        y[row] = csi[target_index]
        item = dict(meta_base)
        item.update(
            {
                "window_start_index": start,
                "target_index": target_index,
                "window_start_time": float(timestamps[start]),
                "target_time": float(timestamps[target_index]),
            }
        )
        metadata.append(item)

    return WindowedDataset(X=X, y=y, metadata=metadata)

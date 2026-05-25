from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np

from src.data.traces import CsiTrace


@dataclass
class ZScoreNormalizer:
    mean: np.ndarray
    std: np.ndarray
    eps: float = 1e-8

    def __post_init__(self) -> None:
        self.mean = np.asarray(self.mean, dtype=float)
        self.std = np.asarray(self.std, dtype=float)
        if self.mean.ndim != 1 or self.std.ndim != 1:
            raise ValueError("mean and std must be one-dimensional")
        if self.mean.shape != self.std.shape:
            raise ValueError("mean and std must have the same shape")
        if not np.all(np.isfinite(self.mean)) or not np.all(np.isfinite(self.std)):
            raise ValueError("mean and std must contain only finite values")
        if np.any(self.std < 0):
            raise ValueError("std must be non-negative")

    def transform_array(self, values: np.ndarray) -> np.ndarray:
        values = np.asarray(values, dtype=float)
        return (values - self.mean) / (self.std + self.eps)

    def inverse_transform_array(self, values: np.ndarray) -> np.ndarray:
        values = np.asarray(values, dtype=float)
        return values * (self.std + self.eps) + self.mean

    def transform_trace(self, trace: CsiTrace) -> CsiTrace:
        trace.validate()
        return CsiTrace(
            source=trace.source,
            environment_id=trace.environment_id,
            session_id=trace.session_id,
            segment_id=trace.segment_id,
            timestamps=np.asarray(trace.timestamps).copy(),
            csi_amplitude=self.transform_array(trace.csi_amplitude),
            metadata=dict(trace.metadata),
        )


def fit_zscore_normalizer(items: Iterable[CsiTrace | np.ndarray], eps: float = 1e-8) -> ZScoreNormalizer:
    arrays: list[np.ndarray] = []
    num_subcarriers: int | None = None

    for item in items:
        if isinstance(item, CsiTrace):
            item.validate()
            array = np.asarray(item.csi_amplitude, dtype=float)
        else:
            array = np.asarray(item, dtype=float)

        if array.ndim != 2:
            raise ValueError("normalizer inputs must be two-dimensional arrays")
        if not np.all(np.isfinite(array)):
            raise ValueError("normalizer inputs must contain only finite values")
        if num_subcarriers is None:
            num_subcarriers = int(array.shape[1])
        elif array.shape[1] != num_subcarriers:
            raise ValueError("all normalizer inputs must have the same number of subcarriers")
        arrays.append(array)

    if not arrays:
        raise ValueError("at least one trace or array is required")

    stacked = np.concatenate(arrays, axis=0)
    return ZScoreNormalizer(mean=stacked.mean(axis=0), std=stacked.std(axis=0), eps=eps)

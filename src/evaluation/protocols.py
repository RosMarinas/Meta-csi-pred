from __future__ import annotations

import numpy as np

from src.data.windows import WindowedDataset


def split_support_query(
    dataset: WindowedDataset,
    support_size: int,
    guard_gap_windows: int,
    query_size: int | None = None,
) -> tuple[WindowedDataset, WindowedDataset]:
    if support_size <= 0:
        raise ValueError("support_size must be positive")
    if guard_gap_windows < 0:
        raise ValueError("guard_gap_windows must be non-negative")
    if query_size is not None and query_size <= 0:
        raise ValueError("query_size must be positive when provided")

    total = len(dataset)
    query_start = support_size + guard_gap_windows
    query_end = total if query_size is None else query_start + query_size

    if support_size > total or query_start >= total or query_end > total:
        raise ValueError("Not enough windows for requested support/query split")

    support = WindowedDataset(
        X=np.asarray(dataset.X[:support_size]).copy(),
        y=np.asarray(dataset.y[:support_size]).copy(),
        metadata=[dict(item) for item in dataset.metadata[:support_size]],
    )
    query = WindowedDataset(
        X=np.asarray(dataset.X[query_start:query_end]).copy(),
        y=np.asarray(dataset.y[query_start:query_end]).copy(),
        metadata=[dict(item) for item in dataset.metadata[query_start:query_end]],
    )
    return support, query

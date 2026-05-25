import numpy as np
import pytest

from src.data.windows import WindowedDataset
from src.evaluation.protocols import split_support_query


def _dataset(length=8):
    return WindowedDataset(
        X=np.arange(length * 2 * 1, dtype=float).reshape(length, 2, 1),
        y=np.arange(length, dtype=float).reshape(length, 1),
        metadata=[{"window_start_index": i} for i in range(length)],
    )


def test_split_support_query_leaves_guard_gap_between_splits():
    dataset = _dataset(length=8)

    support, query = split_support_query(dataset, support_size=3, guard_gap_windows=2, query_size=2)

    assert support.X.shape == (3, 2, 1)
    assert query.X.shape == (2, 2, 1)
    assert [item["window_start_index"] for item in support.metadata] == [0, 1, 2]
    assert [item["window_start_index"] for item in query.metadata] == [5, 6]


def test_split_support_query_uses_all_remaining_query_when_size_is_none():
    dataset = _dataset(length=6)

    _, query = split_support_query(dataset, support_size=2, guard_gap_windows=1)

    assert [item["window_start_index"] for item in query.metadata] == [3, 4, 5]


@pytest.mark.parametrize(
    ("support_size", "guard_gap_windows", "query_size"),
    [
        (4, 1, 1),
        (3, 1, 2),
    ],
)
def test_split_support_query_raises_when_data_is_insufficient(support_size, guard_gap_windows, query_size):
    dataset = _dataset(length=4)

    with pytest.raises(ValueError, match="Not enough windows"):
        split_support_query(dataset, support_size=support_size, guard_gap_windows=guard_gap_windows, query_size=query_size)

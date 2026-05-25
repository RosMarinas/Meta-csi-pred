import numpy as np

from src.data.traces import CsiTrace
from src.data.windows import make_supervised_windows


def _trace(length=7, subcarriers=2):
    return CsiTrace(
        source="unit",
        environment_id="A",
        session_id="session",
        segment_id="segment",
        timestamps=np.arange(length, dtype=float) * 0.5,
        csi_amplitude=np.arange(length * subcarriers, dtype=float).reshape(length, subcarriers),
        metadata={},
    )


def test_make_supervised_windows_uses_expected_indices_and_metadata():
    trace = _trace(length=7, subcarriers=2)

    dataset = make_supervised_windows(trace, history_window=3, prediction_horizon=2)

    assert dataset.X.shape == (3, 3, 2)
    assert dataset.y.shape == (3, 2)
    np.testing.assert_allclose(dataset.X[0], trace.csi_amplitude[0:3])
    np.testing.assert_allclose(dataset.y[0], trace.csi_amplitude[4])
    np.testing.assert_allclose(dataset.X[2], trace.csi_amplitude[2:5])
    np.testing.assert_allclose(dataset.y[2], trace.csi_amplitude[6])

    assert dataset.metadata[0] == {
        "source": "unit",
        "environment_id": "A",
        "session_id": "session",
        "segment_id": "segment",
        "window_start_index": 0,
        "target_index": 4,
        "window_start_time": 0.0,
        "target_time": 2.0,
        "history_window": 3,
        "prediction_horizon": 2,
    }


def test_make_supervised_windows_records_physical_time_params():
    trace = _trace(length=10, subcarriers=2)
    dataset = make_supervised_windows(
        trace,
        history_window=3,
        prediction_horizon=2,
        sampling_rate_hz=100.0,
        history_context_ms=30.0,
        prediction_horizon_ms=20.0,
    )
    assert "sampling_rate_hz" in dataset.metadata[0]
    assert dataset.metadata[0]["sampling_rate_hz"] == 100.0
    assert dataset.metadata[0]["frame_interval_ms"] == 10.0
    assert dataset.metadata[0]["history_context_ms"] == 30.0
    assert dataset.metadata[0]["prediction_horizon_ms"] == 20.0
    assert dataset.metadata[0]["history_window"] == 3
    assert dataset.metadata[0]["prediction_horizon"] == 2


def test_make_supervised_windows_same_trace_multiple_horizons():
    trace = _trace(length=12, subcarriers=2)

    short_horizon = make_supervised_windows(trace, history_window=2, prediction_horizon=1)
    long_horizon = make_supervised_windows(trace, history_window=2, prediction_horizon=3)

    assert short_horizon.X.shape[0] > long_horizon.X.shape[0]
    assert short_horizon.metadata[0]["prediction_horizon"] == 1
    assert long_horizon.metadata[0]["prediction_horizon"] == 3
    # target indices differ for the same window start
    assert short_horizon.metadata[0]["target_index"] != long_horizon.metadata[0]["target_index"]


def test_make_supervised_windows_respects_stride_floor_count():
    trace = _trace(length=8, subcarriers=2)

    dataset = make_supervised_windows(trace, history_window=2, prediction_horizon=2, stride=2)

    assert dataset.X.shape == (3, 2, 2)
    assert [item["window_start_index"] for item in dataset.metadata] == [0, 2, 4]
    assert [item["target_index"] for item in dataset.metadata] == [3, 5, 7]


def test_make_supervised_windows_returns_empty_arrays_when_trace_is_too_short():
    trace = _trace(length=4, subcarriers=2)

    dataset = make_supervised_windows(trace, history_window=3, prediction_horizon=2)

    assert dataset.X.shape == (0, 3, 2)
    assert dataset.y.shape == (0, 2)
    assert dataset.metadata == []

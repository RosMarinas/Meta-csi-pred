import numpy as np

from src.data.normalization import ZScoreNormalizer, fit_zscore_normalizer
from src.data.traces import CsiTrace


def _trace(env, values):
    values = np.asarray(values, dtype=float)
    return CsiTrace(
        source="unit",
        environment_id=env,
        session_id=f"session-{env}",
        segment_id="segment",
        timestamps=np.arange(values.shape[0], dtype=float),
        csi_amplitude=values,
        metadata={"env": env},
    )


def test_fit_zscore_normalizer_uses_only_passed_training_traces():
    train_a = _trace("A", [[1.0, 10.0], [3.0, 14.0]])
    train_b = _trace("B", [[5.0, 18.0]])
    held_out_c = _trace("C", [[100.0, 200.0]])

    normalizer = fit_zscore_normalizer([train_a, train_b])
    c_transformed = normalizer.transform_trace(held_out_c)

    np.testing.assert_allclose(normalizer.mean, np.array([3.0, 14.0]))
    np.testing.assert_allclose(normalizer.std, np.array([np.sqrt(8 / 3), np.sqrt(32 / 3)]))
    assert c_transformed.environment_id == "C"
    assert c_transformed.metadata == held_out_c.metadata
    assert c_transformed.csi_amplitude[0, 0] > 30.0


def test_zscore_normalizer_transforms_and_inverts_arrays():
    normalizer = ZScoreNormalizer(mean=np.array([2.0, 10.0]), std=np.array([2.0, 5.0]))
    values = np.array([[4.0, 20.0], [0.0, 5.0]])

    transformed = normalizer.transform_array(values)
    restored = normalizer.inverse_transform_array(transformed)

    np.testing.assert_allclose(transformed, np.array([[1.0, 2.0], [-1.0, -1.0]]))
    np.testing.assert_allclose(restored, values)


def test_fit_zscore_normalizer_accepts_raw_arrays():
    normalizer = fit_zscore_normalizer([np.array([[1.0, 2.0], [3.0, 4.0]])])

    np.testing.assert_allclose(normalizer.mean, np.array([2.0, 3.0]))
    np.testing.assert_allclose(normalizer.std, np.array([1.0, 1.0]))

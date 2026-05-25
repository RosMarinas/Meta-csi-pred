import csv
import json

import numpy as np
import pytest
import torch


def test_metrics_accept_numpy_and_torch_inputs():
    from src.evaluation.metrics import (
        compute_metrics,
        mae,
        mse,
        nmse,
        pearson_corr,
    )

    y_true = np.array([1.0, 2.0, 4.0])
    y_pred = torch.tensor([1.0, 3.0, 2.0])

    assert mse(y_pred, y_true) == pytest.approx(5.0 / 3.0)
    assert mae(y_pred, y_true) == pytest.approx(1.0)
    assert nmse(y_pred, y_true) == pytest.approx(5.0 / 21.0)
    expected_corr = 1.0 / np.sqrt(28.0 / 3.0)
    assert pearson_corr(y_pred, y_true) == pytest.approx(expected_corr)

    metrics = compute_metrics(y_pred, y_true)
    assert metrics == pytest.approx(
        {
            "mse": 5.0 / 3.0,
            "mae": 1.0,
            "nmse": 5.0 / 21.0,
            "pearson_corr": expected_corr,
        }
    )


def test_pearson_corr_returns_zero_for_constant_samples():
    from src.evaluation.metrics import pearson_corr

    assert pearson_corr([1.0, 1.0, 1.0], [2.0, 3.0, 4.0]) == 0.0
    assert pearson_corr([1.0, 2.0, 3.0], [4.0, 4.0, 4.0]) == 0.0


def test_pearson_corr_averages_per_sample_spectrum_correlation():
    from src.evaluation.metrics import pearson_corr

    y_true = np.array([[1.0, 2.0, 3.0], [1.0, 2.0, 3.0]])
    y_pred = np.array([[1.0, 2.0, 3.0], [3.0, 2.0, 1.0]])

    assert pearson_corr(y_pred, y_true) == pytest.approx(0.0)


def test_few_shot_gain_reports_relative_metric_improvement():
    from src.evaluation.metrics import few_shot_gain

    assert few_shot_gain({"mse": 2.0, "mae": 4.0}, {"mse": 1.0, "mae": 3.0}) == {
        "mse_gain": 0.5,
        "mae_gain": 0.25,
    }
    assert few_shot_gain({"mse": 0.0}, {"mse": 1.0}) == {"mse_gain": 0.0}


def test_config_load_save_and_defaults(tmp_path):
    from src.config.schema import load_config, merge_default_config, save_config

    config_path = tmp_path / "config.yaml"
    config_path.write_text("data:\n  source: synthetic\n", encoding="utf-8")

    config = merge_default_config(load_config(config_path))
    assert config["data"]["source"] == "synthetic"
    assert config["data"]["history_window"] == 10
    assert config["training"]["seed"] == 0
    assert config["evaluation"]["output_dir"] == "runs/synthetic_smoke"

    json_path = tmp_path / "roundtrip.json"
    save_config(json_path, config)
    assert load_config(json_path)["data"]["source"] == "synthetic"
    assert json.loads(json_path.read_text(encoding="utf-8"))["model"]["type"] == "gru"


def test_derive_frame_params_at_100hz():
    from src.config.schema import derive_frame_params

    result = derive_frame_params(
        sampling_rate_hz=100,
        history_context_ms=500,
        prediction_horizons_ms=[10, 100, 200],
    )
    assert result["frame_interval_ms"] == 10.0
    assert result["history_window"] == 50
    assert result["prediction_horizons_frames"] == [1, 10, 20]


def test_derive_frame_params_at_20hz():
    from src.config.schema import derive_frame_params

    result = derive_frame_params(
        sampling_rate_hz=20,
        history_context_ms=500,
        prediction_horizons_ms=[50, 100, 200],
    )
    assert result["frame_interval_ms"] == 50.0
    assert result["history_window"] == 10
    assert result["prediction_horizons_frames"] == [1, 2, 4]


def test_derive_frame_params_clamps_minimum_to_one():
    from src.config.schema import derive_frame_params

    # At 100 Hz, frame_interval_ms = 10, so 1 ms would round to 0 -> clamp to 1
    result = derive_frame_params(
        sampling_rate_hz=100,
        history_context_ms=5,
        prediction_horizons_ms=[1],
    )
    assert result["history_window"] == 1
    assert result["prediction_horizons_frames"] == [1]


def test_merge_default_config_derives_frame_params():
    from src.config.schema import merge_default_config

    config = merge_default_config({
        "data": {
            "source": "synthetic",
            "sampling_rate_hz": 100,
            "history_context_ms": 500,
            "prediction_horizons_ms": [100, 200],
        }
    })
    assert config["data"]["history_window"] == 50
    assert config["data"]["prediction_horizon"] == 10
    assert config["data"]["frame_interval_ms"] == 10.0
    assert config["data"]["prediction_horizons_frames"] == [10, 20]


def test_merge_default_config_allows_consistent_explicit_history_window():
    from src.config.schema import merge_default_config

    config = merge_default_config({
        "data": {
            "source": "synthetic",
            "sampling_rate_hz": 100,
            "history_context_ms": 500,
            "prediction_horizons_ms": [100],
            "history_window": 50,
        }
    })
    assert config["data"]["history_window"] == 50


def test_merge_default_config_allows_consistent_explicit_prediction_horizon():
    from src.config.schema import merge_default_config

    config = merge_default_config({
        "data": {
            "source": "synthetic",
            "sampling_rate_hz": 100,
            "history_context_ms": 500,
            "prediction_horizons_ms": [100, 200],
            "prediction_horizon": 10,
        }
    })
    assert config["data"]["prediction_horizon"] == 10


def test_required_guard_gap_uses_largest_configured_horizon():
    from src.config.schema import merge_default_config, required_guard_gap

    config = merge_default_config({
        "data": {
            "source": "synthetic",
            "sampling_rate_hz": 100,
            "history_context_ms": 500,
            "prediction_horizons_ms": [100, 500],
        }
    })

    assert required_guard_gap(config) == 100


def test_plot_helpers_create_parent_directories_and_outputs(tmp_path):
    from src.evaluation.plots import save_error_curve, save_main_table_csv

    csv_path = tmp_path / "nested" / "main_table.csv"
    save_main_table_csv(
        csv_path,
        [
            {"method": "zero_shot", "mse": 1.0},
            {"method": "fine_tuned", "mse": 0.5},
        ],
    )

    with csv_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert rows[0]["method"] == "zero_shot"
    assert rows[1]["mse"] == "0.5"

    figure_path = tmp_path / "figures" / "query_error.png"
    save_error_curve(figure_path, {"zero_shot": [1.0, 0.8], "fine_tuned": [0.9, 0.7]})
    assert figure_path.exists()
    assert figure_path.stat().st_size > 0


def test_physical_proxy_outputs_are_explicit_proxy_values():
    from src.evaluation.physical_proxy import amplitude_to_snr, eesm, mcs_like_goodput

    amplitudes = np.array([0.5, 1.0, 2.0])
    snr = amplitude_to_snr(amplitudes, noise_power=0.25)
    assert np.all(np.diff(snr) > 0)
    assert eesm(snr) > 0.0

    low = mcs_like_goodput(np.array([0.1, 0.2]), max_goodput=100.0)
    high = mcs_like_goodput(np.array([10.0, 12.0]), max_goodput=100.0)
    assert 0.0 <= low <= high <= 100.0


def test_rolling_variance_detects_stationary_vs_dynamic():
    from src.data.csi_bench_adapter import rolling_variance

    stationary = np.ones((50, 4)) + 0.01 * np.random.default_rng(0).normal(size=(50, 4))
    rv_stat = rolling_variance(stationary, window=10)
    assert rv_stat.shape == (41, 4)
    assert float(np.mean(rv_stat)) < 0.001

    # Step function: half low, half high — high variance in the crossing window
    dynamic = np.concatenate([np.zeros((25, 4)), np.ones((25, 4))], axis=0)
    rv_dyn = rolling_variance(dynamic, window=10)
    assert float(np.mean(rv_dyn)) > 0.01


def test_autocorrelation_decay_stationary_slow_dynamic_fast():
    from src.data.csi_bench_adapter import autocorrelation_decay

    rng = np.random.default_rng(0)
    # Strong autocorrelation: slow random walk
    walk = np.cumsum(rng.normal(0, 0.01, size=(100, 2)), axis=0)
    decay_slow = autocorrelation_decay(walk)
    assert decay_slow > 2.0

    # White noise: fast decay
    noise = rng.normal(0, 1, size=(100, 2))
    decay_fast = autocorrelation_decay(noise)
    assert decay_fast < 2.0


def test_classify_dynamism_thresholds():
    from src.data.csi_bench_adapter import classify_dynamism

    rng = np.random.default_rng(42)
    # Step function: triggers rolling variance + amplitude delta
    dynamic = np.concatenate([np.zeros((40, 3)), np.ones((40, 3))], axis=0)
    result = classify_dynamism(dynamic)
    assert result["is_dynamic"] is True

    flat = np.ones((80, 3)) * 0.5 + 0.005 * rng.normal(size=(80, 3))
    result = classify_dynamism(flat)
    assert result["is_dynamic"] is False


def test_long_term_amplitude_delta():
    from src.data.csi_bench_adapter import long_term_amplitude_delta

    trending = np.linspace(0.0, 5.0, 100)[:, None] * np.ones(2)[None, :]
    delta = long_term_amplitude_delta(trending, ratio=0.25)
    assert delta > 0.5

    flat = np.ones((100, 2))
    delta = long_term_amplitude_delta(flat, ratio=0.25)
    assert delta < 0.01


def test_real_data_adapters_inspect_unknown_files(tmp_path):
    from src.data.csi_bench_adapter import inspect_csi_bench_file
    from src.data.deepmimo_adapter import convert_deepmimo_like_npz

    npz_path = tmp_path / "deepmimo_like.npz"
    np.savez(npz_path, csi=np.ones((4, 3)), timestamps=np.arange(4))
    out = convert_deepmimo_like_npz(npz_path, tmp_path / "processed", environment_id="A")
    assert out.exists()
    assert np.load(out)["amplitude"].shape == (4, 3)

    unknown_path = tmp_path / "unknown.bin"
    unknown_path.write_bytes(b"not-csi")
    info = inspect_csi_bench_file(unknown_path)
    assert info["path"].endswith("unknown.bin")
    assert info["status"] == "unsupported"

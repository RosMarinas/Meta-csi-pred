import typing

import numpy as np
import pytest
import torch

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
        metadata={},
    )


def _synthetic_prepare_config(tmp_path, **data_overrides):
    data = {
        "source": "synthetic",
        "processed_dir": str(tmp_path / "processed"),
        "environments": ["A", "B"],
        "segments_per_env": 1,
        "num_timesteps": 8,
        "num_subcarriers": 3,
        "noise_std": 0.03,
        "temporal_amplitude": 0.25,
    }
    data.update(data_overrides)
    return {
        "data": data,
        "training": {"seed": 7},
    }


def test_ensure_synthetic_processed_regenerates_when_generation_config_changes(tmp_path):
    from src.cli.prepare_data import ensure_synthetic_processed

    original_config = _synthetic_prepare_config(tmp_path, num_timesteps=8)
    stale_traces = ensure_synthetic_processed(original_config)
    assert {len(trace.timestamps) for trace in stale_traces} == {8}

    changed_config = _synthetic_prepare_config(tmp_path, num_timesteps=10)
    traces = ensure_synthetic_processed(changed_config)

    assert {len(trace.timestamps) for trace in traces} == {10}


def test_ensure_synthetic_processed_reuses_cache_when_generation_config_matches(monkeypatch, tmp_path):
    from src.cli import prepare_data

    config = _synthetic_prepare_config(tmp_path)
    prepared_traces = prepare_data.ensure_synthetic_processed(config)

    def fail_if_regenerated(config):
        raise AssertionError("matching synthetic processed cache should be reused")

    monkeypatch.setattr(prepare_data, "generate_synthetic_traces", fail_if_regenerated)

    cached_traces = prepare_data.ensure_synthetic_processed(config)

    assert [trace.segment_id for trace in cached_traces] == [trace.segment_id for trace in prepared_traces]


def test_ensure_synthetic_processed_regenerates_when_synthetic_profile_changes(tmp_path):
    from src.cli.prepare_data import ensure_synthetic_processed

    default_config = _synthetic_prepare_config(tmp_path)
    default_traces = ensure_synthetic_processed(default_config)
    assert all("event_type" not in trace.metadata["synthetic"] for trace in default_traces)

    toy_config = _synthetic_prepare_config(tmp_path, synthetic_profile="toy_maml_events")
    toy_traces = ensure_synthetic_processed(toy_config)

    assert all(trace.metadata["synthetic"]["synthetic_profile"] == "toy_maml_events" for trace in toy_traces)
    assert any("event_type" in trace.metadata["synthetic"] for trace in toy_traces)


def test_merge_default_config_accepts_phase2_regime_family():
    from src.config.schema import merge_default_config

    config = merge_default_config(
        {
            "data": {
                "source": "synthetic",
                "prediction_horizons_ms": [100],
            },
            "training": {"seed": 0},
        }
    )

    assert config["data"]["synthetic_family"] == "regime_switching_v1"
    assert config["data"]["synthetic_num_channels"] == 16
    assert config["data"]["synthetic_future_steps"] == 8
    assert config["evaluation"]["output_dir"] == "runs/synthetic_smoke"


def test_load_or_prepare_traces_uses_phase2_synthetic_family(monkeypatch):
    from src.cli import prepare_data

    captured = {}

    def fake_generate_synthetic_traces(**kwargs):
        captured.update(kwargs)
        return []

    monkeypatch.setattr(prepare_data, "generate_synthetic_trace_objects", fake_generate_synthetic_traces)

    config = {
        "data": {
            "source": "synthetic",
            "synthetic_family": "regime_switching_v1",
            "processed_dir": "tmp/phase2",
            "environments": ["A"],
            "segments_per_env": 1,
            "num_timesteps": 8,
            "num_subcarriers": 3,
            "synthetic_num_channels": 11,
            "synthetic_future_steps": 5,
        },
        "training": {"seed": 0},
    }

    cache_config = prepare_data._synthetic_generation_config(config)

    assert "synthetic_profile" not in cache_config["data"]

    prepare_data.generate_synthetic_traces(config)

    assert captured["num_subcarriers"] == 11
    assert "synthetic_profile" not in captured


def test_load_or_prepare_traces_keeps_synthetic_prepare_behavior(monkeypatch):
    from src.cli import prepare_data

    expected = [_trace("A", [[1.0], [2.0], [3.0]])]

    monkeypatch.setattr(prepare_data, "ensure_synthetic_processed", lambda config: expected)

    traces = prepare_data.load_or_prepare_traces({"data": {"source": "synthetic"}})

    assert traces is expected


def test_train_supervised_accepts_csi_bench_processed_traces(monkeypatch, tmp_path):
    from src.cli import train_supervised as module

    loaded_traces = [_trace("A", np.arange(6, dtype=float).reshape(6, 1))]
    captured = {}
    config = {
        "data": {
            "source": "csi_bench",
            "sampling_rate_hz": 100,
            "prediction_horizon": 1,
            "history_context_ms": 10,
        },
        "training": {
            "num_epochs": 1,
            "batch_size": 2,
            "learning_rate": 0.01,
            "gradient_clip_norm": None,
            "seed": 0,
            "checkpoint_dir": str(tmp_path),
        },
        "evaluation": {
            "output_dir": str(tmp_path),
        },
    }

    monkeypatch.setattr(module, "load_or_prepare_traces", lambda config: loaded_traces)
    monkeypatch.setattr(module, "normalize_traces_for_training", lambda config, traces: (traces, None))

    def fake_arrays(config, traces):
        captured["traces"] = traces
        return np.ones((2, 1, 1), dtype=np.float32), np.ones((2, 1), dtype=np.float32)

    monkeypatch.setattr(module, "supervised_arrays", fake_arrays)
    monkeypatch.setattr(module, "build_model", lambda config: object())
    monkeypatch.setattr(module, "checkpoint_path", lambda config: tmp_path / "supervised.pt")
    monkeypatch.setattr(module, "save_checkpoint", lambda *args, **kwargs: None)
    monkeypatch.setattr(module, "save_config", lambda *args, **kwargs: None)
    monkeypatch.setattr(module, "train_supervised_loop", lambda *args, **kwargs: [0.0])

    path = module.train_supervised(config)

    assert path == tmp_path / "supervised.pt"
    assert captured["traces"] is loaded_traces


def test_train_maml_accepts_csi_bench_processed_traces(monkeypatch, tmp_path):
    from src.cli import train_maml as module

    loaded_traces = [_trace("A", np.arange(8, dtype=float).reshape(8, 1))]
    captured = {}
    config = {
        "data": {
            "source": "csi_bench",
            "sampling_rate_hz": 100,
            "prediction_horizon": 1,
            "history_context_ms": 10,
        },
        "training": {
            "seed": 0,
            "checkpoint_dir": str(tmp_path),
        },
        "maml": {
            "num_outer_steps": 1,
            "meta_batch_size": 1,
            "inner_lr": 0.01,
            "outer_lr": 0.001,
            "inner_steps": 1,
        },
        "evaluation": {
            "output_dir": str(tmp_path),
        },
    }

    monkeypatch.setattr(module, "load_or_prepare_traces", lambda config: loaded_traces)
    monkeypatch.setattr(module, "normalize_traces_for_training", lambda config, traces: (traces, None))

    def fake_tasks(config, traces):
        captured["traces"] = traces
        return [{"task_id": "unit"}]

    monkeypatch.setattr(module, "_tasks", fake_tasks)
    monkeypatch.setattr(module, "build_model", lambda config: object())
    monkeypatch.setattr(module, "checkpoint_path", lambda config, name: tmp_path / f"{name}.pt")
    monkeypatch.setattr(module, "save_checkpoint", lambda *args, **kwargs: None)
    monkeypatch.setattr(module, "save_config", lambda *args, **kwargs: None)
    monkeypatch.setattr(module, "maml_meta_train", lambda *args, **kwargs: [0.0])

    path = module.train_maml(config)

    assert path == tmp_path / "maml.pt"
    assert captured["traces"] is loaded_traces


def test_evaluate_accepts_csi_bench_processed_traces_without_checkpoints(tmp_path):
    from src.cli import evaluate as module
    from src.data.manifests import save_manifest

    processed_dir = tmp_path / "processed"
    processed_dir.mkdir()
    trace_path = processed_dir / "c_trace.npz"
    _trace("C", np.arange(12, dtype=float).reshape(12, 1)).save_npz(trace_path)
    save_manifest(
        processed_dir / "manifest.json",
        {
            "source": "csi_bench",
            "traces": [
                {
                    "environment_id": "C",
                    "segment_id": "segment",
                    "path": str(trace_path),
                }
            ],
        },
    )
    config = {
        "data": {
            "source": "csi_bench",
            "processed_dir": str(processed_dir),
            "environments": ["A", "B", "C"],
            "normalize": False,
            "sampling_rate_hz": 100,
            "history_context_ms": 20,
            "history_window": 2,
            "prediction_horizon": 1,
            "prediction_horizons_ms": [10],
        },
        "training": {
            "checkpoint_dir": str(tmp_path / "missing_checkpoints"),
        },
        "maml": {
            "inner_lr": 0.01,
            "inner_steps": 1,
        },
        "evaluation": {
            "output_dir": str(tmp_path / "runs"),
            "support_sizes": [1],
            "guard_gap": 3,
        },
    }

    metrics_path = module.evaluate(config)

    metrics = metrics_path.read_text(encoding="utf-8")
    assert "persistence_support_1_horizon_1" in metrics
    assert "supervised_zero_shot" not in metrics


def test_evaluate_predict_annotation_resolves_for_static_type_tools():
    from src.cli.evaluate import _predict

    hints = typing.get_type_hints(_predict)

    assert issubclass(hints["model"], torch.nn.Module)


def test_train_supervised_allows_disabled_gradient_clipping(monkeypatch, tmp_path):
    from src.cli import train_supervised as module

    captured = {}
    config = {
        "data": {
            "source": "synthetic",
            "sampling_rate_hz": 100,
            "prediction_horizon": 1,
            "history_context_ms": 10,
        },
        "training": {
            "num_epochs": 1,
            "batch_size": 2,
            "learning_rate": 0.01,
            "gradient_clip_norm": None,
            "seed": 0,
            "checkpoint_dir": str(tmp_path),
        },
        "evaluation": {
            "output_dir": str(tmp_path),
        },
    }

    monkeypatch.setattr(module, "load_or_prepare_traces", lambda config: [])
    monkeypatch.setattr(module, "normalize_traces_for_training", lambda config, traces: (traces, None))
    monkeypatch.setattr(
        module,
        "supervised_arrays",
        lambda config, traces: (np.ones((2, 1, 1), dtype=np.float32), np.ones((2, 1), dtype=np.float32)),
    )
    monkeypatch.setattr(module, "build_model", lambda config: object())
    monkeypatch.setattr(module, "checkpoint_path", lambda config: tmp_path / "supervised.pt")
    monkeypatch.setattr(module, "save_checkpoint", lambda *args, **kwargs: None)
    monkeypatch.setattr(module, "save_config", lambda *args, **kwargs: None)

    def train_loop(model, x_train, y_train, **kwargs):
        captured.update(kwargs)
        return [0.0]

    monkeypatch.setattr(module, "train_supervised_loop", train_loop)

    module.train_supervised(config)

    assert captured["gradient_clip_norm"] is None


def test_merge_default_config_rejects_inconsistent_frame_overrides():
    from src.config.schema import merge_default_config

    with pytest.raises(ValueError, match="history_window"):
        merge_default_config(
            {
                "data": {
                    "sampling_rate_hz": 100,
                    "history_context_ms": 100,
                    "prediction_horizons_ms": [10, 20],
                    "history_window": 99,
                }
            }
        )

    with pytest.raises(ValueError, match="prediction_horizon"):
        merge_default_config(
            {
                "data": {
                    "sampling_rate_hz": 100,
                    "history_context_ms": 100,
                    "prediction_horizons_ms": [10, 20],
                    "prediction_horizon": 3,
                }
            }
        )


def test_trace_windows_records_physical_time_metadata(monkeypatch):
    from src.cli import train_supervised as module
    from src.data.windows import WindowedDataset

    captured = {}

    def fake_make_supervised_windows(trace, history_window, prediction_horizon, **kwargs):
        captured.update(
            {
                "history_window": history_window,
                "prediction_horizon": prediction_horizon,
                **kwargs,
            }
        )
        return WindowedDataset(
            X=np.ones((1, history_window, 1), dtype=np.float32),
            y=np.ones((1, 1), dtype=np.float32),
            metadata=[{}],
        )

    monkeypatch.setattr(module, "make_supervised_windows", fake_make_supervised_windows)
    config = {
        "data": {
            "history_window": 3,
            "prediction_horizon": 2,
            "sampling_rate_hz": 100,
            "history_context_ms": 30,
        }
    }

    module.trace_windows(config, _trace("A", np.arange(8, dtype=float).reshape(8, 1)))

    assert captured == {
        "history_window": 3,
        "prediction_horizon": 2,
        "sampling_rate_hz": 100,
        "history_context_ms": 30,
        "prediction_horizon_ms": 20.0,
    }


def test_normalize_traces_for_training_uses_only_train_environments():
    from src.cli.train_supervised import normalize_traces_for_training

    config = {
        "data": {
            "environments": ["A", "B", "C"],
            "normalize": True,
        }
    }
    traces = [
        _trace("A", [[1.0], [3.0], [5.0]]),
        _trace("B", [[7.0]]),
        _trace("C", [[1000.0]]),
    ]

    normalized, normalizer = normalize_traces_for_training(config, traces)

    assert normalizer.mean.tolist() == pytest.approx([4.0])
    assert normalizer.std.tolist() == pytest.approx([np.sqrt(5.0)])
    train_values = np.concatenate(
        [trace.csi_amplitude for trace in normalized if trace.environment_id in {"A", "B"}],
        axis=0,
    )
    assert float(train_values.mean()) == pytest.approx(0.0)
    assert float(train_values.std()) == pytest.approx(1.0)
    held_out = next(trace for trace in normalized if trace.environment_id == "C")
    assert held_out.csi_amplitude[0, 0] > 400.0


def test_evaluation_uses_same_query_for_different_support_sizes():
    from src.cli.evaluate import _support_query_for_c

    config = {
        "data": {
            "history_window": 2,
            "prediction_horizon": 1,
        },
        "evaluation": {
            "support_sizes": [2, 4],
            "guard_gap": 3,
        },
    }
    trace = _trace("C", np.arange(12, dtype=float).reshape(12, 1))

    _, _, query_x_small, query_y_small = _support_query_for_c(config, [trace], support_size=2)
    _, _, query_x_large, query_y_large = _support_query_for_c(config, [trace], support_size=4)

    np.testing.assert_allclose(query_x_small.numpy(), query_x_large.numpy())
    np.testing.assert_allclose(query_y_small.numpy(), query_y_large.numpy())


def test_evaluation_aggregates_all_held_out_c_traces():
    from src.cli.evaluate import _support_query_for_c

    config = {
        "data": {
            "history_window": 2,
            "prediction_horizon": 1,
        },
        "evaluation": {
            "support_sizes": [2],
            "guard_gap": 3,
        },
    }
    first = _trace("C", np.arange(12, dtype=float).reshape(12, 1))
    second = _trace("C", (100 + np.arange(12, dtype=float)).reshape(12, 1))

    support_x, support_y, query_x, query_y = _support_query_for_c(config, [first, second], support_size=2)

    assert support_x.shape == (4, 2, 1)
    assert support_y.shape == (4, 1)
    assert query_x.shape == (10, 2, 1)
    assert query_y.shape == (10, 1)
    np.testing.assert_allclose(support_y.squeeze().numpy(), [2.0, 3.0, 102.0, 103.0])
    np.testing.assert_allclose(query_y.squeeze().numpy(), [7.0, 8.0, 9.0, 10.0, 11.0, 107.0, 108.0, 109.0, 110.0, 111.0])


def test_horizon_checkpoint_path_rejects_generic_fallback(tmp_path):
    from src.cli.evaluate import _horizon_checkpoint_path

    config = {
        "training": {
            "checkpoint_dir": str(tmp_path),
        },
    }
    (tmp_path / "supervised.pt").write_bytes(b"generic")

    with pytest.raises(FileNotFoundError, match="supervised_horizon_2.pt"):
        _horizon_checkpoint_path(config, horizon_frames=2, name="supervised")


def test_support_query_requires_guard_gap_to_cover_history_and_horizon():
    from src.cli.evaluate import _support_query_for_c

    config = {
        "data": {
            "history_window": 3,
            "prediction_horizon": 2,
        },
        "evaluation": {
            "support_sizes": [2],
            "guard_gap": 4,
        },
    }
    trace = _trace("C", np.arange(20, dtype=float).reshape(20, 1))

    with pytest.raises(ValueError, match="guard_gap"):
        _support_query_for_c(config, [trace], support_size=2)


def test_maml_tasks_require_guard_gap_to_cover_history_and_horizon():
    from src.cli.train_maml import _tasks

    config = {
        "data": {
            "history_window": 3,
            "prediction_horizon": 2,
        },
        "evaluation": {
            "guard_gap": 4,
        },
        "maml": {
            "support_size": 2,
            "query_size": 2,
        },
    }
    trace = _trace("A", np.arange(20, dtype=float).reshape(20, 1))

    with pytest.raises(ValueError, match="guard_gap"):
        _tasks(config, [trace])


def test_synthetic_smoke_guard_gap_covers_configured_horizons():
    from src.config.schema import derive_frame_params, load_config, merge_default_config

    config = merge_default_config(load_config("configs/synthetic_smoke.yaml"))
    data = config["data"]
    derived = derive_frame_params(
        float(data["sampling_rate_hz"]),
        float(data["history_context_ms"]),
        list(data["prediction_horizons_ms"]),
    )
    required = int(derived["history_window"]) + max(int(horizon) for horizon in derived["prediction_horizons_frames"])

    assert int(config["evaluation"]["guard_gap"]) >= required

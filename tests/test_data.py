import json

import h5py
import numpy as np
import pytest

from src.data.manifests import load_manifest, save_manifest
from src.data.synthetic import generate_synthetic_trace, generate_synthetic_traces
from src.data.traces import CsiTrace


def test_csi_trace_save_load_npz_round_trips_arrays_and_metadata(tmp_path):
    trace = CsiTrace(
        source="unit",
        environment_id="A",
        session_id="session-1",
        segment_id="segment-1",
        timestamps=np.array([0.0, 0.5, 1.0]),
        csi_amplitude=np.array([[1.0, 2.0], [2.0, 3.0], [3.0, 4.0]]),
        metadata={"snr_db": 12, "tags": ["smoke", "npz"]},
    )

    path = tmp_path / "trace.npz"
    trace.save_npz(path)
    loaded = CsiTrace.load_npz(path)

    assert loaded.source == "unit"
    assert loaded.environment_id == "A"
    assert loaded.session_id == "session-1"
    assert loaded.segment_id == "segment-1"
    np.testing.assert_allclose(loaded.timestamps, trace.timestamps)
    np.testing.assert_allclose(loaded.csi_amplitude, trace.csi_amplitude)
    assert loaded.metadata == trace.metadata


def test_csi_trace_validate_coerces_array_like_inputs():
    trace = CsiTrace(
        source="unit",
        environment_id="A",
        session_id="session",
        segment_id="segment",
        timestamps=[0.0, 1.0, 2.0],
        csi_amplitude=[[1.0, 2.0], [2.0, 3.0], [3.0, 4.0]],
        metadata={},
    )

    trace.validate()

    assert isinstance(trace.timestamps, np.ndarray)
    assert isinstance(trace.csi_amplitude, np.ndarray)


@pytest.mark.parametrize(
    ("timestamps", "csi_amplitude", "message"),
    [
        (np.array([[0.0, 1.0]]), np.ones((2, 2)), "timestamps must be one-dimensional"),
        (np.array([0.0, 1.0]), np.ones(2), "csi_amplitude must be two-dimensional"),
        (np.array([0.0, 1.0]), np.ones((3, 2)), "same time length"),
        (np.array([0.0, 0.0]), np.ones((2, 2)), "strictly increasing"),
        (np.array([0.0, 1.0]), np.array([[1.0, np.nan], [2.0, 3.0]]), "finite"),
        (np.array([0.0, np.inf]), np.ones((2, 2)), "finite"),
    ],
)
def test_csi_trace_validate_rejects_invalid_arrays(timestamps, csi_amplitude, message):
    trace = CsiTrace(
        source="unit",
        environment_id="A",
        session_id="session",
        segment_id="segment",
        timestamps=timestamps,
        csi_amplitude=csi_amplitude,
        metadata={},
    )

    with pytest.raises(ValueError, match=message):
        trace.validate()


def test_manifest_load_save_supports_json_and_yaml(tmp_path):
    manifest = {"dataset": "synthetic", "environments": ["A", "B"], "length": 32}

    json_path = tmp_path / "manifest.json"
    yaml_path = tmp_path / "manifest.yaml"
    yml_path = tmp_path / "manifest.yml"

    save_manifest(json_path, manifest)
    assert json.loads(json_path.read_text()) == manifest
    assert load_manifest(json_path) == manifest

    save_manifest(yaml_path, manifest)
    assert load_manifest(yaml_path) == manifest

    save_manifest(yml_path, manifest)
    assert load_manifest(yml_path) == manifest


def test_synthetic_generates_multiple_environment_segments_with_distinct_patterns():
    traces = generate_synthetic_traces(
        environments=("A", "B", "C"),
        segments_per_env=2,
        length=16,
        num_subcarriers=4,
        seed=7,
    )

    assert len(traces) == 6
    assert {trace.environment_id for trace in traces} == {"A", "B", "C"}
    assert all(trace.metadata["synthetic"]["length"] == 16 for trace in traces)
    assert all(trace.metadata["synthetic"]["num_subcarriers"] == 4 for trace in traces)

    env_means = {
        env: np.mean([trace.csi_amplitude.mean(axis=0) for trace in traces if trace.environment_id == env], axis=0)
        for env in ("A", "B", "C")
    }
    assert not np.allclose(env_means["A"], env_means["B"])
    assert not np.allclose(env_means["A"], env_means["C"])


def test_synthetic_default_profile_does_not_attach_event_metadata():
    traces = generate_synthetic_traces(
        environments=("A", "B"),
        segments_per_env=2,
        length=16,
        num_subcarriers=4,
        seed=7,
    )

    assert all("event_type" not in trace.metadata["synthetic"] for trace in traces)
    assert all("synthetic_profile" not in trace.metadata["synthetic"] for trace in traces)


def test_synthetic_toy_maml_profile_attaches_varied_event_metadata():
    traces = generate_synthetic_traces(
        environments=("A", "B", "C"),
        segments_per_env=4,
        length=64,
        num_subcarriers=4,
        seed=7,
        synthetic_profile="toy_maml_events",
    )

    events = [trace.metadata["synthetic"] for trace in traces]
    signatures = {
        (
            event["event_type"],
            event["event_start_frame"],
            event["event_duration"],
            event["event_magnitude"],
        )
        for event in events
    }

    assert len(traces) == 12
    assert all(event["synthetic_profile"] == "toy_maml_events" for event in events)
    assert {event["event_type"] for event in events} == {"trend_shift", "occlusion"}
    assert len(signatures) > 3
    assert all(0 <= event["event_start_frame"] < 64 for event in events)
    assert max(event["event_start_frame"] for event in events) <= 64 // 3


def test_generate_synthetic_trace_is_seed_reproducible():
    first = generate_synthetic_trace("A", "seg-0", length=12, num_subcarriers=3, seed=11)
    second = generate_synthetic_trace("A", "seg-0", length=12, num_subcarriers=3, seed=11)

    np.testing.assert_allclose(first.timestamps, second.timestamps)
    np.testing.assert_allclose(first.csi_amplitude, second.csi_amplitude)


def test_generate_synthetic_trace_can_make_persistence_nontrivial():
    trace = generate_synthetic_trace(
        "A",
        "seg-0",
        length=48,
        num_subcarriers=8,
        seed=5,
        noise_std=0.08,
        temporal_amplitude=0.8,
    )

    step_mae = np.mean(np.abs(trace.csi_amplitude[1:] - trace.csi_amplitude[:-1]))

    assert trace.metadata["synthetic"]["temporal_amplitude"] == 0.8
    assert step_mae > 0.08


def test_motion_source_freq_time_shape_converts_to_time_subcarriers():
    from src.data.csi_bench_adapter import _as_motion_source_amplitude

    raw = np.arange(232 * 500, dtype=np.float32).reshape(232, 500, 1)
    amplitude, metadata = _as_motion_source_amplitude(raw)
    expected = raw.squeeze().T.reshape(500, 4, 58).mean(axis=1)

    assert amplitude.shape == (500, 58)
    assert metadata["transposed_from_freq_time"] is True
    assert metadata["mimo_channel_average"] == {
        "applied": True,
        "channels": 4,
        "subcarriers": 58,
    }
    np.testing.assert_allclose(amplitude, expected)


def test_motion_source_conversion_uses_configured_subcarrier_count():
    from src.data.csi_bench_adapter import _as_motion_source_amplitude

    raw = np.arange(208 * 500, dtype=np.float32).reshape(208, 500, 1)
    amplitude, metadata = _as_motion_source_amplitude(raw, num_subcarriers=52, num_mimo_channels=4)
    expected = raw.squeeze().T.reshape(500, 4, 52).mean(axis=1)

    assert amplitude.shape == (500, 52)
    assert metadata["expected_feature_dim"] == 208
    np.testing.assert_allclose(amplitude, expected)


def test_filter_invalid_frames_reports_quality_counts():
    from src.data.csi_bench_adapter import _filter_invalid_frames

    csi = np.array(
        [
            [1.0, 2.0],
            [0.0, 0.0],
            [np.nan, 1.0],
            [3.0, 4.0],
        ],
        dtype=np.float32,
    )

    filtered, metadata = _filter_invalid_frames(csi)

    np.testing.assert_allclose(filtered, np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32))
    assert metadata["original_timesteps"] == 4
    assert metadata["valid_timesteps"] == 2
    assert metadata["removed_zero_frames"] == 1
    assert metadata["removed_nonfinite_frames"] == 1
    assert metadata["removed_frame_fraction"] == pytest.approx(0.5)


def test_save_motion_source_subset_writes_role_manifest(tmp_path):
    from src.data.csi_bench_adapter import save_motion_source_subset
    from src.data.manifests import load_manifest

    raw_dir = tmp_path / "MotionSourceRecognition"
    metadata_dir = raw_dir / "metadata"
    metadata_dir.mkdir(parents=True)

    rows = []
    for raw_env, role_env in {"E13": "A", "E18": "B", "E16": "C"}.items():
        rel_path = f"./sub_Human/user_U01/act_Walking/env_{raw_env}/device_HP/session_{role_env}__freq232.h5"
        path = raw_dir / rel_path.removeprefix("./")
        path.parent.mkdir(parents=True, exist_ok=True)
        with h5py.File(path, "w") as handle:
            handle.create_dataset("CSI_amps", data=np.ones((232, 500, 1), dtype=np.float32))
        rows.append(
            ",".join(
                [
                    f"Human_U01_Walking_HP_{role_env}",
                    rel_path,
                    "Human",
                    "U01",
                    "Walking",
                    raw_env,
                    "HP",
                    role_env,
                    "Human",
                    "easy",
                ]
            )
        )
    (metadata_dir / "sample_metadata.csv").write_text(
        "id,file_path,subject,user,activity,environment,device,session,label,difficulty\n"
        + "\n".join(rows)
        + "\n",
        encoding="utf-8",
    )

    output_dir = tmp_path / "processed"
    saved = save_motion_source_subset(
        raw_dir,
        output_dir,
        per_environment_limit=1,
        max_candidates_per_environment=1,
    )
    manifest = load_manifest(output_dir / "manifest.json")

    assert len(saved) == 3
    assert {item["environment_id"] for item in manifest["traces"]} == {"A", "B", "C"}
    assert {item["raw_environment_id"] for item in manifest["traces"]} == {"E13", "E18", "E16"}
    assert all(item["num_subcarriers"] == 58 for item in manifest["traces"])


def test_save_motion_source_subset_records_adaptive_dynamism_labels(tmp_path):
    from src.data.csi_bench_adapter import save_motion_source_subset
    from src.data.manifests import load_manifest

    raw_dir = tmp_path / "MotionSourceRecognition"
    metadata_dir = raw_dir / "metadata"
    metadata_dir.mkdir(parents=True)
    rows = []
    for session, scale in [("low", 0.0), ("high", 1.0)]:
        rel_path = f"./sub_Human/user_U01/act_Walking/env_E13/device_HP/session_{session}__freq232.h5"
        path = raw_dir / rel_path.removeprefix("./")
        path.parent.mkdir(parents=True, exist_ok=True)
        values = np.ones((232, 500, 1), dtype=np.float32)
        values[:, 250:, :] += scale
        with h5py.File(path, "w") as handle:
            handle.create_dataset("CSI_amps", data=values)
        rows.append(
            ",".join(
                [
                    f"Human_U01_Walking_HP_{session}",
                    rel_path,
                    "Human",
                    "U01",
                    "Walking",
                    "E13",
                    "HP",
                    session,
                    "Human",
                    "easy",
                ]
            )
        )
    (metadata_dir / "sample_metadata.csv").write_text(
        "id,file_path,subject,user,activity,environment,device,session,label,difficulty\n"
        + "\n".join(rows)
        + "\n",
        encoding="utf-8",
    )

    output_dir = tmp_path / "processed"
    save_motion_source_subset(
        raw_dir,
        output_dir,
        environment_role_map={"E13": "A"},
        per_environment_limit=2,
        max_candidates_per_environment=2,
    )
    manifest = load_manifest(output_dir / "manifest.json")
    dynamism = [item["dynamism"] for item in manifest["traces"]]

    assert {item["dynamic_score_rank"] for item in dynamism} == {1, 2}
    assert {item["is_dynamic_adaptive"] for item in dynamism} == {True, False}
    assert all(0.0 <= item["candidate_score_percentile"] <= 1.0 for item in dynamism)


def test_save_motion_source_subset_records_skipped_low_quality_candidates(tmp_path):
    from src.data.csi_bench_adapter import save_motion_source_subset
    from src.data.manifests import load_manifest

    raw_dir = tmp_path / "MotionSourceRecognition"
    metadata_dir = raw_dir / "metadata"
    metadata_dir.mkdir(parents=True)
    rows = []
    for session, value in [("bad", 0.0), ("good", 1.0)]:
        rel_path = f"./sub_Human/user_U01/act_Walking/env_E13/device_HP/session_{session}__freq232.h5"
        path = raw_dir / rel_path.removeprefix("./")
        path.parent.mkdir(parents=True, exist_ok=True)
        with h5py.File(path, "w") as handle:
            handle.create_dataset("CSI_amps", data=np.full((232, 500, 1), value, dtype=np.float32))
        rows.append(
            ",".join(
                [
                    f"Human_U01_Walking_HP_{session}",
                    rel_path,
                    "Human",
                    "U01",
                    "Walking",
                    "E13",
                    "HP",
                    session,
                    "Human",
                    "easy",
                ]
            )
        )
    (metadata_dir / "sample_metadata.csv").write_text(
        "id,file_path,subject,user,activity,environment,device,session,label,difficulty\n"
        + "\n".join(rows)
        + "\n",
        encoding="utf-8",
    )

    output_dir = tmp_path / "processed"
    save_motion_source_subset(
        raw_dir,
        output_dir,
        environment_role_map={"E13": "A"},
        per_environment_limit=2,
        max_candidates_per_environment=2,
    )
    manifest = load_manifest(output_dir / "manifest.json")

    assert len(manifest["traces"]) == 1
    assert manifest["skipped_traces"][0]["segment_id"] == "Human_U01_Walking_HP_bad"
    assert manifest["skipped_traces"][0]["reason"] == "too_few_valid_frames"
    assert manifest["skipped_traces"][0]["filter_quality"]["removed_zero_frames"] == 500


def test_synthetic_trend_shift_changes_amplitude_after_event():
    trace = generate_synthetic_trace(
        "A", "trend-seg", length=60, num_subcarriers=4, seed=10,
        event_type="trend_shift", event_start_frame=20, event_duration=10, event_magnitude=0.5,
    )
    before = np.mean(trace.csi_amplitude[5:15])
    after = np.mean(trace.csi_amplitude[40:50])
    assert after > before + 0.1
    assert trace.metadata["synthetic"]["event_type"] == "trend_shift"


def test_synthetic_occlusion_fade_reduces_amplitude_after_event():
    trace = generate_synthetic_trace(
        "B", "occ-seg", length=60, num_subcarriers=4, seed=20,
        event_type="occlusion", event_start_frame=20, event_duration=15, event_magnitude=0.8,
    )
    before = np.mean(trace.csi_amplitude[5:15])
    after = np.mean(trace.csi_amplitude[40:55])
    assert after < before * 0.9
    assert trace.metadata["synthetic"]["event_type"] == "occlusion"


def test_synthetic_unknown_event_type_raises():
    import pytest
    with pytest.raises(ValueError, match="unknown event_type"):
        generate_synthetic_trace(
            "A", "bad", length=30, num_subcarriers=2, seed=0,
            event_type="explosion", event_start_frame=5,
        )


def test_synthetic_event_without_start_frame_raises():
    import pytest
    with pytest.raises(ValueError, match="event_start_frame is required"):
        generate_synthetic_trace(
            "A", "bad", length=30, num_subcarriers=2, seed=0,
            event_type="trend_shift",
        )


@pytest.mark.parametrize("event_start_frame", [-1, 30])
def test_synthetic_event_start_frame_must_be_within_trace(event_start_frame):
    with pytest.raises(ValueError, match="event_start_frame"):
        generate_synthetic_trace(
            "A", "bad", length=30, num_subcarriers=2, seed=0,
            event_type="trend_shift", event_start_frame=event_start_frame,
        )

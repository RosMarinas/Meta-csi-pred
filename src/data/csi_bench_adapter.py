from __future__ import annotations

from pathlib import Path
from typing import Any

import csv
import h5py
import numpy as np

from src.data.manifests import save_manifest
from src.data.traces import CsiTrace
from src.data.windows import make_supervised_windows
from src.evaluation.metrics import compute_metrics


def rolling_variance(
    csi_amplitude: np.ndarray,
    window: int = 10,
) -> np.ndarray:
    """Per-subcarrier rolling variance over a sliding window.

    Returns shape (T - window + 1, S) where each row is the variance
    within that window.  Low values indicate stationary segments.
    """
    T, S = csi_amplitude.shape
    if window > T:
        return np.empty((0, S))
    kernel = np.ones(window) / window
    mean = np.apply_along_axis(lambda x: np.convolve(x, kernel, mode="valid"), 0, csi_amplitude)
    sq_mean = np.apply_along_axis(lambda x: np.convolve(x**2, kernel, mode="valid"), 0, csi_amplitude)
    return sq_mean - mean**2


def autocorrelation_decay(
    csi_amplitude: np.ndarray,
    max_lag: int | None = None,
) -> float:
    """Average number of lags for per-subcarrier ACF to drop below 1/e.

    A fast decay (small value) indicates low temporal correlation →
    more dynamic / less predictable signal.
    A slow decay (large value) indicates strong temporal correlation →
    stationary / Persistence-friendly signal.
    """
    T, S = csi_amplitude.shape
    max_lag = max_lag or min(T // 2, 50)
    decays: list[float] = []
    for s in range(S):
        series = csi_amplitude[:, s]
        mean = np.mean(series)
        var = np.var(series)
        if var < 1e-12:
            continue
        acf = np.correlate(series - mean, series - mean, mode="full")[T - 1 : T + max_lag] / (var * T)
        cross = np.where(acf < 1.0 / np.e)[0]
        decays.append(float(cross[0]) if len(cross) > 0 else float(max_lag))
    return float(np.mean(decays)) if decays else float(max_lag)


def long_term_amplitude_delta(
    csi_amplitude: np.ndarray,
    ratio: float = 0.25,
) -> float:
    """Normalised difference between the last and first *ratio* fraction of frames.

    Returns ``|mean(tail) - mean(head)| / (mean(total) + eps)``.
    A large delta indicates a non-stationary shift over the trace length.
    """
    T = csi_amplitude.shape[0]
    split = max(1, int(T * ratio))
    head = float(np.mean(csi_amplitude[:split]))
    tail = float(np.mean(csi_amplitude[-split:]))
    total = float(np.mean(csi_amplitude))
    eps = 1e-10
    return abs(tail - head) / (total + eps)


def classify_dynamism(
    csi_amplitude: np.ndarray,
    *,
    rv_window: int = 10,
    rv_threshold: float = 0.01,
    ac_decay_threshold: float = 5.0,
    delta_threshold: float = 0.05,
) -> dict[str, Any]:
    """Compute all three dynamism indicators and classify the trace.

    Returns a dict with individual metrics and a boolean ``is_dynamic``
    that is True when at least two of the three indicators exceed their
    respective thresholds.
    """
    rv = rolling_variance(csi_amplitude, window=rv_window)
    rv_mean = float(np.mean(rv)) if rv.size > 0 else 0.0
    ac_decay = autocorrelation_decay(csi_amplitude)
    delta = long_term_amplitude_delta(csi_amplitude)

    flags = [
        rv_mean > rv_threshold,
        ac_decay < ac_decay_threshold,
        delta > delta_threshold,
    ]
    return {
        "rolling_variance_mean": rv_mean,
        "autocorrelation_decay_lags": ac_decay,
        "amplitude_delta": delta,
        "dynamic_score": dynamism_score(rv_mean, ac_decay, delta),
        "is_dynamic": sum(flags) >= 2,
    }


def dynamism_score(
    rolling_variance_mean: float,
    autocorrelation_decay_lags: float,
    amplitude_delta: float,
) -> float:
    """Continuous score for ranking short task clips by observed dynamics."""
    return float(
        np.log1p(max(rolling_variance_mean, 0.0))
        + (1.0 / (1.0 + max(autocorrelation_decay_lags, 0.0)))
        + max(amplitude_delta, 0.0)
    )


def inspect_csi_bench_file(path: str | Path) -> dict[str, Any]:
    input_path = Path(path)
    info: dict[str, Any] = {"path": str(input_path), "status": "unsupported", "fields": {}}
    if not input_path.exists():
        info["reason"] = "file does not exist"
        return info

    suffix = input_path.suffix.lower()
    try:
        if suffix == ".npz":
            with np.load(input_path) as data:
                info["fields"] = {name: list(data[name].shape) for name in data.files}
            info["status"] = "inspectable"
            return info
        if suffix in {".h5", ".hdf5"}:
            fields: dict[str, list[int]] = {}
            with h5py.File(input_path, "r") as handle:
                handle.visititems(
                    lambda name, obj: fields.setdefault(name, list(obj.shape))
                    if hasattr(obj, "shape")
                    else None
                )
            info["fields"] = fields
            info["status"] = "inspectable"
            return info
    except Exception as exc:  # pragma: no cover - defensive probe path
        info["reason"] = str(exc)
        return info

    info["reason"] = "format not recognized; CSI-Bench public field names are not fixed in this adapter"
    return info


def _as_motion_source_amplitude(
    raw_csi: np.ndarray,
    *,
    num_subcarriers: int = 58,
    num_mimo_channels: int = 4,
) -> tuple[np.ndarray, dict[str, Any]]:
    squeezed = np.asarray(raw_csi).squeeze()
    if squeezed.ndim != 2:
        raise ValueError(f"CSI_amps must become two-dimensional after squeeze; got {squeezed.shape}")

    expected_feature_dim = int(num_subcarriers) * int(num_mimo_channels)
    transposed = False
    if squeezed.shape[0] == expected_feature_dim and squeezed.shape[1] != expected_feature_dim:
        squeezed = squeezed.T
        transposed = True

    if squeezed.shape[1] == expected_feature_dim:
        time_length = squeezed.shape[0]
        amplitude = squeezed.reshape(time_length, int(num_mimo_channels), int(num_subcarriers)).mean(axis=1)
        channel_average = {
            "applied": True,
            "channels": int(num_mimo_channels),
            "subcarriers": int(num_subcarriers),
        }
    elif squeezed.shape[1] % int(num_subcarriers) == 0:
        time_length = squeezed.shape[0]
        channels = squeezed.shape[1] // int(num_subcarriers)
        amplitude = squeezed.reshape(time_length, channels, int(num_subcarriers)).mean(axis=1)
        channel_average = {
            "applied": True,
            "channels": int(channels),
            "subcarriers": int(num_subcarriers),
            "reason": "feature dimension was divisible by configured subcarriers but not expected MIMO channels",
        }
    else:
        amplitude = squeezed
        channel_average = {
            "applied": False,
            "reason": "feature dimension is not divisible by configured subcarriers",
        }

    return amplitude.astype(np.float32), {
        "squeezed_shape": list(squeezed.shape),
        "expected_feature_dim": expected_feature_dim,
        "transposed_from_freq_time": transposed,
        "mimo_channel_average": channel_average,
    }


def _load_motion_source_amplitude(
    path: Path,
    h5_key: str = "CSI_amps",
    *,
    num_subcarriers: int = 58,
    num_mimo_channels: int = 4,
) -> tuple[np.ndarray, dict[str, Any]]:
    with h5py.File(path, "r") as handle:
        if h5_key not in handle:
            raise KeyError(f"missing HDF5 key {h5_key!r} in {path}")
        raw_csi = np.asarray(handle[h5_key])

    amplitude, transform_metadata = _as_motion_source_amplitude(
        raw_csi,
        num_subcarriers=num_subcarriers,
        num_mimo_channels=num_mimo_channels,
    )
    transform_metadata.update(
        {
            "h5_key": h5_key,
            "raw_csi_shape": list(raw_csi.shape),
        }
    )
    return amplitude, transform_metadata


def _filter_invalid_frames(csi_amplitude: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    finite = np.all(np.isfinite(csi_amplitude), axis=1)
    zero = finite & np.all(csi_amplitude == 0, axis=1)
    keep = finite & ~zero
    original = int(csi_amplitude.shape[0])
    valid = int(np.count_nonzero(keep))
    return csi_amplitude[keep], {
        "original_timesteps": original,
        "valid_timesteps": valid,
        "removed_nonfinite_frames": int(np.count_nonzero(~finite)),
        "removed_zero_frames": int(np.count_nonzero(zero)),
        "removed_nonfinite_or_zero_frames": int(original - valid),
        "removed_frame_fraction": 0.0 if original == 0 else float((original - valid) / original),
    }


def _motion_source_rows(raw_dir: Path) -> list[dict[str, str]]:
    metadata_path = raw_dir / "metadata" / "sample_metadata.csv"
    if not metadata_path.exists():
        raise FileNotFoundError(f"missing CSI-Bench metadata: {metadata_path}")
    with metadata_path.open("r", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _round_robin_by_group(rows: list[dict[str, str]], limit: int) -> list[dict[str, str]]:
    groups: dict[tuple[str, str], list[dict[str, str]]] = {}
    for row in rows:
        groups.setdefault((row["activity"], row["user"]), []).append(row)
    for group_rows in groups.values():
        group_rows.sort(key=lambda item: item["id"])

    selected: list[dict[str, str]] = []
    keys = sorted(groups)
    index = 0
    while len(selected) < limit:
        added = False
        for key in keys:
            group_rows = groups[key]
            if index < len(group_rows):
                selected.append(group_rows[index])
                added = True
                if len(selected) >= limit:
                    break
        if not added:
            break
        index += 1
    return selected


def _raw_file_for_row(raw_dir: Path, row: dict[str, str]) -> Path:
    return raw_dir / row["file_path"].removeprefix("./")


def convert_motion_source_row_to_trace(
    raw_dir: str | Path,
    row: dict[str, str],
    *,
    environment_id: str,
    split_role: str,
    sampling_rate_hz: float = 100.0,
    h5_key: str = "CSI_amps",
    num_subcarriers: int = 58,
    num_mimo_channels: int = 4,
) -> CsiTrace:
    raw_root = Path(raw_dir)
    raw_path = _raw_file_for_row(raw_root, row)
    csi_amplitude, transform_metadata = _load_motion_source_amplitude(
        raw_path,
        h5_key=h5_key,
        num_subcarriers=num_subcarriers,
        num_mimo_channels=num_mimo_channels,
    )
    csi_amplitude, filter_metadata = _filter_invalid_frames(csi_amplitude)
    if csi_amplitude.shape[0] < 2:
        raise ValueError(f"not enough valid CSI frames after filtering: {raw_path}; {filter_metadata}")

    timestamps = np.arange(csi_amplitude.shape[0], dtype=np.float64) / float(sampling_rate_hz)
    dynamism = classify_dynamism(csi_amplitude)
    metadata = {
        "raw_file_path": str(raw_path),
        "raw_dataset": "MotionSourceRecognition",
        "raw_environment_id": row["environment"],
        "subject": row["subject"],
        "user": row["user"],
        "activity": row["activity"],
        "device": row["device"],
        "label": row["label"],
        "difficulty": row["difficulty"],
        "split_role": split_role,
        "sampling_rate_hz": float(sampling_rate_hz),
        "timestamps_reconstructed": True,
        "resampled": False,
        "subcarrier_padding_or_crop": "none",
        "normalization_source": "not_applied",
        "dynamism": dynamism,
        **transform_metadata,
        **filter_metadata,
    }
    return CsiTrace(
        source="csi_bench",
        environment_id=environment_id,
        session_id=row["session"],
        segment_id=row["id"],
        timestamps=timestamps,
        csi_amplitude=csi_amplitude,
        metadata=metadata,
    ).validate()


def _select_motion_source_rows_with_skips(
    raw_dir: str | Path,
    *,
    environment_role_map: dict[str, str],
    per_environment_limit: int,
    max_candidates_per_environment: int,
    sampling_rate_hz: float = 100.0,
    h5_key: str = "CSI_amps",
    num_subcarriers: int = 58,
    num_mimo_channels: int = 4,
) -> tuple[list[tuple[dict[str, str], str, dict[str, Any]]], list[dict[str, Any]]]:
    raw_root = Path(raw_dir)
    rows = [
        row
        for row in _motion_source_rows(raw_root)
        if row["subject"] == "Human"
        and row["device"] == "HP"
        and row["environment"] in environment_role_map
    ]

    selected: list[tuple[dict[str, str], str, dict[str, Any]]] = []
    skipped: list[dict[str, Any]] = []
    for raw_env in sorted(environment_role_map):
        env_rows = [row for row in rows if row["environment"] == raw_env]
        candidates = _round_robin_by_group(env_rows, max_candidates_per_environment)
        scored: list[tuple[float, dict[str, str], dict[str, Any]]] = []
        for row in candidates:
            raw_path = _raw_file_for_row(raw_root, row)
            try:
                csi_amplitude, _ = _load_motion_source_amplitude(
                    raw_path,
                    h5_key=h5_key,
                    num_subcarriers=num_subcarriers,
                    num_mimo_channels=num_mimo_channels,
                )
            except Exception as exc:
                skipped.append(
                    {
                        "segment_id": row["id"],
                        "raw_environment_id": row["environment"],
                        "raw_file_path": str(raw_path),
                        "reason": "load_failed",
                        "detail": str(exc),
                    }
                )
                continue
            csi_amplitude, filter_metadata = _filter_invalid_frames(csi_amplitude)
            if csi_amplitude.shape[0] < 2:
                skipped.append(
                    {
                        "segment_id": row["id"],
                        "raw_environment_id": row["environment"],
                        "raw_file_path": str(raw_path),
                        "reason": "too_few_valid_frames",
                        "filter_quality": filter_metadata,
                    }
                )
                continue
            dynamism = classify_dynamism(csi_amplitude)
            dynamism.update(filter_metadata)
            scored.append((float(dynamism["dynamic_score"]), row, dynamism))

        scored.sort(key=lambda item: (-item[0], item[1]["id"]))
        selected_scores = [score for score, _, _ in scored[:per_environment_limit]]
        median_selected_score = float(np.median(selected_scores)) if selected_scores else 0.0
        denominator = max(len(scored) - 1, 1)
        for rank, (score, row, dynamism) in enumerate(scored[:per_environment_limit], start=1):
            dynamism = dict(dynamism)
            dynamism["dynamic_score_rank"] = rank
            dynamism["candidate_score_percentile"] = float(1.0 - ((rank - 1) / denominator))
            dynamism["is_dynamic_adaptive"] = bool(score >= median_selected_score)
            selected.append((row, environment_role_map[raw_env], dynamism))
    return selected, skipped


def select_motion_source_rows(
    raw_dir: str | Path,
    *,
    environment_role_map: dict[str, str],
    per_environment_limit: int,
    max_candidates_per_environment: int,
    sampling_rate_hz: float = 100.0,
    h5_key: str = "CSI_amps",
    num_subcarriers: int = 58,
    num_mimo_channels: int = 4,
) -> list[tuple[dict[str, str], str, dict[str, Any]]]:
    selected, _ = _select_motion_source_rows_with_skips(
        raw_dir,
        environment_role_map=environment_role_map,
        per_environment_limit=per_environment_limit,
        max_candidates_per_environment=max_candidates_per_environment,
        sampling_rate_hz=sampling_rate_hz,
        h5_key=h5_key,
        num_subcarriers=num_subcarriers,
        num_mimo_channels=num_mimo_channels,
    )
    return selected


def _manifest_item(path: Path, trace: CsiTrace, split_role: str) -> dict[str, Any]:
    return {
        "path": str(path),
        "source": trace.source,
        "environment_id": trace.environment_id,
        "raw_environment_id": trace.metadata["raw_environment_id"],
        "session_id": trace.session_id,
        "segment_id": trace.segment_id,
        "split_role": split_role,
        "activity": trace.metadata["activity"],
        "user": trace.metadata["user"],
        "num_timesteps": int(trace.csi_amplitude.shape[0]),
        "num_subcarriers": int(trace.csi_amplitude.shape[1]),
        "dynamism": trace.metadata["dynamism"],
    }


def save_motion_source_subset(
    raw_dir: str | Path,
    output_dir: str | Path,
    *,
    environment_role_map: dict[str, str] | None = None,
    split_roles: dict[str, str] | None = None,
    per_environment_limit: int = 100,
    max_candidates_per_environment: int = 1000,
    sampling_rate_hz: float = 100.0,
    h5_key: str = "CSI_amps",
    num_subcarriers: int = 58,
    num_mimo_channels: int = 4,
) -> list[Path]:
    raw_root = Path(raw_dir)
    output_root = Path(output_dir)
    environment_role_map = environment_role_map or {"E13": "A", "E18": "B", "E16": "C"}
    split_roles = split_roles or {"A": "meta_train", "B": "meta_train", "C": "meta_test"}
    output_root.mkdir(parents=True, exist_ok=True)

    selected, skipped = _select_motion_source_rows_with_skips(
        raw_root,
        environment_role_map=environment_role_map,
        per_environment_limit=per_environment_limit,
        max_candidates_per_environment=max_candidates_per_environment,
        sampling_rate_hz=sampling_rate_hz,
        h5_key=h5_key,
        num_subcarriers=num_subcarriers,
        num_mimo_channels=num_mimo_channels,
    )

    manifest: dict[str, Any] = {
        "source": "csi_bench",
        "raw_dataset": "MotionSourceRecognition",
        "selection": {
            "environment_role_map": environment_role_map,
            "split_roles": split_roles,
            "per_environment_limit": per_environment_limit,
            "max_candidates_per_environment": max_candidates_per_environment,
            "strategy": "human_hp_candidates_ranked_by_dynamism_score",
        },
        "traces": [],
        "skipped_traces": skipped,
    }
    saved_paths: list[Path] = []
    for row, env_id, selection_dynamism in selected:
        split_role = split_roles[env_id]
        trace = convert_motion_source_row_to_trace(
            raw_root,
            row,
            environment_id=env_id,
            split_role=split_role,
            sampling_rate_hz=sampling_rate_hz,
            h5_key=h5_key,
            num_subcarriers=num_subcarriers,
            num_mimo_channels=num_mimo_channels,
        )
        trace.metadata["dynamism"].update(selection_dynamism)
        trace_dir = output_root / env_id
        trace_dir.mkdir(parents=True, exist_ok=True)
        path = trace_dir / f"{trace.segment_id}.npz"
        trace.save_npz(path)
        saved_paths.append(path)
        manifest["traces"].append(_manifest_item(path, trace, split_role))

    save_manifest(output_root / "manifest.json", manifest)
    return saved_paths


def load_all_motion_source_traces(
    raw_dir: str | Path,
    *,
    subjects: list[str] | None = None,
    per_source_limit: int = 50,
    sampling_rate_hz: float = 100.0,
    h5_key: str = "CSI_amps",
    num_subcarriers: int = 58,
    num_mimo_channels: int = 4,
) -> list[CsiTrace]:
    """Load CSI traces from **all** motion source categories (not just Human/HP).

    Unlike :func:`select_motion_source_rows`, this function does not filter by
    subject or device.  It reads the metadata CSV, groups rows by subject, and
    selects up to ``per_source_limit`` rows per subject.

    Args:
        raw_dir: Path to the ``MotionSourceRecognition`` directory.
        subjects: List of subjects to include.  If ``None``, includes all
            subjects present in the metadata.
        per_source_limit: Maximum number of traces to load per subject.
        sampling_rate_hz: Sampling rate for constructing timestamps.
        h5_key: HDF5 dataset key for CSI amplitude data.
        num_subcarriers: Number of subcarriers in the CSI data.
        num_mimo_channels: Number of MIMO channels to average over.

    Returns:
        List of validated :class:`CsiTrace` objects, one per selected row.
    """
    raw_root = Path(raw_dir)
    all_rows = _motion_source_rows(raw_root)

    # Group by subject
    by_subject: dict[str, list[dict[str, str]]] = {}
    for row in all_rows:
        subj = row["subject"]
        if subjects is not None and subj not in subjects:
            continue
        by_subject.setdefault(subj, []).append(row)

    traces: list[CsiTrace] = []
    skipped: list[dict[str, Any]] = []
    for subj in sorted(by_subject):
        group = by_subject[subj]
        # Round-robin across (activity, user) groups to get diversity
        candidates = _round_robin_by_group(group, max(per_source_limit, len(group)))
        loaded = 0
        for row in candidates[:per_source_limit]:
            raw_path = _raw_file_for_row(raw_root, row)
            try:
                csi_amplitude, transform_meta = _load_motion_source_amplitude(
                    raw_path,
                    h5_key=h5_key,
                    num_subcarriers=num_subcarriers,
                    num_mimo_channels=num_mimo_channels,
                )
            except Exception as exc:
                skipped.append({"segment_id": row["id"], "reason": "load_failed", "detail": str(exc)})
                continue
            csi_amplitude, filter_meta = _filter_invalid_frames(csi_amplitude)
            if csi_amplitude.shape[0] < 10:
                skipped.append({"segment_id": row["id"], "reason": "too_few_valid_frames"})
                continue
            dynamism = classify_dynamism(csi_amplitude)
            timestamps = np.arange(csi_amplitude.shape[0], dtype=np.float64) / float(sampling_rate_hz)
            trace = CsiTrace(
                source="csi_bench",
                environment_id=f"sub_{subj}",
                session_id=row["session"],
                segment_id=row["id"],
                timestamps=timestamps,
                csi_amplitude=csi_amplitude,
                metadata={
                    "raw_dataset": "MotionSourceRecognition",
                    "subject": subj,
                    "user": row["user"],
                    "activity": row["activity"],
                    "environment": row["environment"],
                    "device": row["device"],
                    "session": row["session"],
                    "raw_file_path": str(raw_path),
                    "sampling_rate_hz": float(sampling_rate_hz),
                    "dynamism": dynamism,
                    **transform_meta,
                    **filter_meta,
                },
            ).validate()
            traces.append(trace)
            loaded += 1
    return traces


def persistence_horizon_sweep(
    traces: list[CsiTrace],
    *,
    sampling_rate_hz: float,
    history_context_ms: float,
    prediction_horizons_ms: list[float],
    support_sizes: list[int],
) -> dict[str, Any]:
    held_out = [trace for trace in traces if trace.environment_id == "C"]
    if not held_out:
        raise ValueError("held-out environment C is missing")

    frame_interval_ms = 1000.0 / float(sampling_rate_hz)
    history_window = max(1, round(float(history_context_ms) / frame_interval_ms))
    max_support_size = max(int(size) for size in support_sizes)
    results: dict[str, Any] = {}
    for horizon_ms in prediction_horizons_ms:
        horizon_frames = max(1, round(float(horizon_ms) / frame_interval_ms))
        guard_gap = history_window + horizon_frames
        predictions: list[np.ndarray] = []
        targets: list[np.ndarray] = []
        num_query_windows = 0
        for trace in held_out:
            dataset = make_supervised_windows(
                trace,
                history_window,
                horizon_frames,
                sampling_rate_hz=sampling_rate_hz,
                history_context_ms=history_context_ms,
                prediction_horizon_ms=horizon_ms,
            )
            query_start = max_support_size + guard_gap
            if len(dataset) <= query_start:
                continue
            predictions.append(dataset.X[query_start:, -1, :])
            targets.append(dataset.y[query_start:])
            num_query_windows += len(dataset) - query_start

        if predictions:
            pred = np.concatenate(predictions, axis=0)
            true = np.concatenate(targets, axis=0)
            metrics = compute_metrics(pred, true)
        else:
            metrics = {"mse": None, "mae": None, "nmse": None, "pearson_corr": None}
        results[str(int(horizon_ms))] = {
            **metrics,
            "prediction_horizon_ms": float(horizon_ms),
            "prediction_horizon_frames": int(horizon_frames),
            "history_context_ms": float(history_context_ms),
            "history_window": int(history_window),
            "guard_gap_windows": int(guard_gap),
            "num_query_windows": int(num_query_windows),
            "num_held_out_traces": len(held_out),
            "method": "persistence",
        }
    return results

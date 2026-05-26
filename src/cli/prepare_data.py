from __future__ import annotations

import argparse
import json
import hashlib
from pathlib import Path
from typing import Any

from src.config.schema import load_config, merge_default_config, save_config
from collections.abc import Sequence

import numpy as np

from src.data.csi_bench_adapter import (
    load_all_motion_source_traces,
    persistence_horizon_sweep,
    save_motion_source_subset,
)
from src.data.features import PCAReducer
from src.data.manifests import load_manifest, save_manifest
from src.data.semi_synthetic import (
    REGIME_PARAMS,
    build_background_pool,
    generate_semi_synthetic_episode,
)
from src.data.targets import (
    compute_future_max_drop,
    compute_per_trace_median_threshold,
    compute_threshold_crossing,
)
from src.data.synthetic import generate_synthetic_traces as generate_synthetic_trace_objects
from src.data.traces import CsiTrace


def _is_phase2_regime_family(data_config: dict[str, Any]) -> bool:
    return str(data_config.get("synthetic_family", "")) == "regime_switching_v1"


def _is_phase2a(data_config: dict[str, Any]) -> bool:
    """Return True when the config requests the Phase 2A semi-synthetic event pipeline."""
    return str(data_config.get("synthetic_family", "")) == "semi_synthetic_events"


def _synthetic_generation_config(config: dict[str, Any]) -> dict[str, Any]:
    data_config = config["data"]
    generation_data = {
        "environments": [str(env) for env in data_config["environments"]],
        "segments_per_env": int(data_config.get("segments_per_env", 2)),
        "num_timesteps": int(data_config["num_timesteps"]),
        "noise_std": float(data_config.get("noise_std", 0.03)),
        "temporal_amplitude": float(data_config.get("temporal_amplitude", 0.25)),
    }
    if _is_phase2_regime_family(data_config):
        generation_data.update(
            {
                "synthetic_family": "regime_switching_v1",
                "synthetic_num_channels": int(
                    data_config.get("synthetic_num_channels", data_config["num_subcarriers"])
                ),
                "synthetic_future_steps": int(data_config["synthetic_future_steps"]),
            }
        )
    else:
        generation_data.update(
            {
                "num_subcarriers": int(data_config["num_subcarriers"]),
                "synthetic_profile": data_config.get("synthetic_profile"),
            }
        )
    return {
        "data": generation_data,
        "training": {
            "seed": int(config["training"]["seed"]),
        },
    }


def _processed_synthetic_config_matches(config: dict[str, Any]) -> bool:
    config_path = processed_dir_from_config(config) / "config.yaml"
    if not config_path.exists():
        return False

    saved_config = load_config(config_path)
    try:
        return _synthetic_generation_config(saved_config) == _synthetic_generation_config(config)
    except (KeyError, TypeError, ValueError):
        return False


def generate_synthetic_traces(config: dict[str, Any]) -> list[CsiTrace]:
    data_config = config["data"]
    generation_kwargs: dict[str, Any] = {
        "environments": tuple(str(env) for env in data_config["environments"]),
        "segments_per_env": int(data_config.get("segments_per_env", 2)),
        "length": int(data_config["num_timesteps"]),
        "seed": int(config["training"]["seed"]),
        "noise_std": float(data_config.get("noise_std", 0.03)),
        "temporal_amplitude": float(data_config.get("temporal_amplitude", 0.25)),
    }
    if _is_phase2_regime_family(data_config):
        generation_kwargs["num_subcarriers"] = int(
            data_config.get("synthetic_num_channels", data_config["num_subcarriers"])
        )
        if int(data_config["synthetic_future_steps"]) <= 0:
            raise ValueError("synthetic_future_steps must be positive for regime_switching_v1")
    else:
        generation_kwargs["num_subcarriers"] = int(data_config["num_subcarriers"])
        generation_kwargs["synthetic_profile"] = data_config.get("synthetic_profile")

    traces = generate_synthetic_trace_objects(**generation_kwargs)
    return traces


def processed_dir_from_config(config: dict[str, Any]) -> Path:
    return Path(config["data"]["processed_dir"])


def save_synthetic_traces(config: dict[str, Any], traces: list[CsiTrace]) -> list[Path]:
    output_dir = processed_dir_from_config(config)
    output_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: list[Path] = []
    manifest: dict[str, Any] = {"source": "synthetic", "traces": []}
    for trace in traces:
        path = output_dir / f"{trace.environment_id}_{trace.segment_id}.npz"
        trace.save_npz(path)
        manifest["traces"].append(
            {
                "environment_id": trace.environment_id,
                "segment_id": trace.segment_id,
                "path": str(path),
            }
        )
        saved_paths.append(path)

    save_manifest(output_dir / "manifest.json", manifest)
    save_config(output_dir / "config.yaml", config)
    return saved_paths


def load_processed_traces(config: dict[str, Any]) -> list[CsiTrace]:
    output_dir = processed_dir_from_config(config)
    manifest_path = output_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"missing processed manifest: {manifest_path}")

    manifest = load_manifest(manifest_path)
    traces: list[CsiTrace] = []
    for item in manifest.get("traces", []):
        path = Path(item["path"])
        if not path.exists():
            raise FileNotFoundError(f"missing processed trace: {path}")
        traces.append(CsiTrace.load_npz(path))
    if not traces:
        raise FileNotFoundError(f"manifest contains no traces: {manifest_path}")
    return traces


def save_csi_bench_motion_subset(config: dict[str, Any]) -> list[Path]:
    data_config = config["data"]
    adapter_config = data_config.get("adapter", {})
    output_dir = processed_dir_from_config(config)
    env_map = {
        str(raw_env): str(role_env)
        for raw_env, role_env in adapter_config.get(
            "environment_role_map",
            {"E13": "A", "E18": "B", "E16": "C"},
        ).items()
    }
    saved_paths = save_motion_source_subset(
        data_config["raw_path"],
        output_dir,
        environment_role_map=env_map,
        per_environment_limit=int(adapter_config.get("per_environment_limit", 100)),
        max_candidates_per_environment=int(adapter_config.get("max_candidates_per_environment", 1000)),
        sampling_rate_hz=float(data_config["sampling_rate_hz"]),
        h5_key=str(adapter_config.get("h5_key", "CSI_amps")),
        num_subcarriers=int(data_config["num_subcarriers"]),
        num_mimo_channels=int(adapter_config.get("num_mimo_channels", 4)),
    )
    save_config(output_dir / "config.yaml", config)

    traces = load_processed_traces(config)
    sweep = persistence_horizon_sweep(
        traces,
        sampling_rate_hz=float(data_config["sampling_rate_hz"]),
        history_context_ms=float(data_config["history_context_ms"]),
        prediction_horizons_ms=[float(item) for item in data_config["prediction_horizons_ms"]],
        support_sizes=[int(item) for item in config["evaluation"]["support_sizes"]],
    )
    (output_dir / "horizon_sweep.json").write_text(
        json.dumps(sweep, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return saved_paths


def ensure_synthetic_processed(config: dict[str, Any]) -> list[CsiTrace]:
    try:
        if _processed_synthetic_config_matches(config):
            return load_processed_traces(config)
    except (FileNotFoundError, KeyError, ValueError):
        pass
    traces = generate_synthetic_traces(config)
    save_synthetic_traces(config, traces)
    return traces


def load_or_prepare_traces(config: dict[str, Any]) -> list[CsiTrace]:
    source = config["data"]["source"]
    if source == "synthetic":
        return ensure_synthetic_processed(config)
    if source == "csi_bench":
        if _is_phase2a(config.get("data", {})):
            return prepare_phase2a(config)
        return load_processed_traces(config)
    raise NotImplementedError(f"loading traces does not support source={source!r}")


def prepare_phase2a(config: dict[str, Any]) -> list[CsiTrace]:
    """Generate semi-synthetic event episodes on real CSI background traces.

    Pipeline:
        1. Load background traces from all four motion sources (sub_Fan,
           sub_Human, sub_IRobot, sub_Pet) via the raw HDF5 files.
        2. Build a background pool filtered by source and minimum length.
        3. For each background trace, generate one episode per regime family
           (up to ``num_regimes`` as configured).
        4. Fit a PCA reducer on all background frames and reduce features to
           ``feature_dim`` (PCA n_components + 1 for mean amplitude).
        5. Return the event-injected, feature-reduced traces as CsiTrace
           objects.

    Each returned trace carries its regime identity, background source, and
    generation parameters in ``trace.metadata["phase2a"]``.
    """
    data_config = config["data"]
    raw_dir = str(data_config["raw_path"])
    background_sources = list(data_config.get("background_sources", []))
    num_regimes = int(data_config.get("num_regimes", 5))
    feature_dim = int(data_config.get("feature_dim", 6))
    n_pca = feature_dim - 1  # reserve 1 dim for mean amplitude

    # 1. Load background traces from all sources
    traces = load_all_motion_source_traces(
        raw_dir,
        subjects=None,
        per_source_limit=50,
    )
    if not traces:
        raise ValueError("no background traces loaded from CSI-Bench raw data")

    # 2. Build background pool
    pool = build_background_pool(
        traces,
        sources=background_sources,
        min_length=200,
    )
    if not pool:
        raise ValueError(
            f"background pool is empty for sources={background_sources}; "
            f"ensure raw data exists at {raw_dir}"
        )

    # 3. Fit PCA reducer on all background frames (before event injection)
    reducer = PCAReducer(n_components=n_pca)
    reducer.fit(traces)

    # 4. Generate episodes (first pass: compute drops)
    regime_ids = list(REGIME_PARAMS.keys())[:num_regimes]
    rng = np.random.default_rng(int(config["training"]["seed"]))
    episode_traces: list[CsiTrace] = []
    all_drops: list[np.ndarray] = []  # buffer for global threshold calibration

    def _split_for_background(trace: CsiTrace) -> str:
        key = f"{trace.session_id}:{trace.segment_id}".encode("utf-8")
        bucket = int(hashlib.md5(key).hexdigest()[:8], 16) % 5
        return "eval" if bucket == 0 else "train"

    for background_trace, source_label in pool:
        T = background_trace.csi_amplitude.shape[0]
        split = _split_for_background(background_trace)
        for regime_id in regime_ids:
            # Random onset between 10% and 50% of trace length
            onset_frame = int(rng.integers(T // 10, T // 2))
            episode_length = min(T, 256)
            support_size = int(config["maml"]["support_size"])
            query_size = int(config["maml"]["query_size"])

            try:
                episode = generate_semi_synthetic_episode(
                    background_trace=background_trace,
                    regime_id=regime_id,
                    onset_frame=onset_frame,
                    episode_length=episode_length,
                    support_size=support_size,
                    query_size=query_size,
                    guard_gap=int(config["evaluation"]["guard_gap"]),
                    rng=rng,
                )
            except ValueError:
                continue

            # Extract injected CSI amplitude from episode metadata
            injected = np.asarray(episode.metadata["injected_csi_amplitude"])

            # ------------------------------------------------------------------
            # Compute risk-oriented target
            # ------------------------------------------------------------------
            history_window = int(data_config.get("history_window", 10))
            prediction_horizon = int(
                data_config.get("prediction_horizon",
                                data_config.get("prediction_horizons_frames", [5])[0])
            )
            target_type = str(data_config.get("target_type", "future_max_drop"))
            threshold_config = data_config.get("threshold", "per_trace_median")

            all_indices = np.concatenate(
                [episode.support_indices, episode.query_indices],
            ).astype(int)
            drops = compute_future_max_drop(
                injected, all_indices, history_window, prediction_horizon,
            )

            if target_type == "threshold_crossing":
                # Buffer drops for global calibration; store temporary targets
                all_drops.append(drops.ravel())
                targets = drops
            else:
                targets = drops

            # Reduce features
            reduced = reducer.transform_array(injected)
            timestamps = np.arange(reduced.shape[0], dtype=np.float64)

            new_trace = CsiTrace(
                source=source_label,
                environment_id=source_label,
                session_id=f"{background_trace.session_id}_{regime_id}",
                segment_id=f"{background_trace.segment_id}_{regime_id}",
                timestamps=timestamps,
                csi_amplitude=reduced,
                metadata={
                    "phase2a": {
                        "synthetic_family": "semi_synthetic_events",
                        "background_source": source_label,
                        "split": split,
                        "background_segment_id": background_trace.segment_id,
                        "regime_id": regime_id,
                        "regime_params": dict(episode.regime.params),
                        "onset_frame": onset_frame,
                        "episode_length": episode_length,
                        "support_indices": episode.support_indices.tolist(),
                        "query_indices": episode.query_indices.tolist(),
                        "feature_dim": feature_dim,
                        "pca_explained_variance": reducer._fit_metadata.get(
                            "total_explained_variance", None
                        ),
                        "target": targets[:, 0].tolist(),
                        "target_type": target_type if target_type != "threshold_crossing" else "future_max_drop",
                    },
                },
            ).validate()
            episode_traces.append(new_trace)

    if not episode_traces:
        raise ValueError("no semi-synthetic episodes could be generated")

    # 5. Second pass for threshold_crossing: calibrate threshold globally
    if target_type == "threshold_crossing" and str(threshold_config) == "per_episode_jitter":
        global_drops = np.concatenate(all_drops)
        # Exclude near-zero drops (from flat/recovered regions) so the
        # threshold operates on meaningful drop values.
        pos = global_drops[global_drops > 1e-4]
        if len(pos) < 10:
            pos = global_drops
        lo = float(np.percentile(pos, 10))
        hi = float(np.percentile(pos, 50))
        print(f"[prepare_phase2a] global pos-drop p30={lo:.4f} p80={hi:.4f}  "
              f"n_episodes={len(episode_traces)}  pos_frac={len(pos)/len(global_drops):.3f}")
        rng2 = np.random.default_rng(int(config["training"]["seed"]) + 999)
        for trace in episode_traces:
            meta = trace.metadata["phase2a"]
            targets = np.asarray(meta["target"], dtype=np.float64)
            threshold = float(rng2.uniform(lo, hi))
            binary = compute_threshold_crossing(targets[:, None], threshold)[:, 0].tolist()
            meta["raw_drops"] = meta["target"]
            meta["target"] = binary
            meta["target_type"] = "threshold_crossing"
            meta["threshold"] = threshold
            meta["threshold_mode"] = "per_episode_jitter"

    return episode_traces


def run(config_path: str | Path) -> Sequence[Path | CsiTrace]:
    config = merge_default_config(load_config(config_path))
    source = config["data"]["source"]
    if source == "csi_bench" and _is_phase2a(config.get("data", {})):
        return prepare_phase2a(config)
    if source == "csi_bench":
        return save_csi_bench_motion_subset(config)
    if source != "synthetic":
        raise NotImplementedError(f"prepare_data does not support source={source!r}")
    return save_synthetic_traces(config, generate_synthetic_traces(config))


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare processed CSI traces.")
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    saved_paths = run(args.config)
    print(f"prepared {len(saved_paths)} traces")
    for path in saved_paths:
        print(path)


if __name__ == "__main__":
    main()

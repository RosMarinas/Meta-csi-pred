from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from src.config.schema import load_config, merge_default_config, save_config
from src.data.csi_bench_adapter import persistence_horizon_sweep, save_motion_source_subset
from src.data.manifests import load_manifest, save_manifest
from src.data.synthetic import generate_synthetic_traces as generate_synthetic_trace_objects
from collections.abc import Sequence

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
        return load_processed_traces(config)
    raise NotImplementedError(f"loading traces does not support source={source!r}")


def prepare_phase2a(config: dict[str, Any]) -> list[CsiTrace]:
    """Load background traces for Phase 2A semi-synthetic event pipeline.

    This stub currently loads pre-processed CSI-Bench traces from the
    processed directory and attaches Phase 2A metadata.

    Future tasks will:
        1. Filter traces by ``background_sources`` (Task 2).
        2. Inject event regimes onto the background (Task 2).
        3. Generate episode targets (Task 3).
    """
    traces = load_processed_traces(config)
    data_config = config["data"]
    for trace in traces:
        trace.metadata["phase2a"] = {
            "synthetic_family": "semi_synthetic_events",
            "background_sources": list(data_config.get("background_sources", [])),
            "target_type": str(data_config.get("target_type", "future_max_drop")),
            "feature_dim": int(data_config.get("feature_dim", 6)),
        }
    return traces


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

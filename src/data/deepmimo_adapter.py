from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np


def convert_deepmimo_like_npz(
    input_path: str | Path,
    output_dir: str | Path,
    *,
    environment_id: str = "deepmimo_like",
    csi_key: str = "csi",
    timestamp_key: str = "timestamps",
) -> Path:
    source_path = Path(input_path)
    target_dir = Path(output_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    with np.load(source_path) as data:
        if csi_key in data:
            csi = data[csi_key]
        elif "amplitude" in data:
            csi = data["amplitude"]
        else:
            raise KeyError(f"{source_path} must contain '{csi_key}' or 'amplitude'")
        timestamps = data[timestamp_key] if timestamp_key in data else np.arange(csi.shape[0])

    amplitude = np.abs(csi).astype(np.float32)
    if amplitude.ndim != 2:
        raise ValueError("DeepMIMO-like CSI must convert to shape (time, subcarrier)")
    if timestamps.shape[0] != amplitude.shape[0]:
        raise ValueError("timestamps length must match CSI time dimension")

    output_path = target_dir / f"{environment_id}.npz"
    np.savez_compressed(
        output_path,
        amplitude=amplitude,
        timestamps=np.asarray(timestamps),
        environment_id=environment_id,
        source="deepmimo_like_npz",
        proxy_note="DeepMIMO-like adapter extracts amplitude only; full scenario generation is not implemented here.",
    )
    return output_path


def convert_deepmimo_scenario(*_args: Any, **_kwargs: Any) -> Path:
    raise NotImplementedError(
        "DeepMIMO scenario generation is not wired in this first pass. "
        "Export a DeepMIMO-like .npz with csi or amplitude and call convert_deepmimo_like_npz()."
    )

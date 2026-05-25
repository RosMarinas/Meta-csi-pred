from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


@dataclass
class CsiTrace:
    source: str
    environment_id: str
    session_id: str
    segment_id: str
    timestamps: np.ndarray
    csi_amplitude: np.ndarray
    metadata: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> "CsiTrace":
        self.timestamps = np.asarray(self.timestamps)
        self.csi_amplitude = np.asarray(self.csi_amplitude)

        if self.timestamps.ndim != 1:
            raise ValueError("timestamps must be one-dimensional")
        if self.csi_amplitude.ndim != 2:
            raise ValueError("csi_amplitude must be two-dimensional")
        if self.timestamps.shape[0] != self.csi_amplitude.shape[0]:
            raise ValueError("timestamps and csi_amplitude must have the same time length")
        if not np.all(np.isfinite(self.timestamps)) or not np.all(np.isfinite(self.csi_amplitude)):
            raise ValueError("timestamps and csi_amplitude must contain only finite values")
        if self.timestamps.shape[0] > 1 and not np.all(np.diff(self.timestamps) > 0):
            raise ValueError("timestamps must be strictly increasing")

        return self

    def save_npz(self, path: str | Path) -> None:
        self.validate()
        np.savez_compressed(
            path,
            source=np.array(self.source),
            environment_id=np.array(self.environment_id),
            session_id=np.array(self.session_id),
            segment_id=np.array(self.segment_id),
            timestamps=np.asarray(self.timestamps),
            csi_amplitude=np.asarray(self.csi_amplitude),
            metadata_json=np.array(json.dumps(self.metadata)),
        )

    @classmethod
    def load_npz(cls, path: str | Path) -> "CsiTrace":
        with np.load(path, allow_pickle=False) as data:
            trace = cls(
                source=str(data["source"].item()),
                environment_id=str(data["environment_id"].item()),
                session_id=str(data["session_id"].item()),
                segment_id=str(data["segment_id"].item()),
                timestamps=np.asarray(data["timestamps"]),
                csi_amplitude=np.asarray(data["csi_amplitude"]),
                metadata=json.loads(str(data["metadata_json"].item())),
            )
        return trace.validate()

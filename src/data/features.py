from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.decomposition import PCA

from src.data.traces import CsiTrace


class PCAReducer:
    """Reduce CSI amplitude from (T, S) to (T, ``n_components + 1``).

    The last dimension is the per-frame mean amplitude across subcarriers, so
    the total output dimensionality is ``n_components + 1``.

    Fitting collects all frames from all provided traces (concatenated along
    the time axis) and learns a PCA transformation.  The reducer is
    compatible with :class:`CsiTrace` objects::

        reducer = PCAReducer(n_components=5)
        reducer.fit(traces)           # learn PCA on background traces
        reduced = reducer.transform(trace)  # (T, 6)
    """

    def __init__(self, n_components: int = 5) -> None:
        self.n_components = n_components
        self._pca: PCA | None = None
        self._fit_metadata: dict[str, Any] = {}

    def fit(self, traces: list[CsiTrace]) -> PCAReducer:
        """Fit PCA on all frames from the provided traces.

        All frames (time steps) from all traces are concatenated along axis 0
        before fitting.  The mean subcarrier amplitude is **not** included in
        the PCA features — it is added separately during transform.
        """
        frames: list[np.ndarray] = []
        for trace in traces:
            amp = np.asarray(trace.csi_amplitude)
            if amp.ndim == 2:
                frames.append(amp)
        if not frames:
            raise ValueError("cannot fit PCA on empty trace list")

        all_frames = np.concatenate(frames, axis=0)
        if all_frames.shape[0] < self.n_components:
            raise ValueError(
                f"not enough frames ({all_frames.shape[0]}) to fit "
                f"{self.n_components} PCA components"
            )
        if all_frames.shape[1] < self.n_components:
            raise ValueError(
                f"not enough subcarriers ({all_frames.shape[1]}) to fit "
                f"{self.n_components} PCA components"
            )

        self._pca = PCA(n_components=self.n_components)
        self._pca.fit(all_frames)
        self._fit_metadata = {
            "n_components": self.n_components,
            "num_frames_fit": all_frames.shape[0],
            "num_subcarriers": all_frames.shape[1],
            "explained_variance_ratio": self._pca.explained_variance_ratio_.tolist(),
            "total_explained_variance": float(self._pca.explained_variance_ratio_.sum()),
        }
        return self

    def transform(self, trace: CsiTrace) -> np.ndarray:
        """Transform a single trace to reduced feature space.

        Returns array of shape (T, ``n_components + 1``) where the last
        column is the per-frame mean amplitude.
        """
        if self._pca is None:
            raise RuntimeError("PCAReducer must be fitted before transform")

        amp = np.asarray(trace.csi_amplitude)
        if amp.ndim != 2:
            raise ValueError(f"expected 2D array, got shape {amp.shape}")

        pca_features = self._pca.transform(amp)  # (T, n_components)
        mean_amplitude = np.mean(amp, axis=1, keepdims=True)  # (T, 1)
        return np.concatenate([pca_features, mean_amplitude], axis=1)

    def transform_array(self, csi_amplitude: np.ndarray) -> np.ndarray:
        """Transform a raw CSI amplitude array (T, S) -> (T, n_components+1)."""
        if self._pca is None:
            raise RuntimeError("PCAReducer must be fitted before transform")

        pca_features = self._pca.transform(csi_amplitude)
        mean_amplitude = np.mean(csi_amplitude, axis=1, keepdims=True)
        return np.concatenate([pca_features, mean_amplitude], axis=1)

from __future__ import annotations

from typing import Any

import numpy as np


def amplitude_to_snr(amplitude: Any, noise_power: float = 1.0, reference_power: float = 1.0) -> np.ndarray:
    """Proxy conversion from CSI amplitude to linear SNR, not a calibrated PHY model."""
    if noise_power <= 0.0:
        raise ValueError("noise_power must be positive")
    values = np.asarray(amplitude, dtype=np.float64)
    return reference_power * np.square(np.abs(values)) / noise_power


def eesm(snr: Any, beta: float = 1.0, axis: int | None = None) -> float | np.ndarray:
    """Proxy effective SNR mapping using a fixed-beta EESM approximation."""
    if beta <= 0.0:
        raise ValueError("beta must be positive")
    snr_values = np.asarray(snr, dtype=np.float64)
    effective = -beta * np.log(np.mean(np.exp(-snr_values / beta), axis=axis))
    if np.ndim(effective) == 0:
        return float(effective)
    return effective


def mcs_like_goodput(
    snr: Any,
    max_goodput: float = 1.0,
    thresholds: tuple[float, ...] = (0.5, 1.5, 3.0, 6.0, 10.0),
) -> float:
    """Proxy MCS-like goodput from effective SNR; values are for ranking only."""
    if max_goodput < 0.0:
        raise ValueError("max_goodput must be non-negative")
    effective_snr = float(eesm(snr))
    level = sum(effective_snr >= threshold for threshold in thresholds)
    return float(max_goodput * level / len(thresholds))

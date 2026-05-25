from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np


def _to_numpy(values: Any) -> np.ndarray:
    if hasattr(values, "detach"):
        values = values.detach().cpu().numpy()
    return np.asarray(values, dtype=np.float64)


def mse(y_pred: Any, y_true: Any) -> float:
    pred = _to_numpy(y_pred)
    true = _to_numpy(y_true)
    return float(np.mean(np.square(pred - true)))


def mae(y_pred: Any, y_true: Any) -> float:
    pred = _to_numpy(y_pred)
    true = _to_numpy(y_true)
    return float(np.mean(np.abs(pred - true)))


def nmse(y_pred: Any, y_true: Any) -> float:
    pred = _to_numpy(y_pred)
    true = _to_numpy(y_true)
    denominator = float(np.mean(np.square(true)))
    if denominator == 0.0:
        return 0.0
    return float(np.mean(np.square(pred - true)) / denominator)


def pearson_corr(y_pred: Any, y_true: Any) -> float:
    pred = _to_numpy(y_pred)
    true = _to_numpy(y_true)
    if pred.shape != true.shape:
        raise ValueError("y_pred and y_true must have the same shape")
    if pred.size == 0:
        return 0.0

    rows_pred = pred.reshape(1, -1) if pred.ndim == 1 else pred.reshape(pred.shape[0], -1)
    rows_true = true.reshape(1, -1) if true.ndim == 1 else true.reshape(true.shape[0], -1)
    correlations: list[float] = []
    for pred_row, true_row in zip(rows_pred, rows_true):
        pred_centered = pred_row - float(np.mean(pred_row))
        true_centered = true_row - float(np.mean(true_row))
        denominator = float(np.linalg.norm(pred_centered) * np.linalg.norm(true_centered))
        if denominator != 0.0:
            correlations.append(float(np.dot(pred_centered, true_centered) / denominator))
    if not correlations:
        return 0.0
    return float(np.mean(correlations))


def compute_metrics(y_pred: Any, y_true: Any) -> dict[str, float]:
    return {
        "mse": mse(y_pred, y_true),
        "mae": mae(y_pred, y_true),
        "nmse": nmse(y_pred, y_true),
        "pearson_corr": pearson_corr(y_pred, y_true),
    }


def few_shot_gain(before: Mapping[str, float], after: Mapping[str, float]) -> dict[str, float]:
    gains: dict[str, float] = {}
    for key, before_value in before.items():
        if key not in after:
            continue
        gains[f"{key}_gain"] = 0.0 if before_value == 0.0 else float((before_value - after[key]) / before_value)
    return gains

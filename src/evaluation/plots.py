from __future__ import annotations

import csv
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any


def save_error_curve(path: str | Path, series_by_method: Mapping[str, Sequence[float]]) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(6, 4))
    for method, values in series_by_method.items():
        ax.plot(list(values), label=method)
    ax.set_xlabel("query index")
    ax.set_ylabel("absolute error")
    ax.set_title("Query error curve")
    if series_by_method:
        ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
    return output_path


def save_horizon_degradation_curve(
    path: str | Path,
    curves: Mapping[str, Mapping[float, float]],
    y_label: str = "NMSE",
) -> Path:
    """Plot prediction_horizon_ms vs metric for each method.

    curves maps method_name -> {prediction_horizon_ms: metric_value}.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(7, 5))
    for method, horizon_metric in curves.items():
        horizons = sorted(horizon_metric.keys())
        values = [horizon_metric[h] for h in horizons]
        ax.plot(horizons, values, marker="o", label=method, linewidth=1.5)
    ax.set_xlabel("prediction_horizon_ms")
    ax.set_ylabel(y_label)
    ax.set_title("Horizon degradation curve")
    if curves:
        ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
    return output_path


def save_main_table_csv(path: str | Path, rows: Sequence[Mapping[str, Any]]) -> Path:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)

    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(dict(row))
    return output_path

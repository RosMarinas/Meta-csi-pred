from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.cli.prepare_data import load_or_prepare_traces
from src.cli.train_supervised import build_model, checkpoint_path, normalize_traces_for_training, trace_windows
from src.config.schema import derive_frame_params, load_config, merge_default_config, save_config, validate_guard_gap
from src.data.traces import CsiTrace
from src.data.windows import WindowedDataset
from src.evaluation.metrics import compute_metrics
from src.evaluation.plots import save_error_curve, save_horizon_degradation_curve, save_main_table_csv
from src.training.checkpoints import load_checkpoint
from src.training.finetune import finetune_model


def _support_query_for_c(config: dict[str, Any], traces: list[CsiTrace], support_size: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    c_traces = [trace for trace in traces if trace.environment_id == "C"]
    if not c_traces:
        raise ValueError("held-out environment C is missing")
    max_support_size = max(int(size) for size in config["evaluation"].get("support_sizes", [support_size]))
    guard_gap = validate_guard_gap(config)
    query_start = max_support_size + guard_gap
    if support_size <= 0 or support_size > max_support_size:
        raise ValueError("support_size must be positive and no larger than the configured maximum")

    support_xs: list[np.ndarray] = []
    support_ys: list[np.ndarray] = []
    query_xs: list[np.ndarray] = []
    query_ys: list[np.ndarray] = []
    for trace in c_traces:
        x_all, y_all = trace_windows(config, trace)
        if query_start >= x_all.shape[0]:
            continue
        support_xs.append(x_all[:support_size].copy())
        support_ys.append(y_all[:support_size].copy())
        query_xs.append(x_all[query_start:].copy())
        query_ys.append(y_all[query_start:].copy())
    if not query_xs:
        raise ValueError("Not enough windows for requested support/query split")

    support = WindowedDataset(
        X=np.concatenate(support_xs, axis=0),
        y=np.concatenate(support_ys, axis=0),
        metadata=[],
    )
    query = WindowedDataset(
        X=np.concatenate(query_xs, axis=0),
        y=np.concatenate(query_ys, axis=0),
        metadata=[],
    )
    return (
        torch.from_numpy(support.X.astype(np.float32)),
        torch.from_numpy(support.y.astype(np.float32)),
        torch.from_numpy(query.X.astype(np.float32)),
        torch.from_numpy(query.y.astype(np.float32)),
    )


def _load_model(config: dict[str, Any], path: Path) -> torch.nn.Module | None:
    if not path.exists():
        return None
    model = build_model(config)
    load_checkpoint(path, model, map_location="cpu")
    model.eval()
    return model


def _predict(model: torch.nn.Module, x_query: torch.Tensor) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        return model(x_query).detach().cpu().numpy()


def _horizon_checkpoint_path(config: dict[str, Any], horizon_frames: int, name: str = "supervised") -> Path:
    """Return the checkpoint for this exact horizon without cross-horizon fallback."""
    checkpoint_dir = Path(config["training"]["checkpoint_dir"])
    specific = checkpoint_dir / f"{name}_horizon_{horizon_frames}.pt"
    if specific.exists():
        return specific
    generic = checkpoint_dir / f"{name}.pt"
    if generic.exists():
        raise FileNotFoundError(
            f"Missing horizon-specific checkpoint {specific}; refusing to use generic {generic} "
            f"for prediction_horizon={horizon_frames}"
        )
    return specific


def _evaluate_horizon(
    config: dict[str, Any],
    traces: list[CsiTrace],
    horizon_ms: float,
    horizon_frames: int,
    output_dir: Path,
) -> tuple[dict[str, Any], dict[str, list[float]]]:
    """Evaluate all methods for a single prediction_horizon_ms.

    Returns metrics plus per-query absolute-error series for the first
    configured support size.
    """
    # Override config for this specific horizon
    hconfig = copy.deepcopy(config)
    hconfig["data"]["history_window"] = hconfig["data"].get("history_window", 1)
    hconfig["data"]["prediction_horizon"] = horizon_frames

    supervised = _load_model(hconfig, _horizon_checkpoint_path(hconfig, horizon_frames, "supervised"))
    maml = _load_model(hconfig, _horizon_checkpoint_path(hconfig, horizon_frames, "maml"))

    horizon_results: dict[str, dict[str, float]] = {}
    error_series: dict[str, list[float]] = {}
    curve_support_size = int(config["evaluation"]["support_sizes"][0])

    for support_size in config["evaluation"]["support_sizes"]:
        x_support, y_support, x_query, y_query = _support_query_for_c(hconfig, traces, int(support_size))
        y_true = y_query.detach().cpu().numpy()
        predictions: dict[str, np.ndarray] = {
            "persistence": x_query[:, -1, :].detach().cpu().numpy(),
        }

        lr = float(config["maml"]["inner_lr"])

        if supervised is not None:
            predictions["supervised_zero_shot"] = _predict(supervised, x_query)
            sup_steps = int(config["evaluation"].get("supervised_finetune_steps", 5))
            if sup_steps > 0:
                tuned, _ = finetune_model(supervised, x_support, y_support, steps=sup_steps, learning_rate=lr)
                predictions["supervised_finetuned"] = _predict(tuned, x_query)

        if maml is not None:
            predictions["maml_zero_shot"] = _predict(maml, x_query)
            # Sweep over adaptation step counts from evaluation.inner_steps.
            inner_steps = config["evaluation"].get("inner_steps", [5])
            if isinstance(inner_steps, (int, float)):
                inner_steps = [int(inner_steps)]
            for steps in inner_steps:
                steps = int(steps)
                if steps <= 0:
                    continue
                adapted, _ = finetune_model(maml, x_support, y_support, steps=steps, learning_rate=lr)
                predictions[f"maml_adapted_steps_{steps}"] = _predict(adapted, x_query)

        for method, pred in predictions.items():
            key = f"{method}_support_{support_size}_horizon_{horizon_frames}"
            metrics = compute_metrics(pred, y_true)
            metrics["prediction_horizon_ms"] = horizon_ms
            metrics["prediction_horizon_frames"] = horizon_frames
            metrics["support_size"] = int(support_size)
            metrics["method"] = method
            horizon_results[key] = metrics
            if int(support_size) == curve_support_size:
                label = f"{method}_support_{support_size}_horizon_{horizon_frames}"
                error_series[label] = np.mean(np.abs(pred - y_true), axis=1).tolist()

    return horizon_results, error_series


def evaluate(config: dict[str, Any]) -> Path:
    traces = load_or_prepare_traces(config)
    traces, _ = normalize_traces_for_training(config, traces)
    output_dir = Path(config["evaluation"]["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    data_cfg = config["data"]
    sr = data_cfg["sampling_rate_hz"]
    hctx = data_cfg["history_context_ms"]
    horizon_list: list[float] = list(data_cfg.get("prediction_horizons_ms", [10]))

    all_metrics: dict[str, dict[str, float]] = {}
    error_series_cache: dict[str, list[float]] = {}
    horizon_curves: dict[str, dict[float, float]] = {}

    for horizon_ms in horizon_list:
        derived = derive_frame_params(sr, hctx, [horizon_ms])
        horizon_frames = derived["prediction_horizons_frames"][0]

        horizon_results, horizon_error_series = _evaluate_horizon(config, traces, horizon_ms, horizon_frames, output_dir)
        all_metrics.update(horizon_results)

        if not error_series_cache:
            error_series_cache.update(horizon_error_series)

    # Build horizon degradation curves (NMSE per method per horizon, first support_size)
    for key, metrics in all_metrics.items():
        method_base = metrics["method"]
        hm = metrics["prediction_horizon_ms"]
        nmse = metrics.get("nmse")
        if nmse is not None:
            curve_key = f"{method_base}_support_{metrics['support_size']}"
            if curve_key not in horizon_curves:
                horizon_curves[curve_key] = {}
            horizon_curves[curve_key][hm] = nmse

    metrics_path = output_dir / "metrics.json"
    metrics_path.write_text(json.dumps(all_metrics, indent=2, sort_keys=True), encoding="utf-8")

    rows = [{"method": key, **m} for key, m in all_metrics.items()]
    save_main_table_csv(output_dir / "main_table.csv", rows)
    save_error_curve(output_dir / "figures" / "query_error_curve.png", error_series_cache)
    save_horizon_degradation_curve(
        output_dir / "figures" / "horizon_degradation.png",
        horizon_curves,
        y_label="NMSE",
    )
    save_config(output_dir / "config.yaml", config)
    return metrics_path


def run(config_path: str | Path) -> Path:
    return evaluate(merge_default_config(load_config(config_path), config_path))


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate synthetic smoke predictions.")
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    print(run(args.config))


if __name__ == "__main__":
    main()

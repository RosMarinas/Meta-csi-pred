"""Task-validity diagnostics for meta-learning readiness.

Answers: does this task construction actually test few-shot adaptation?

No model training required — works on config + traces alone.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from src.config.schema import validate_guard_gap
from src.data.traces import CsiTrace
from src.data.windows import make_supervised_windows


def _available_windows(config: dict[str, Any], trace: CsiTrace) -> int:
    """Number of supervised windows extractable from a single trace."""
    hw = int(config["data"]["history_window"])
    ph = int(config["data"]["prediction_horizon"])
    dataset = make_supervised_windows(trace, hw, ph)
    return len(dataset)


def _task_slice_drift_at_anchor(
    config: dict[str, Any],
    trace: CsiTrace,
    anchor: int,
    support_size: int,
    query_size: int,
    guard_gap: int,
) -> dict[str, float]:
    """Normalized mean drift between support and query slices at a given anchor."""
    hw = int(config["data"]["history_window"])
    ph = int(config["data"]["prediction_horizon"])
    dataset = make_supervised_windows(trace, hw, ph)
    needed = support_size + guard_gap + query_size
    if anchor + needed > len(dataset):
        return {"drift": float("nan"), "norm_drift": float("nan")}

    y_all = dataset.y
    support_y = y_all[anchor : anchor + support_size]
    query_start = anchor + support_size + guard_gap
    query_y = y_all[query_start : query_start + query_size]

    support_mean = float(np.mean(support_y))
    query_mean = float(np.mean(query_y))
    drift = abs(support_mean - query_mean)

    overall_std = float(np.std(y_all))
    norm_drift = drift / overall_std if overall_std > 1e-8 else 0.0

    return {"drift": drift, "norm_drift": norm_drift}


def _trace_summary(trace: CsiTrace) -> dict[str, float]:
    """Lightweight statistics for one trace."""
    amps = np.asarray(trace.csi_amplitude)
    return {
        "mean": float(np.mean(amps)),
        "std": float(np.std(amps)),
        "time_length": int(amps.shape[0]),
    }


def compute_task_diagnostics(
    config: dict[str, Any],
    traces: list[CsiTrace],
) -> dict[str, Any]:
    """Compute task-level diagnostics without training any model."""

    support_size = int(config["maml"]["support_size"])
    query_size = int(config["maml"]["query_size"])
    guard_gap = validate_guard_gap(config)
    tasks_per_trace_cfg = int(config["maml"].get("tasks_per_trace", 1))
    dynamic_select = bool(config["maml"].get("dynamic_select", False))

    # Per-trace coverage
    env_traces: dict[str, list[dict[str, Any]]] = {}
    coverage_ratios: list[float] = []
    drifts: dict[str, list[float]] = {"A": [], "B": [], "C": []}

    for trace in traces:
        available = _available_windows(config, trace)
        needed = support_size + guard_gap + query_size
        max_tasks = max(1, available - needed + 1) if available >= needed else 0
        tasks_used = min(tasks_per_trace_cfg, max_tasks) if available >= needed else 0
        coverage = tasks_used / max(max_tasks, 1)

        env = trace.environment_id
        if env not in env_traces:
            env_traces[env] = []
        env_traces[env].append(
            {
                "segment_id": trace.segment_id,
                "available_windows": available,
                "tasks_used": tasks_used,
                "max_possible_tasks": max_tasks,
                "coverage_ratio": round(coverage, 4),
            }
        )
        coverage_ratios.append(coverage)

        if tasks_used > 0 and available >= needed:
            # Sample drift from task anchors, matching the _tasks() logic.
            num_anchors_for_drift = min(tasks_used, 5)
            num_possible = available - needed + 1
            if dynamic_select and num_possible > tasks_used:
                # Recompute per-anchor scores to pick the same anchors _tasks() would.
                dataset = make_supervised_windows(
                    trace,
                    int(config["data"]["history_window"]),
                    int(config["data"]["prediction_horizon"]),
                )
                y_all = dataset.y
                scores = np.empty(num_possible, dtype=np.float64)
                for anchor in range(num_possible):
                    scores[anchor] = float(np.var(y_all[anchor : anchor + needed]))
                chosen = list(np.argsort(scores)[-tasks_used:])
            elif num_possible <= 1:
                chosen = [0]
            else:
                chosen = list(np.linspace(0, num_possible - 1, tasks_used, dtype=int))

            for anchor in sorted(chosen)[:num_anchors_for_drift]:
                drift_info = _task_slice_drift_at_anchor(
                    config, trace, int(anchor), support_size, query_size, guard_gap
                )
                if not np.isnan(drift_info["norm_drift"]):
                    drifts[env].append(drift_info["norm_drift"])

    # Environment-level trace summaries
    env_summaries: dict[str, dict[str, Any]] = {}
    for env, env_trace_list in env_traces.items():
        summaries = [_trace_summary(t) for t in traces if t.environment_id == env]
        if not summaries:
            continue
        env_summaries[env] = {
            "trace_count": len(summaries),
            "mean_of_means": float(np.mean([s["mean"] for s in summaries])),
            "mean_of_stds": float(np.mean([s["std"] for s in summaries])),
            "std_of_means": float(np.std([s["mean"] for s in summaries])),
        }

    # Environment distinguishability via nearest-centroid (simple baseline)
    # Uses 2-dim summary (mean, std) per trace
    env_labels = sorted(set(t.environment_id for t in traces))
    if len(env_labels) >= 2:
        centroids: dict[str, np.ndarray] = {}
        for env in env_labels:
            env_trace_objs = [t for t in traces if t.environment_id == env]
            feats = np.array(
                [[np.mean(t.csi_amplitude), np.std(t.csi_amplitude)] for t in env_trace_objs]
            )
            centroids[env] = np.mean(feats, axis=0)

        correct = 0
        total = 0
        for trace in traces:
            feat = np.array([np.mean(trace.csi_amplitude), np.std(trace.csi_amplitude)])
            dists = {env: float(np.linalg.norm(feat - c)) for env, c in centroids.items()}
            predicted = min(dists, key=dists.get)  # type: ignore[arg-type]
            if predicted == trace.environment_id:
                correct += 1
            total += 1
        centroid_accuracy = correct / total if total > 0 else 0.0
    else:
        centroid_accuracy = 0.0

    # Aggregate drift per environment
    drift_summary: dict[str, dict[str, float]] = {}
    for env, vals in drifts.items():
        if vals:
            drift_summary[env] = {
                "mean_norm_drift": round(float(np.mean(vals)), 4),
                "std_norm_drift": round(float(np.std(vals)), 4),
                "num_valid_tasks": len(vals),
            }

    return {
        "config": {
            "support_size": support_size,
            "query_size": query_size,
            "guard_gap": guard_gap,
            "history_window": int(config["data"]["history_window"]),
            "prediction_horizon": int(config["data"]["prediction_horizon"]),
        },
        "coverage": {
            "mean_ratio": round(float(np.mean(coverage_ratios)), 4),
            "min_ratio": round(float(np.min(coverage_ratios)), 4),
            "per_environment": {
                env: {
                    "mean_ratio": round(
                        float(np.mean([t["coverage_ratio"] for t in tlist])), 4
                    ),
                    "mean_available_windows": round(
                        float(np.mean([t["available_windows"] for t in tlist])), 1
                    ),
                }
                for env, tlist in env_traces.items()
            },
        },
        "support_query_drift": drift_summary,
        "environment_centroid_accuracy": round(centroid_accuracy, 4),
        "environment_summaries": env_summaries,
    }


def validate_task_for_meta_learning(diag: dict[str, Any]) -> dict[str, Any]:
    """Run validity checks and return a verdict with explanations.

    Returns a dict with:
        verdict: "pass" | "warn" | "fail"
        checks: list of individual check results
    """
    checks: list[dict[str, Any]] = []

    # Check 1: coverage ratio
    cov = diag["coverage"]["mean_ratio"]
    if cov < 0.05:
        checks.append(
            {
                "check": "coverage_ratio",
                "status": "fail",
                "value": cov,
                "detail": (
                    f"Mean task coverage is {cov:.4f} (< 0.05). "
                    "Less than 5% of available windows enter the MAML task construction. "
                    "Most trace content is wasted; the fixed-prefix episode design is too sparse."
                ),
            }
        )
    elif cov < 0.2:
        checks.append(
            {
                "check": "coverage_ratio",
                "status": "warn",
                "value": cov,
                "detail": (
                    f"Mean task coverage is {cov:.4f} (< 0.2). "
                    "Consider multi-anchor episode sampling to use more of each trace."
                ),
            }
        )
    else:
        checks.append(
            {
                "check": "coverage_ratio",
                "status": "pass",
                "value": cov,
                "detail": f"Mean task coverage is {cov:.4f} (>= 0.2).",
            }
        )

    # Check 2: support-query drift
    drift_data = diag.get("support_query_drift", {})
    all_drifts = []
    for env_vals in drift_data.values():
        if isinstance(env_vals, dict):
            all_drifts.append(env_vals.get("mean_norm_drift", 0.0))

    if all_drifts:
        mean_drift = float(np.mean(all_drifts))
        if mean_drift < 0.01:
            checks.append(
                {
                    "check": "support_query_drift",
                    "status": "fail",
                    "value": round(mean_drift, 4),
                    "detail": (
                        f"Mean normalized support-query drift is {mean_drift:.4f} (< 0.01). "
                        "Support and query slices are nearly identical in distribution. "
                        "There is effectively no 'adaptation' signal — the task is testing "
                        "stationary prediction, not few-shot domain adaptation."
                    ),
                }
            )
        elif mean_drift < 0.03:
            checks.append(
                {
                    "check": "support_query_drift",
                    "status": "warn",
                    "value": round(mean_drift, 4),
                    "detail": (
                        f"Mean normalized support-query drift is {mean_drift:.4f} (< 0.03). "
                        "The adaptation signal is weak. Consider selecting higher-dynamics "
                        "trace segments for task construction."
                    ),
                }
            )
        else:
            checks.append(
                {
                    "check": "support_query_drift",
                    "status": "pass",
                    "value": round(mean_drift, 4),
                    "detail": f"Mean normalized support-query drift is {mean_drift:.4f} (>= 0.03).",
                }
            )
    else:
        checks.append(
            {
                "check": "support_query_drift",
                "status": "warn",
                "value": None,
                "detail": "Could not compute support-query drift (no valid tasks).",
            }
        )

    # Aggregate verdict
    statuses = [c["status"] for c in checks]
    if "fail" in statuses:
        verdict = "fail"
    elif "warn" in statuses:
        verdict = "warn"
    else:
        verdict = "pass"

    return {"verdict": verdict, "checks": checks}


def run_diagnostics(config_path: str | Path) -> dict[str, Any]:
    """End-to-end: load config + traces, compute diagnostics, validate, return report."""
    from src.cli.prepare_data import load_or_prepare_traces
    from src.cli.train_supervised import normalize_traces_for_training
    from src.config.schema import load_config, merge_default_config

    config = merge_default_config(load_config(config_path), config_path)
    traces = load_or_prepare_traces(config)
    traces, _ = normalize_traces_for_training(config, traces)

    diag = compute_task_diagnostics(config, traces)
    validation = validate_task_for_meta_learning(diag)

    return {"diagnostics": diag, "validation": validation}


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(
        description="Run task-validity diagnostics for meta-learning readiness."
    )
    parser.add_argument("--config", required=True, help="Path to experiment config YAML.")
    parser.add_argument(
        "--output", default=None, help="Optional JSON path for the diagnostics report."
    )
    args = parser.parse_args()

    report = run_diagnostics(args.config)
    output_path = args.output
    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        Path(output_path).write_text(
            json.dumps(report, indent=2, sort_keys=True, default=str), encoding="utf-8"
        )
        print(f"Diagnostics saved to {output_path}")

    verdict = report["validation"]["verdict"].upper()
    print(f"\nTask validity verdict: {verdict}")
    for check in report["validation"]["checks"]:
        marker = {"pass": "  PASS", "warn": "  WARN", "fail": "  FAIL"}[check["status"]]
        print(f"{marker} [{check['check']}] {check['detail']}")


if __name__ == "__main__":
    main()

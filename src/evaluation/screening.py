"""Phase 2A screening pipeline (Layers L0-L3).

Evaluates task quality through four progressive filters before deciding
whether to train a MAML model:

- L0 (triviality):   persistence vs supervised zero-shot
- L1 (adaptation):   supervised zero-shot vs finetune (gain >= 15%)
- L2 (informativeness): correct vs mismatched vs weak support
- L3 (MAML-worth):   MAML zero-shot vs adapted
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any

import numpy as np
import torch
from torch import nn

from src.evaluation.metrics import compute_metrics, few_shot_gain
from src.evaluation.support_controls import (
    EpisodeData,
    build_support_query_sets,
    group_episodes_by_regime,
)
from src.models.baselines import PersistenceBaseline
from src.training.finetune import finetune_model
from src.training.supervised import evaluate_model


# ---------------------------------------------------------------------------
# Screening model
# ---------------------------------------------------------------------------


class ScreeningGRU(nn.Module):
    """Lightweight GRU model for screening.

    Takes (batch, history, features) and outputs (batch, 1) for risk-oriented
    target prediction.
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int = 16,
        num_layers: int = 1,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
        )
        self.head = nn.Linear(hidden_size, 1)

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        if not torch.is_tensor(X):
            X = torch.as_tensor(X, dtype=torch.float32, device=self.head.weight.device)
        else:
            X = X.to(device=self.head.weight.device, dtype=torch.float32)
        _, hidden = self.gru(X)
        return self.head(hidden[-1])


def build_screening_model(config: dict[str, Any]) -> ScreeningGRU:
    """Build a lightweight GRU model for screening from config."""
    model_config = config.get("model", {})
    input_size = model_config.get("input_size")
    if input_size is None:
        input_size = config.get("data", {}).get("feature_dim", 6)
    return ScreeningGRU(
        input_size=int(input_size),
        hidden_size=int(model_config.get("hidden_size", 16)),
        num_layers=int(model_config.get("num_layers", 1)),
        dropout=float(model_config.get("dropout", 0.0)),
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _to_tensor(arr: np.ndarray, device: str | torch.device = "cpu") -> torch.Tensor:
    return torch.as_tensor(arr, dtype=torch.float32, device=device)


def _reshape_target_1d(y: np.ndarray) -> np.ndarray:
    """Ensure target is 1D (N,) for metric computation."""
    y = np.asarray(y, dtype=np.float64)
    if y.ndim > 1:
        y = y.ravel()
    return y


def _reshape_target_2d(y: np.ndarray) -> np.ndarray:
    """Ensure target is 2D (N, 1) for loss computation."""
    y = np.asarray(y, dtype=np.float64)
    if y.ndim == 1:
        y = y[:, None]
    elif y.ndim > 2:
        y = y.reshape(-1, 1)
    return y


def _is_binary_target(config: dict[str, Any]) -> bool:
    return str(config.get("data", {}).get("target_type", "future_max_drop")) == "threshold_crossing"


def _evaluate_on_query(
    model: nn.Module,
    query_X: np.ndarray,
    query_y: np.ndarray,
    device: str | torch.device = "cpu",
    binary_target: bool = False,
) -> dict[str, float]:
    """Run the model on query data and return metrics.

    The model output is expected to be (batch, output_dim).  Targets are
    reshaped to (batch, 1) for proper loss computation, then both are
    flattened for metric comparison.
    """
    target_flat = _reshape_target_1d(query_y)  # (N,)
    target_2d = _reshape_target_2d(query_y)  # (N, 1) — match model output dim
    preds, _ = evaluate_model(
        model,
        _to_tensor(query_X, device),
        _to_tensor(target_2d, device),
        device=device,
    )
    pred_values = preds.numpy().ravel()
    if binary_target:
        pred_values = 1.0 / (1.0 + np.exp(-pred_values))
    return compute_metrics(pred_values, target_flat)


def _average_metrics(metrics_list: list[dict[str, float]]) -> dict[str, float]:
    """Average metrics across multiple runs."""
    if not metrics_list:
        return {}
    keys = metrics_list[0].keys()
    averaged: dict[str, float] = {}
    for key in keys:
        values = [m[key] for m in metrics_list if key in m]
        averaged[key] = float(np.mean(values)) if values else 0.0
    return averaged


def _screen_config_value(config: dict[str, Any], key: str, default: Any = None) -> Any:
    """Get a value from the screening config section, falling back to root."""
    screen = config.get("screening", {})
    if key in screen:
        return screen[key]
    ev = config.get("evaluation", {})
    if key in ev:
        return ev[key]
    return default


def _make_support_sizes(config: dict[str, Any]) -> list[int]:
    sizes = _screen_config_value(config, "support_sizes_eval", None)
    if sizes is not None:
        return list(sizes)
    return [1, 5, 10]


def _make_adaptation_steps(config: dict[str, Any]) -> list[int]:
    steps = _screen_config_value(config, "adaptation_steps_eval", None)
    if steps is not None:
        return list(steps)
    return [0, 1, 5]


# ---------------------------------------------------------------------------
# Layer 0: Triviality Filter
# ---------------------------------------------------------------------------


def _trivial_zero_baseline(query_X: torch.Tensor) -> np.ndarray:
    """Return zero predictions — the trivial baseline for risk-oriented targets."""
    N = query_X.shape[0]
    return np.zeros(N, dtype=np.float64)


def run_layer0_triviality(
    episodes: list[EpisodeData],
    config: dict[str, Any],
    history_window: int = 10,
    support_size: int = 5,
    query_size: int = 16,
    device: str | torch.device = "cpu",
    model: nn.Module | None = None,
) -> dict[str, Any]:
    """Compare trivial (zero) baseline vs supervised zero-shot.

    Determines whether the task is too simple (trivial baseline already
    matches or exceeds zero-shot performance).  For risk-oriented targets
    (future_max_drop, threshold_crossing), the trivial baseline predicts
    zero — no future drop, no threshold crossing.

    Args:
        episodes: All episodes.
        config: Experiment config.
        history_window: History window for frame features.
        support_size: Support size used for triviality check.
        query_size: Query size used for triviality check.
        device: Torch device.
        model: Pre-trained model for zero-shot evaluation. If None, builds a
            fresh untrained model (results may vary with random init).
    """
    rng = np.random.default_rng(42)
    if model is None:
        model = build_screening_model(config).to(device)
    binary_target = _is_binary_target(config)

    trivial_metrics_list: list[dict[str, float]] = []
    zero_shot_metrics_list: list[dict[str, float]] = []

    for ep_idx in range(len(episodes)):
        support_X, support_y, query_X, query_y = build_support_query_sets(
            episodes, ep_idx, support_size, query_size,
            control="correct", history_window=history_window, rng=rng,
        )

        # Trivial baseline: always predict zero (no future drop)
        pred_scalar = _trivial_zero_baseline(_to_tensor(query_X, device))
        t_metrics = compute_metrics(pred_scalar, _reshape_target_1d(query_y))
        trivial_metrics_list.append(t_metrics)

        # Zero-shot: evaluate the untrained model on query
        zs_model = deepcopy(model)
        zs_metrics = _evaluate_on_query(
            zs_model, query_X, query_y, device, binary_target=binary_target,
        )
        zero_shot_metrics_list.append(zs_metrics)

    avg_trivial = _average_metrics(trivial_metrics_list)
    avg_zero_shot = _average_metrics(zero_shot_metrics_list)

    # Compare: if trivial NMSE is close to zero-shot NMSE, task is too easy
    t_nmse = avg_trivial.get("nmse", 0.0)
    zs_nmse = avg_zero_shot.get("nmse", 0.0)
    nmse_ratio = t_nmse / max(zs_nmse, 1e-10)

    is_trivial = nmse_ratio < 1.15  # zero baseline within 15% of zero-shot

    return {
        "verdict": "trivial" if is_trivial else "non_trivial",
        "trivial_metrics": avg_trivial,
        "zero_shot_metrics": avg_zero_shot,
        "comparison": {
            "trivial_vs_zero_shot_nmse_ratio": round(nmse_ratio, 4),
            "threshold": 1.15,
        },
        "num_episodes": len(episodes),
    }


# ---------------------------------------------------------------------------
# Layer 1: Adaptation-Necessity Filter
# ---------------------------------------------------------------------------


def run_layer1_adaptation_necessity(
    episodes: list[EpisodeData],
    config: dict[str, Any],
    model: nn.Module,
    history_window: int = 10,
    support_size: int = 5,
    query_size: int = 16,
    finetune_steps: int = 5,
    device: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Compare supervised zero-shot vs finetune.

    Checks whether the supervised model actually benefits from support-set
    adaptation (gain >= 15%).

    Args:
        episodes: All episodes.
        config: Experiment config.
        model: Pre-trained supervised model.
        history_window: History window for frame features.
        support_size: Support size.
        query_size: Query size.
        finetune_steps: Number of finetune steps.
        device: Torch device.

    Returns:
        Verdict dict with ``verdict`` (``"pass"`` / ``"fail"``),
        ``zero_shot_metrics``, ``finetune_metrics``, ``gains``.
    """
    rng = np.random.default_rng(43)
    layer_config = config.get("screening", {}).get("layer1", {})
    gain_threshold = float(layer_config.get("gain_threshold", 0.15))
    finetune_lr = float(
        layer_config.get("finetune_lr", config.get("training", {}).get("learning_rate", 1e-3))
    )
    binary_target = _is_binary_target(config)

    zero_shot_list: list[dict[str, float]] = []
    finetune_list: list[dict[str, float]] = []

    for ep_idx in range(len(episodes)):
        support_X, support_y, query_X, query_y = build_support_query_sets(
            episodes, ep_idx, support_size, query_size,
            control="correct", history_window=history_window, rng=rng,
        )

        # Zero-shot
        zs_model = deepcopy(model)
        zs_metrics = _evaluate_on_query(
            zs_model, query_X, query_y, device, binary_target=binary_target,
        )
        zero_shot_list.append(zs_metrics)

        # Finetune (reshape target to match model output dim)
        ft_model, _ = finetune_model(
            deepcopy(model),
            _to_tensor(support_X, device),
            _to_tensor(_reshape_target_2d(support_y), device),
            steps=finetune_steps,
            learning_rate=finetune_lr,
            device=device,
            loss_name="bce" if binary_target else "mse",
            parameter_scope=layer_config.get("parameter_scope", "bias_only"),
        )
        ft_metrics = _evaluate_on_query(
            ft_model, query_X, query_y, device, binary_target=binary_target,
        )
        finetune_list.append(ft_metrics)

    avg_zero_shot = _average_metrics(zero_shot_list)
    avg_finetune = _average_metrics(finetune_list)
    gains = few_shot_gain(avg_zero_shot, avg_finetune)

    mse_gain = gains.get("mse_gain", 0.0)
    passes = mse_gain >= gain_threshold

    return {
        "verdict": "pass" if passes else "fail",
        "zero_shot_metrics": avg_zero_shot,
        "finetune_metrics": avg_finetune,
        "gains": gains,
        "threshold": gain_threshold,
        "num_episodes": len(episodes),
    }


# ---------------------------------------------------------------------------
# Layer 2: Support-Informativeness Filter
# ---------------------------------------------------------------------------


def run_layer2_support_informativeness(
    episodes: list[EpisodeData],
    config: dict[str, Any],
    model: nn.Module,
    history_window: int = 10,
    query_size: int = 16,
    support_sizes: list[int] | None = None,
    finetune_steps: int = 5,
    device: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Compare correct vs mismatched vs weak support across support sizes.

    Determines whether the support set actually conveys regime-specific
    information.  Correct support should outperform mismatched and weak
    support.

    Args:
        episodes: All episodes.
        config: Experiment config.
        model: Pre-trained supervised model.
        history_window: History window for frame features.
        query_size: Query size.
        support_sizes: List of support sizes to test.  Defaults to
            ``[1, 5, 10]``.
        finetune_steps: Number of finetune steps.
        device: Torch device.

    Returns:
        Verdict dict with per-control, per-size results and a judgment.
    """
    if support_sizes is None:
        support_sizes = _make_support_sizes(config)

    rng = np.random.default_rng(44)
    layer_config = config.get("screening", {}).get("layer2", {})
    finetune_lr = float(
        layer_config.get("finetune_lr", config.get("training", {}).get("learning_rate", 1e-3))
    )
    binary_target = _is_binary_target(config)

    controls = ["correct", "mismatched", "weak"]
    results: dict[str, Any] = {}

    for control in controls:
        control_results: dict[str, Any] = {}
        for ssize in support_sizes:
            metrics_list: list[dict[str, float]] = []
            for ep_idx in range(len(episodes)):
                try:
                    support_X, support_y, query_X, query_y = build_support_query_sets(
                        episodes, ep_idx, int(ssize), query_size,
                        control=control, history_window=history_window, rng=rng,
                    )
                except (ValueError, IndexError):
                    continue

                ft_model, _ = finetune_model(
                    deepcopy(model),
                    _to_tensor(support_X, device),
                    _to_tensor(_reshape_target_2d(support_y), device),
                    steps=finetune_steps,
                    learning_rate=finetune_lr,
                    device=device,
                    loss_name="bce" if binary_target else "mse",
                    parameter_scope="head" if binary_target else "all",
                )
                ft_metrics = _evaluate_on_query(
                    ft_model, query_X, query_y, device, binary_target=binary_target,
                )
                metrics_list.append(ft_metrics)

            control_results[str(ssize)] = {
                "metrics": _average_metrics(metrics_list),
                "num_valid_episodes": len(metrics_list),
            }
        results[control] = control_results

    # Judgment logic:
    # - support_size=10 should outperform support_size=1 for correct support
    # - correct should outperform mismatched and weak at size 5
    correct_1 = results.get("correct", {}).get("1", {}).get("metrics", {}).get("nmse", 0.0)
    correct_10 = results.get("correct", {}).get("10", {}).get("metrics", {}).get("nmse", 0.0)
    mismatched_5 = results.get("mismatched", {}).get("5", {}).get("metrics", {}).get("nmse", 0.0)
    correct_5 = results.get("correct", {}).get("5", {}).get("metrics", {}).get("nmse", 0.0)
    weak_5 = results.get("weak", {}).get("5", {}).get("metrics", {}).get("nmse", 0.0)

    size_improvement = correct_1 - correct_10  # positive means improvement
    correct_beats_mismatched = correct_5 < mismatched_5
    correct_beats_weak = correct_5 < weak_5

    passes = bool(size_improvement > 0.01 and correct_beats_mismatched and correct_beats_weak)

    return {
        "verdict": "pass" if passes else "fail",
        "support_sizes": list(support_sizes),
        "controls": list(controls),
        "results": results,
        "comparison": {
            "correct_size1_vs_size10_nmse_improvement": round(size_improvement, 4),
            "correct_beats_mismatched_at_size5": correct_beats_mismatched,
            "correct_beats_weak_at_size5": correct_beats_weak,
        },
        "num_episodes": len(episodes),
    }


# ---------------------------------------------------------------------------
# Layer 3: MAML-Worthiness Filter
# ---------------------------------------------------------------------------


def run_layer3_maml_worthiness(
    episodes: list[EpisodeData],
    config: dict[str, Any],
    maml_model: nn.Module,
    history_window: int = 10,
    support_size: int = 5,
    query_size: int = 16,
    adaptation_steps: list[int] | None = None,
    inner_lr: float = 1e-2,
    device: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Compare MAML zero-shot vs adapted across adaptation steps.

    Requires a pre-trained MAML model.  Compares:
    - MAML zero-shot (0 steps) vs adapted (1, 5 steps)

    Args:
        episodes: All episodes.
        config: Experiment config.
        maml_model: Pre-trained MAML model.
        history_window: History window for frame features.
        support_size: Support size.
        query_size: Query size.
        adaptation_steps: List of adaptation steps to test.  Defaults to
            ``[0, 1, 5]``.
        inner_lr: Inner loop learning rate for MAML adaptation.
        device: Torch device.

    Returns:
        Verdict dict with per-step results and comparison.
    """
    if adaptation_steps is None:
        adaptation_steps = _make_adaptation_steps(config)

    rng = np.random.default_rng(45)
    binary_target = _is_binary_target(config)

    step_results: dict[str, Any] = {}

    for steps in adaptation_steps:
        metrics_list: list[dict[str, float]] = []
        for ep_idx in range(len(episodes)):
            support_X, support_y, query_X, query_y = build_support_query_sets(
                episodes, ep_idx, support_size, query_size,
                control="correct", history_window=history_window, rng=rng,
            )

            if steps == 0:
                adapted = deepcopy(maml_model)
            else:
                adapted, _ = finetune_model(
                    deepcopy(maml_model),
                    _to_tensor(support_X, device),
                    _to_tensor(_reshape_target_2d(support_y), device),
                    steps=steps,
                    learning_rate=inner_lr,
                    device=device,
                    loss_name="bce" if binary_target else "mse",
                    parameter_scope="head" if binary_target else "all",
                )

            metrics = _evaluate_on_query(
                adapted, query_X, query_y, device, binary_target=binary_target,
            )
            metrics_list.append(metrics)

        step_results[str(steps)] = {
            "metrics": _average_metrics(metrics_list),
            "num_valid_episodes": len(metrics_list),
        }

    # Judgment: MAML should improve with more adaptation steps
    zero_step_nmse = step_results.get("0", {}).get("metrics", {}).get("nmse", 0.0)
    five_step_nmse = step_results.get("5", {}).get("metrics", {}).get("nmse", 0.0)
    improvement = zero_step_nmse - five_step_nmse

    passes = bool(improvement > 0.01)

    return {
        "verdict": "pass" if passes else "fail",
        "adaptation_steps": list(adaptation_steps),
        "step_results": step_results,
        "comparison": {
            "zero_step_vs_five_step_nmse_improvement": round(improvement, 4),
            "zero_step_nmse": round(zero_step_nmse, 4),
            "five_step_nmse": round(five_step_nmse, 4),
        },
        "num_episodes": len(episodes),
    }


# ---------------------------------------------------------------------------
# Screening orchestrator
# ---------------------------------------------------------------------------


def run_screening(
    episodes: list[EpisodeData],
    config: dict[str, Any],
    supervised_model: nn.Module | None = None,
    maml_model: nn.Module | None = None,
    device: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Run all applicable screening layers and return a verdict report.

    Args:
        episodes: All episodes.
        config: Experiment config.
        supervised_model: Pre-trained supervised model.  If None, builds
            a lightweight model for screening.
        maml_model: Pre-trained MAML model (required for L3).
        device: Torch device.

    Returns:
        Nested dict with per-layer results and an overall verdict.
    """
    screen_config = config.get("screening", {})
    history_window = int(
        screen_config.get("history_window", config.get("data", {}).get("history_window", 10))
    )
    support_size = int(screen_config.get("support_size", 5))
    query_size = int(screen_config.get("query_size", 16))
    finetune_steps = int(screen_config.get("finetune_steps", 5))

    regime_groups = group_episodes_by_regime(episodes)
    n_regimes = len(regime_groups)
    n_episodes = len(episodes)

    report: dict[str, Any] = {
        "config": {
            "num_episodes": n_episodes,
            "num_regimes": n_regimes,
            "regime_ids": sorted(regime_groups.keys()),
            "history_window": history_window,
            "support_size": support_size,
            "query_size": query_size,
        },
        "layers": {},
    }

    # L0: Triviality (uses supervised model for zero-shot if available)
    l0 = run_layer0_triviality(
        episodes, config, history_window=history_window,
        support_size=support_size, query_size=query_size,
        device=device, model=supervised_model,
    )
    report["layers"]["layer0_triviality"] = l0

    if l0.get("verdict") == "trivial":
        report["overall_verdict"] = "skip_all_trivial"
        return report

    # L1: Adaptation necessity (needs a supervised model)
    model = supervised_model
    if model is None:
        model = build_screening_model(config).to(device)
    l1 = run_layer1_adaptation_necessity(
        episodes, config, model, history_window=history_window,
        support_size=support_size, query_size=query_size,
        finetune_steps=finetune_steps, device=device,
    )
    report["layers"]["layer1_adaptation_necessity"] = l1

    if l1.get("verdict") == "fail":
        report["overall_verdict"] = "skip_all_adaptation_insufficient"
        return report

    # L2: Support informativeness
    l2 = run_layer2_support_informativeness(
        episodes, config, model, history_window=history_window,
        query_size=query_size, finetune_steps=finetune_steps, device=device,
    )
    report["layers"]["layer2_support_informativeness"] = l2

    # L3: MAML worthiness (only if MAML model provided)
    if maml_model is not None:
        l3 = run_layer3_maml_worthiness(
            episodes, config, maml_model, history_window=history_window,
            support_size=support_size, query_size=query_size,
            inner_lr=float(screen_config.get("inner_lr", config.get("maml", {}).get("inner_lr", 1e-2))),
            device=device,
        )
        report["layers"]["layer3_maml_worthiness"] = l3

    # Overall verdict
    verdicts = [
        report["layers"][k].get("verdict", "unknown")
        for k in sorted(report["layers"].keys())
    ]
    if "fail" in verdicts:
        report["overall_verdict"] = "fail"
    else:
        report["overall_verdict"] = "pass"

    return report

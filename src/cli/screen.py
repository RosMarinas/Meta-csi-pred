"""CLI entry point for Phase 2A screening protocol.

Loads Phase 2A episode traces, builds or loads a supervised model, runs the
screening layers (L0-L3), and outputs a verdict report as JSON.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from src.cli.prepare_data import _is_phase2a, load_or_prepare_traces
from src.cli.train_supervised import normalize_traces_for_training
from src.config.schema import load_config, merge_default_config
from src.data.traces import CsiTrace
from src.evaluation.screening import build_screening_model, run_screening
from src.evaluation.support_controls import extract_episodes_from_traces, filter_episodes_by_split
from src.training.checkpoints import load_checkpoint


def _find_supervised_checkpoint(config: dict[str, Any]) -> Path | None:
    """Look for a pre-trained supervised model checkpoint."""
    checkpoint_dir = Path(config["training"]["checkpoint_dir"])
    if not checkpoint_dir.exists():
        return None
    candidates = sorted(checkpoint_dir.glob("supervised*.pt"))
    return candidates[-1] if candidates else None


def _find_maml_checkpoint(config: dict[str, Any]) -> Path | None:
    """Look for a pre-trained MAML model checkpoint."""
    checkpoint_dir = Path(config["training"]["checkpoint_dir"])
    if not checkpoint_dir.exists():
        return None
    candidates = sorted(checkpoint_dir.glob("maml*.pt"))
    return candidates[-1] if candidates else None


def _load_supervised_model(config: dict[str, Any], device: str = "cpu") -> Any:
    """Try to load a pre-trained supervised model, or build an untrained one."""
    checkpoint_path = _find_supervised_checkpoint(config)
    if checkpoint_path is not None:
        try:
            model = build_screening_model(config)
            load_checkpoint(checkpoint_path, model, map_location=device)
            return model
        except (FileNotFoundError, RuntimeError, KeyError, AttributeError):
            pass
    return build_screening_model(config)


def _load_maml_model(config: dict[str, Any], device: str = "cpu") -> Any | None:
    """Try to load a pre-trained MAML model, or return None."""
    checkpoint_path = _find_maml_checkpoint(config)
    if checkpoint_path is not None:
        try:
            model = build_screening_model(config)
            load_checkpoint(checkpoint_path, model, map_location=device)
            return model
        except (FileNotFoundError, RuntimeError, KeyError, AttributeError):
            pass
    return None


def _format_verdict(verdict: str | None) -> str:
    """Format a verdict for console output."""
    if verdict is None:
        return "UNKNOWN"
    labels = {
        "pass": "PASS",
        "fail": "FAIL",
        "trivial": "TRIVIAL",
        "non_trivial": "NON_TRIVIAL",
        "skip_all_trivial": "SKIP (trivial)",
        "skip_all_adaptation_insufficient": "SKIP (adaptation insufficient)",
    }
    return labels.get(verdict, verdict.upper())


def run_screening_pipeline(config_path: str | Path, device: str = "cpu") -> dict[str, Any]:
    """End-to-end screening pipeline.

    Args:
        config_path: Path to experiment config YAML.
        device: Torch device string.

    Returns:
        Screening report dict.
    """
    config = merge_default_config(load_config(config_path), config_path)

    # Load traces
    traces: list[CsiTrace] = load_or_prepare_traces(config)

    # Phase 2A traces use source labels (sub_Fan, etc.) as environment_id,
    # not Phase 1's A/B/C convention — skip normalization for Phase 2A.
    if not _is_phase2a(config.get("data", {})):
        traces, _ = normalize_traces_for_training(config, traces)

    # Convert to episode data
    episodes = extract_episodes_from_traces(traces)
    eval_episodes = filter_episodes_by_split(episodes, "eval")
    if eval_episodes:
        episodes = eval_episodes

    if not episodes:
        return {
            "config": {"num_episodes": 0},
            "error": "no valid episodes found in traces",
        }

    # Load or build supervised model
    supervised_model = _load_supervised_model(config, device=device)

    # Optionally load a pre-trained MAML model for L3
    maml_model = _load_maml_model(config, device=device)

    # Run screening
    report = run_screening(
        episodes, config, supervised_model=supervised_model,
        maml_model=maml_model, device=device,
    )

    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Phase 2A screening protocol: evaluate task quality "
        "before deciding to train MAML.",
    )
    parser.add_argument("--config", required=True, help="Path to experiment config YAML.")
    parser.add_argument(
        "--output", default=None, help="Optional JSON path for the screening report.",
    )
    parser.add_argument(
        "--device", default="cpu", help="Torch device (cpu or cuda).",
    )
    args = parser.parse_args()

    report = run_screening_pipeline(args.config, device=args.device)

    output_path = args.output
    if output_path:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            json.dumps(report, indent=2, sort_keys=True, default=str),
            encoding="utf-8",
        )
        print(f"Screening report saved to {output_path}")

    # Print summary to console
    overall = _format_verdict(report.get("overall_verdict"))
    print(f"\nScreening overall verdict: {overall}")

    layers = report.get("layers", {})
    for layer_name, layer_result in sorted(layers.items()):
        v = _format_verdict(layer_result.get("verdict"))
        print(f"  {layer_name}: {v}")

    if "error" in report:
        print(f"  ERROR: {report['error']}")


if __name__ == "__main__":
    main()

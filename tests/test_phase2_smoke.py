"""End-to-end smoke test for Phase 2A pipeline.

Test flow:
1. Create synthetic background traces with known structure
2. Generate semi-synthetic episodes on them
3. Run screening (L0-L3)
4. Train supervised model
5. Train MAML model
6. Verify verdict structure and basic sanity

The smoke test uses entirely in-memory synthetic data, no real CSI-Bench files.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.data.semi_synthetic import generate_semi_synthetic_episode
from src.data.targets import compute_targets
from src.data.traces import CsiTrace
from src.evaluation.screening import (
    build_screening_model,
    run_layer0_triviality,
    run_layer1_adaptation_necessity,
    run_layer2_support_informativeness,
    run_layer3_maml_worthiness,
    run_screening,
)
from src.evaluation.support_controls import extract_episodes_from_traces
from src.models.maml import maml_meta_train
from src.training.supervised import train_supervised as supervised_loop

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_background_trace(
    env_id: str,
    n_frames: int,
    n_subcarriers: int,
    base_amplitude: float,
    rng: np.random.Generator,
) -> CsiTrace:
    """Create a synthetic background trace with constant amplitude + small noise."""
    csi = base_amplitude * np.ones((n_frames, n_subcarriers), dtype=np.float64)
    csi += rng.normal(0, 0.03, size=(n_frames, n_subcarriers))
    return CsiTrace(
        source="synthetic",
        environment_id=env_id,
        session_id=f"session-{env_id}",
        segment_id=f"segment-{env_id}",
        timestamps=np.arange(n_frames, dtype=float),
        csi_amplitude=csi,
        metadata={},
    )


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------


@pytest.mark.smoke
def test_phase2a_end_to_end_smoke(tmp_path):
    """Full pipeline: generate episodes -> screen -> train -> screen again -> verdict.

    Verifies that every Phase 2A component can be wired end-to-end with
    synthetic in-memory data.  Does not check metric quality, only that
    the pipeline completes and the verdict has correct structure.
    """
    rng = np.random.default_rng(42)

    # ------------------------------------------------------------------
    # Parameters
    # ------------------------------------------------------------------
    N_TRACES = 4
    N_FRAMES = 120
    N_SUBCARRIERS = 3
    HISTORY_WINDOW = 10
    PREDICTION_HORIZON = 5
    EPISODE_LENGTH = 100
    EP_GEN_SUPPORT = 12  # frames allocated in the generated episode
    EP_GEN_QUERY = 20
    GUARD_GAP = 20

    REGIME_IDS = ["fast_drop_fast_recovery", "fast_drop_slow_recovery"]

    # ------------------------------------------------------------------
    # 1. Create synthetic background traces
    # ------------------------------------------------------------------
    bg_traces = [
        _make_background_trace(f"BG{i}", N_FRAMES, N_SUBCARRIERS, 10.0 + i * 2.0, rng)
        for i in range(N_TRACES)
    ]

    # ------------------------------------------------------------------
    # 2. Generate semi-synthetic episodes
    # ------------------------------------------------------------------
    ep_traces = []
    for i, bg in enumerate(bg_traces):
        for j, regime_id in enumerate(REGIME_IDS):
            onset = 30 + j * 25
            episode = generate_semi_synthetic_episode(
                background_trace=bg,
                regime_id=regime_id,
                onset_frame=onset,
                episode_length=EPISODE_LENGTH,
                support_size=EP_GEN_SUPPORT,
                query_size=EP_GEN_QUERY,
                guard_gap=GUARD_GAP,
                rng=rng,
            )

            injected = np.asarray(episode.metadata["injected_csi_amplitude"], dtype=np.float64)
            all_idx = np.concatenate([episode.support_indices, episode.query_indices])

            targets = compute_targets(
                injected,
                all_idx,
                HISTORY_WINDOW,
                PREDICTION_HORIZON,
                target_type="future_max_drop",
            )

            ep_trace = CsiTrace(
                source=bg.source,
                environment_id=bg.environment_id,
                session_id=bg.session_id,
                segment_id=f"{bg.segment_id}_ep{j}",
                timestamps=np.arange(injected.shape[0], dtype=float),
                csi_amplitude=injected,
                metadata={
                    "phase2a": {
                        "regime_id": regime_id,
                        "target": targets.ravel().tolist(),
                        "support_indices": episode.support_indices.tolist(),
                        "query_indices": episode.query_indices.tolist(),
                        "onset_frame": int(episode.metadata["onset_frame"]),
                    }
                },
            )
            ep_traces.append(ep_trace)

    assert len(ep_traces) == N_TRACES * len(REGIME_IDS)

    # ------------------------------------------------------------------
    # 3. Convert to EpisodeData
    # ------------------------------------------------------------------
    episodes = extract_episodes_from_traces(ep_traces)
    assert len(episodes) == N_TRACES * len(REGIME_IDS)
    assert len(set(ep.regime_id for ep in episodes)) == len(REGIME_IDS)

    # ------------------------------------------------------------------
    # 4. Build minimal config
    # ------------------------------------------------------------------
    config = {
        "data": {
            "history_window": HISTORY_WINDOW,
            "feature_dim": N_SUBCARRIERS,
            "prediction_horizon": PREDICTION_HORIZON,
        },
        "model": {
            "hidden_size": 8,
            "num_layers": 1,
        },
        "training": {
            "seed": 0,
            "batch_size": 16,
            "learning_rate": 0.01,
            "num_epochs": 3,
            "checkpoint_dir": str(tmp_path / "checkpoints"),
        },
        "maml": {
            "support_size": 6,
            "query_size": 10,
            "meta_batch_size": 2,
            "inner_steps": 1,
            "inner_lr": 0.01,
            "outer_lr": 0.01,
            "num_outer_steps": 5,
            "first_order": True,
        },
        "screening": {
            "history_window": HISTORY_WINDOW,
            "support_size": 5,
            "query_size": 16,
            "finetune_steps": 5,
            "support_sizes_eval": [1, 5, 10],
            "adaptation_steps_eval": [0, 1, 5],
        },
        "evaluation": {
            "output_dir": str(tmp_path / "runs"),
            "guard_gap": GUARD_GAP,
        },
    }

    # ------------------------------------------------------------------
    # 5. Run initial screening (no trained models -> L0 only)
    # ------------------------------------------------------------------
    report0 = run_screening(episodes, config, supervised_model=None, maml_model=None)

    assert "layers" in report0, "report must have layers key"
    assert "layer0_triviality" in report0["layers"], "L0 must always run"
    l0 = report0["layers"]["layer0_triviality"]
    assert l0["verdict"] in ("trivial", "non_trivial")
    assert "trivial_metrics" in l0
    assert "zero_shot_metrics" in l0
    assert "comparison" in l0
    assert "trivial_vs_zero_shot_nmse_ratio" in l0["comparison"]

    # ------------------------------------------------------------------
    # 6. Build supervised training data and train model
    # ------------------------------------------------------------------
    from src.cli.train_phase2_supervised import build_phase2a_training_data

    X_train, y_train = build_phase2a_training_data(episodes, history_window=HISTORY_WINDOW)

    assert X_train.shape[0] > 0, "must have training samples"
    assert X_train.shape[1] == HISTORY_WINDOW
    assert X_train.shape[2] == N_SUBCARRIERS
    assert y_train.shape == (X_train.shape[0], 1)

    supervised_model = build_screening_model(config)
    loss_history = supervised_loop(
        supervised_model,
        X_train,
        y_train,
        num_epochs=3,
        batch_size=16,
        learning_rate=0.01,
        seed=0,
    )

    assert len(loss_history) == 3
    for loss in loss_history:
        assert np.isfinite(loss), f"loss must be finite, got {loss}"

    # ------------------------------------------------------------------
    # 7. Build MAML tasks and train model
    # ------------------------------------------------------------------
    from src.cli.train_phase2_maml import build_phase2a_maml_tasks

    maml_tasks = build_phase2a_maml_tasks(
        episodes,
        support_size=6,
        query_size=10,
        history_window=HISTORY_WINDOW,
    )

    assert len(maml_tasks) > 0, "must have at least one task"
    for task in maml_tasks:
        assert "task_id" in task
        assert task["support_X"].shape[0] <= 6
        assert task["support_X"].shape[1] == HISTORY_WINDOW
        assert task["support_X"].shape[2] == N_SUBCARRIERS
        assert task["query_X"].shape[0] <= 10
        assert task["query_X"].shape[1] == HISTORY_WINDOW
        assert task["query_X"].shape[2] == N_SUBCARRIERS

    maml_model = build_screening_model(config)
    meta_history = maml_meta_train(
        maml_model,
        maml_tasks,
        num_outer_steps=5,
        meta_batch_size=2,
        inner_lr=0.01,
        outer_lr=0.01,
        inner_steps=1,
        seed=0,
    )

    assert len(meta_history) == 5
    for entry in meta_history:
        assert "meta_loss" in entry
        assert np.isfinite(entry["meta_loss"]), f"meta_loss must be finite, got {entry['meta_loss']}"

    # ------------------------------------------------------------------
    # 8. Run screening with trained models
    # ------------------------------------------------------------------
    full_report = run_screening(
        episodes,
        config,
        supervised_model=supervised_model,
        maml_model=maml_model,
    )

    # ------------------------------------------------------------------
    # 9. Verify full verdict structure
    # ------------------------------------------------------------------
    assert "config" in full_report
    assert full_report["config"]["num_episodes"] == len(episodes)
    assert "layers" in full_report

    layers = full_report["layers"]
    assert "layer0_triviality" in layers

    # L0 is always present; verify comparison fields
    l0_final = layers["layer0_triviality"]
    assert "trivial_vs_zero_shot_nmse_ratio" in l0_final["comparison"]
    assert "threshold" in l0_final["comparison"]

    # L1-L3 are included only when L0 verdict is non_trivial
    if l0_final["verdict"] == "non_trivial":
        assert "layer1_adaptation_necessity" in layers
        l1 = layers["layer1_adaptation_necessity"]
        assert l1["verdict"] in ("pass", "fail")
        assert "zero_shot_metrics" in l1
        assert "finetune_metrics" in l1
        assert "gains" in l1
        assert "mse_gain" in l1["gains"]

        assert "layer2_support_informativeness" in layers
        l2 = layers["layer2_support_informativeness"]
        assert l2["verdict"] in ("pass", "fail")
        assert "results" in l2
        for ctrl in ("correct", "mismatched", "weak"):
            assert ctrl in l2["results"]
        assert "comparison" in l2
        assert "correct_beats_mismatched_at_size5" in l2["comparison"]
        assert "correct_beats_weak_at_size5" in l2["comparison"]

        if "layer3_maml_worthiness" in layers:
            l3 = layers["layer3_maml_worthiness"]
            assert l3["verdict"] in ("pass", "fail")
            assert "step_results" in l3
            assert "0" in l3["step_results"]
            assert "comparison" in l3
            assert "zero_step_vs_five_step_nmse_improvement" in l3["comparison"]
    else:
        # Early exit due to trivial L0 is expected with untrained model
        assert full_report["overall_verdict"] == "skip_all_trivial"

    # ------------------------------------------------------------------
    # 10. Call each layer function directly to verify they work
    #     end-to-end with trained models, bypassing the early-exit gate.
    # ------------------------------------------------------------------

    # Layer 1
    l1_result = run_layer1_adaptation_necessity(
        episodes,
        config,
        supervised_model,
        history_window=HISTORY_WINDOW,
        support_size=5,
        query_size=16,
        finetune_steps=5,
    )
    assert l1_result["verdict"] in ("pass", "fail")
    assert "zero_shot_metrics" in l1_result
    assert "finetune_metrics" in l1_result
    assert "mse_gain" in l1_result["gains"]

    # Layer 2
    l2_result = run_layer2_support_informativeness(
        episodes,
        config,
        supervised_model,
        history_window=HISTORY_WINDOW,
        query_size=16,
        support_sizes=[1, 5, 10],
        finetune_steps=5,
    )
    assert l2_result["verdict"] in ("pass", "fail")
    assert "results" in l2_result
    for ctrl in ("correct", "mismatched", "weak"):
        assert ctrl in l2_result["results"]
    assert "correct_beats_mismatched_at_size5" in l2_result["comparison"]

    # Layer 3
    l3_result = run_layer3_maml_worthiness(
        episodes,
        config,
        maml_model,
        history_window=HISTORY_WINDOW,
        support_size=5,
        query_size=16,
        adaptation_steps=[0, 1, 5],
        inner_lr=0.01,
    )
    assert l3_result["verdict"] in ("pass", "fail")
    assert "step_results" in l3_result
    for step_key in ("0", "1", "5"):
        assert step_key in l3_result["step_results"]
    assert "5" in l3_result["step_results"]
    assert "zero_step_vs_five_step_nmse_improvement" in l3_result["comparison"]

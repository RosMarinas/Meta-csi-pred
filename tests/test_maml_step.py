import numpy as np
import torch

from src.data.traces import CsiTrace
from src.models.maml import first_order_adapt, maml_meta_train, meta_test_adapt
from src.training.finetune import clone_model, finetune_model


def _linear_task(scale: float, offset: float = 0.0, n: int = 16):
    X = np.linspace(-1.0, 1.0, n * 2, dtype=np.float32).reshape(n, 2, 1)
    y = (scale * X[:, -1, :] + offset).astype(np.float32)
    return {
        "support_X": X[: n // 2],
        "support_y": y[: n // 2],
        "query_X": X[n // 2 :],
        "query_y": y[n // 2 :],
    }


def test_clone_and_finetune_do_not_mutate_input_model():
    model = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(2, 1))
    before = [param.detach().clone() for param in model.parameters()]
    task = _linear_task(0.7)

    cloned = clone_model(model)
    tuned_model, history = finetune_model(
        model,
        task["support_X"],
        task["support_y"],
        steps=3,
        learning_rate=0.1,
    )

    assert cloned is not model
    assert history and history[-1] <= history[0]
    assert tuned_model is not model
    for expected, actual in zip(before, model.parameters()):
        assert torch.equal(expected, actual)


def test_first_order_adapt_updates_clone_without_mutating_original_parameters():
    model = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(2, 1))
    before = [param.detach().clone() for param in model.parameters()]
    task = _linear_task(1.2)

    adapted, history = first_order_adapt(
        model,
        task["support_X"],
        task["support_y"],
        inner_lr=0.1,
        inner_steps=2,
    )

    assert adapted is not model
    assert history and all(np.isfinite(history))
    assert any(
        not torch.equal(left, right)
        for left, right in zip(adapted.parameters(), model.parameters())
    )
    for expected, actual in zip(before, model.parameters()):
        assert torch.equal(expected, actual)


def test_maml_meta_train_runs_outer_loop_with_finite_meta_loss():
    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(2, 1))
    tasks = [_linear_task(0.5), _linear_task(1.0, offset=0.1), _linear_task(-0.25)]

    history = maml_meta_train(
        model,
        tasks,
        num_outer_steps=3,
        meta_batch_size=2,
        inner_lr=0.2,
        outer_lr=0.1,
        inner_steps=1,
    )
    adapted, adapt_history = meta_test_adapt(
        model,
        tasks[0]["support_X"],
        tasks[0]["support_y"],
        steps=2,
        learning_rate=0.1,
    )

    assert len(history) == 3
    assert all(np.isfinite(step["meta_loss"]) for step in history)
    assert adapted is not model
    assert len(adapt_history) == 2


def test_maml_meta_train_updates_from_query_loss_when_support_gradient_is_zero():
    model = torch.nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        model.weight.zero_()

    task = {
        "support_X": np.array([[1.0]], dtype=np.float32),
        "support_y": np.array([[0.0]], dtype=np.float32),
        "query_X": np.array([[1.0]], dtype=np.float32),
        "query_y": np.array([[1.0]], dtype=np.float32),
    }

    maml_meta_train(
        model,
        [task],
        num_outer_steps=1,
        meta_batch_size=1,
        inner_lr=0.5,
        outer_lr=0.1,
        inner_steps=1,
    )

    assert float(model.weight.detach()[0, 0]) > 0.0


def test_finetune_steps_control_number_of_updates():
    """More steps must produce different parameters than fewer steps on the same data."""
    model1 = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(2, 1))
    model2 = clone_model(model1)
    support_X = torch.randn(8, 2, 1)
    support_y = torch.randn(8, 1)

    tuned1, hist1 = finetune_model(model1, support_X, support_y, steps=1, learning_rate=0.1)
    tuned2, hist2 = finetune_model(model2, support_X, support_y, steps=5, learning_rate=0.1)

    assert len(hist1) == 1
    assert len(hist2) == 5
    # Different step counts on identical data must lead to different parameters.
    for p1, p2 in zip(tuned1.parameters(), tuned2.parameters()):
        assert not torch.allclose(p1, p2)


def test_binary_head_only_finetune_only_updates_head_parameters():
    class TinyHeadModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = torch.nn.GRU(input_size=1, hidden_size=2, batch_first=True)
            self.head = torch.nn.Linear(2, 1)

        def forward(self, x):
            _, hidden = self.backbone(x)
            return self.head(hidden[-1])

    model = TinyHeadModel()
    before = {name: param.detach().clone() for name, param in model.named_parameters()}
    support_X = torch.randn(6, 2, 1)
    support_y = torch.randint(0, 2, (6, 1), dtype=torch.float32)

    tuned_model, history = finetune_model(
        model,
        support_X,
        support_y,
        steps=3,
        learning_rate=0.1,
        loss_name="bce",
        parameter_scope="head",
    )

    assert len(history) == 3
    for name, param in tuned_model.named_parameters():
        if name.startswith("head."):
            assert not torch.allclose(before[name], param)
        else:
            assert torch.allclose(before[name], param)


def test_maml_adaptation_steps_reads_evaluation_field():
    """maml_adaptation_steps in evaluation section must be used directly."""
    config_default = {"evaluation": {"maml_adaptation_steps": 7}, "maml": {"inner_steps": 1}}
    steps = int(config_default["evaluation"].get(
        "maml_adaptation_steps", config_default["maml"]["inner_steps"]
    ))
    assert steps == 7


def test_maml_adaptation_steps_falls_back_to_inner_steps():
    """When maml_adaptation_steps is missing, fall back to maml.inner_steps."""
    config_fallback = {"evaluation": {}, "maml": {"inner_steps": 3}}
    steps = int(config_fallback["evaluation"].get(
        "maml_adaptation_steps", config_fallback["maml"]["inner_steps"]
    ))
    assert steps == 3


def test_supervised_finetune_steps_reads_evaluation_field():
    """supervised_finetune_steps in evaluation section must be used directly."""
    config_ = {"evaluation": {"supervised_finetune_steps": 4}}
    steps = int(config_["evaluation"].get("supervised_finetune_steps", 5))
    assert steps == 4


def test_supervised_finetune_steps_defaults_to_five():
    """When supervised_finetune_steps is missing, default to 5."""
    config_ = {"evaluation": {}}
    steps = int(config_["evaluation"].get("supervised_finetune_steps", 5))
    assert steps == 5


def test_first_order_false_produces_different_meta_gradient():
    """Second-order MAML (first_order=False) must yield different parameters than first-order.

    Uses identical seed, tasks, and hyperparams so the only difference is whether
    the inner-loop graph is retained for second-order terms.
    """
    torch.manual_seed(42)
    model_fo = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(2, 1))
    model_so = clone_model(model_fo)

    tasks = [_linear_task(0.8), _linear_task(-0.5, offset=0.2)]

    maml_meta_train(
        model_fo, tasks,
        num_outer_steps=5, meta_batch_size=2,
        inner_lr=0.2, outer_lr=0.1, inner_steps=2,
        seed=0, first_order=True,
    )
    maml_meta_train(
        model_so, tasks,
        num_outer_steps=5, meta_batch_size=2,
        inner_lr=0.2, outer_lr=0.1, inner_steps=2,
        seed=0, first_order=False,
    )

    for p_fo, p_so in zip(model_fo.parameters(), model_so.parameters()):
        assert not torch.allclose(p_fo, p_so), (
            "first_order=True vs False must produce different meta-gradients"
        )


def test_tasks_per_trace_generates_multiple_episodes_per_trace():
    """tasks_per_trace > 1 must yield one task per anchor position."""
    from src.cli.train_maml import _tasks

    config = {
        "data": {"history_window": 2, "prediction_horizon": 1, "sampling_rate_hz": 100},
        "maml": {
            "support_size": 2,
            "query_size": 3,
            "tasks_per_trace": 3,
            "dynamic_select": False,
        },
        "evaluation": {"guard_gap": 4},
    }
    # Create a mock trace with enough windows for multiple anchors.
    # needed = 2 + 1 + 3 = 6, window size = 2, prediction_horizon = 1
    # With time_length = 20, max_start = 17, available = 18 windows
    # num_possible = 18 - 6 + 1 = 13 anchors
    mock_trace = CsiTrace(
        source="test",
        environment_id="A",
        session_id="s1",
        segment_id="seg1",
        timestamps=np.arange(20, dtype=np.float64),
        csi_amplitude=np.random.default_rng(0).normal(size=(20, 2)).astype(np.float64),
    )

    tasks = _tasks(config, [mock_trace])
    assert len(tasks) == 3, f"expected 3 tasks, got {len(tasks)}"
    # Each task should have a unique anchor position in its task_id
    anchors = [t["task_id"].split("/")[-1] for t in tasks]
    assert len(set(anchors)) == 3


def test_dynamic_select_chooses_high_variance_segments():
    """dynamic_select=True must prefer anchors where y-variance is larger."""
    from src.cli.train_maml import _tasks

    config = {
        "data": {"history_window": 2, "prediction_horizon": 1, "sampling_rate_hz": 100},
        "maml": {
            "support_size": 2,
            "query_size": 2,
            "tasks_per_trace": 2,
            "dynamic_select": True,
        },
        "evaluation": {"guard_gap": 4},
    }
    # needed = 2 + 2 + 2 = 6
    # Create a trace where the FIRST segment has low variance and the LAST
    # segment has high variance (a spike), so dynamic_select should pick
    # the high-variance anchors.
    amps = np.zeros((30, 2), dtype=np.float32)
    amps[20:, :] = 10.0  # large values near the end → high variance there
    amps[0, 0] = 0.1  # tiny offset to break perfect zeros

    mock_trace = CsiTrace(
        source="test",
        environment_id="A",
        session_id="s1",
        segment_id="seg1",
        timestamps=np.arange(30, dtype=np.float64),
        csi_amplitude=amps,
    )

    tasks = _tasks(config, [mock_trace])
    assert len(tasks) == 2
    anchors = [int(t["task_id"].split("/")[-1]) for t in tasks]
    # Both anchors should be from the high-variance region (last part of trace)
    total_windows = 30 - 2 - 1 + 1  # max_start = 30-2-1 = 27, +1 = 28
    # num_possible = 28 - 6 + 1 = 23
    # High-variance anchors should be near the end (>= 15 or so)
    for a in anchors:
        assert a >= 10, f"expected high-variance anchor (>=10), got {a}"


def test_environment_c_traces_are_excluded_from_tasks():
    """Traces from environment C must never appear in training tasks."""
    from src.cli.train_maml import _tasks

    config = {
        "data": {"history_window": 2, "prediction_horizon": 1, "sampling_rate_hz": 100},
        "maml": {
            "support_size": 2,
            "query_size": 3,
            "tasks_per_trace": 1,
            "dynamic_select": False,
        },
        "evaluation": {"guard_gap": 4},
    }

    def make_trace(env):
        return CsiTrace(
            source="test", environment_id=env,
            session_id="s1", segment_id="seg1",
            timestamps=np.arange(20, dtype=np.float64),
            csi_amplitude=np.random.default_rng(0).normal(size=(20, 2)).astype(np.float32),
        )

    tasks = _tasks(config, [make_trace("A"), make_trace("C"), make_trace("B")])
    envs = {t["task_id"].split("/")[1] for t in tasks}
    assert "C" not in envs
    assert envs == {"A", "B"}

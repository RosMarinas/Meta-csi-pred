import numpy as np
import torch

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

from __future__ import annotations

import random
from collections.abc import Mapping, Sequence
from typing import Any

import torch
from torch import nn
from torch.func import functional_call

from src.training.finetune import finetune_model
from src.training.supervised import _to_float_tensor


Task = Mapping[str, Any]


def first_order_adapt(
    model: nn.Module,
    support_X: torch.Tensor | Sequence,
    support_y: torch.Tensor | Sequence,
    inner_lr: float,
    inner_steps: int,
    batch_size: int | None = None,
    device: str | torch.device = "cpu",
) -> tuple[nn.Module, list[float]]:
    return finetune_model(
        model,
        support_X,
        support_y,
        steps=inner_steps,
        learning_rate=inner_lr,
        batch_size=batch_size,
        device=device,
    )


def maml_meta_train(
    model: nn.Module,
    tasks: Sequence[Task],
    num_outer_steps: int,
    meta_batch_size: int,
    inner_lr: float,
    outer_lr: float,
    inner_steps: int,
    seed: int = 0,
    device: str | torch.device = "cpu",
    first_order: bool = True,
) -> list[dict[str, float]]:
    if not tasks:
        raise ValueError("tasks must not be empty")

    rng = random.Random(seed)
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=outer_lr)
    criterion = nn.MSELoss()
    history: list[dict[str, float]] = []

    for step in range(num_outer_steps):
        selected_tasks = [tasks[rng.randrange(len(tasks))] for _ in range(meta_batch_size)]
        optimizer.zero_grad()
        query_losses: list[torch.Tensor] = []

        for task in selected_tasks:
            fast_params = dict(model.named_parameters())
            buffers = dict(model.named_buffers())
            support_X = _to_float_tensor(task["support_X"], device)
            support_y = _to_float_tensor(task["support_y"], device)
            query_X = _to_float_tensor(task["query_X"], device)
            query_y = _to_float_tensor(task["query_y"], device)

            for _ in range(inner_steps):
                support_pred = functional_call(model, (fast_params, buffers), (support_X,))
                support_loss = criterion(support_pred, support_y)
                grads = torch.autograd.grad(
                    support_loss,
                    tuple(fast_params.values()),
                    create_graph=not first_order,
                    allow_unused=True,
                )
                fast_params = {
                    name: param if grad is None else param - inner_lr * (grad.detach() if first_order else grad)
                    for (name, param), grad in zip(fast_params.items(), grads)
                }

            query_pred = functional_call(model, (fast_params, buffers), (query_X,))
            query_losses.append(criterion(query_pred, query_y))

        meta_loss = torch.stack(query_losses).mean()
        meta_loss.backward()
        optimizer.step()
        history.append(
            {
                "step": float(step),
                "meta_loss": float(meta_loss.detach().cpu()),
            }
        )

    return history


def meta_test_adapt(
    model: nn.Module,
    support_X: torch.Tensor | Sequence,
    support_y: torch.Tensor | Sequence,
    steps: int,
    learning_rate: float,
    batch_size: int | None = None,
    device: str | torch.device = "cpu",
) -> tuple[nn.Module, list[float]]:
    return finetune_model(
        model,
        support_X,
        support_y,
        steps=steps,
        learning_rate=learning_rate,
        batch_size=batch_size,
        device=device,
    )

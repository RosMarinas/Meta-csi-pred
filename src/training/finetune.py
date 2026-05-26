from __future__ import annotations

from copy import deepcopy
from collections.abc import Sequence

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.training.supervised import _to_float_tensor


def clone_model(model: nn.Module) -> nn.Module:
    return deepcopy(model)


def finetune_model(
    model: nn.Module,
    support_X: torch.Tensor | Sequence,
    support_y: torch.Tensor | Sequence,
    steps: int,
    learning_rate: float,
    batch_size: int | None = None,
    device: str | torch.device = "cpu",
    loss_name: str = "mse",
    parameter_scope: str = "all",
) -> tuple[nn.Module, list[float]]:
    tuned_model = clone_model(model).to(device)
    X_tensor = _to_float_tensor(support_X, device)
    y_tensor = _to_float_tensor(support_y, device)
    batch_size = batch_size or X_tensor.shape[0]
    loader = DataLoader(TensorDataset(X_tensor, y_tensor), batch_size=batch_size, shuffle=True)
    if parameter_scope == "head":
        head_names = {name for name, _ in tuned_model.named_parameters() if name.startswith("head.")}
        if head_names:
            for name, param in tuned_model.named_parameters():
                param.requires_grad = name in head_names
    elif parameter_scope == "bias_only":
        bias_names = {
            name for name, _ in tuned_model.named_parameters()
            if name.endswith(".bias")
        }
        for name, param in tuned_model.named_parameters():
            param.requires_grad = name in bias_names
    trainable_params = [param for param in tuned_model.parameters() if param.requires_grad]
    optimizer = torch.optim.SGD(trainable_params, lr=learning_rate)
    criterion = nn.BCEWithLogitsLoss() if loss_name == "bce" else nn.MSELoss()
    history: list[float] = []

    iterator = iter(loader)
    tuned_model.train()
    for _ in range(steps):
        try:
            batch_X, batch_y = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            batch_X, batch_y = next(iterator)
        optimizer.zero_grad()
        pred = tuned_model(batch_X)
        loss = criterion(pred, batch_y.reshape_as(pred))
        loss.backward()
        optimizer.step()
        history.append(float(loss.detach().cpu()))

    return tuned_model, history

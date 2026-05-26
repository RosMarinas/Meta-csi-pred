from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.training.seed import set_seed


def _to_float_tensor(value: torch.Tensor | Sequence, device: str | torch.device) -> torch.Tensor:
    if torch.is_tensor(value):
        return value.to(device=device, dtype=torch.float32)
    return torch.as_tensor(value, dtype=torch.float32, device=device)


def train_supervised(
    model: nn.Module,
    X: torch.Tensor | Sequence,
    y: torch.Tensor | Sequence,
    num_epochs: int,
    batch_size: int,
    learning_rate: float,
    gradient_clip_norm: float | None = None,
    seed: int = 0,
    device: str | torch.device = "cpu",
    loss_name: str = "mse",
) -> list[float]:
    set_seed(seed)
    model.to(device)
    X_tensor = _to_float_tensor(X, device)
    y_tensor = _to_float_tensor(y, device)
    loader_generator = torch.Generator(device="cpu")
    loader_generator.manual_seed(seed)
    loader = DataLoader(
        TensorDataset(X_tensor, y_tensor),
        batch_size=batch_size,
        shuffle=True,
        generator=loader_generator,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.BCEWithLogitsLoss() if loss_name == "bce" else nn.MSELoss()
    history: list[float] = []

    for _ in range(num_epochs):
        model.train()
        total_loss = 0.0
        total_items = 0
        for batch_X, batch_y in loader:
            optimizer.zero_grad()
            loss = criterion(model(batch_X), batch_y)
            loss.backward()
            if gradient_clip_norm is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip_norm)
            optimizer.step()
            total_loss += float(loss.detach()) * batch_X.shape[0]
            total_items += batch_X.shape[0]
        history.append(total_loss / max(total_items, 1))

    return history


def evaluate_model(
    model: nn.Module,
    X: torch.Tensor | Sequence,
    y: torch.Tensor | Sequence,
    device: str | torch.device = "cpu",
) -> tuple[torch.Tensor, float]:
    was_training = model.training
    model.to(device)
    model.eval()
    X_tensor = _to_float_tensor(X, device)
    y_tensor = _to_float_tensor(y, device)
    criterion = nn.MSELoss()
    with torch.no_grad():
        predictions = model(X_tensor)
        loss = criterion(predictions, y_tensor)
    if was_training:
        model.train()
    return predictions.detach().cpu(), float(loss.detach().cpu())

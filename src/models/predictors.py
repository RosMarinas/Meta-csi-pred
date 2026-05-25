from __future__ import annotations

from typing import Any, Mapping

import torch
from torch import nn


class GRUPredictor(nn.Module):
    """Predict the next CSI vector from a history window."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int = 64,
        num_layers: int = 1,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.input_size = input_size
        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
        )
        self.head = nn.Linear(hidden_size, input_size)

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        if not torch.is_tensor(X):
            X = torch.as_tensor(X, dtype=torch.float32, device=self.head.weight.device)
        else:
            X = X.to(device=self.head.weight.device, dtype=torch.float32)
        _, hidden = self.gru(X)
        return self.head(hidden[-1])


def build_predictor(config: Mapping[str, Any]) -> GRUPredictor:
    model_config = config.get("model", config)
    model_type = model_config.get("type", "gru")
    if model_type != "gru":
        raise ValueError(f"unsupported predictor type: {model_type}")

    input_size = model_config.get("input_size")
    if input_size is None:
        input_size = config.get("data", {}).get("num_subcarriers")
    if input_size is None:
        raise ValueError("input_size or data.num_subcarriers is required")

    return GRUPredictor(
        input_size=int(input_size),
        hidden_size=int(model_config.get("hidden_size", 64)),
        num_layers=int(model_config.get("num_layers", 1)),
        dropout=float(model_config.get("dropout", 0.0)),
    )

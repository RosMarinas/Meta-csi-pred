from __future__ import annotations

import torch
from torch import nn


class PersistenceBaseline(nn.Module):
    """Return the most recent CSI vector in each history window."""

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        if not torch.is_tensor(X):
            X = torch.as_tensor(X, dtype=torch.float32)
        return X[:, -1, :]

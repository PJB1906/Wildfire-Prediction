"""MLP baseline — same features, flattened (no time axis)."""

from __future__ import annotations

import torch
import torch.nn as nn

from src import config


class WildfireMLP(nn.Module):
    def __init__(self, n_features: int, seq_len: int = config.SEQ_LEN, n_classes: int = config.NUM_CLASSES):
        super().__init__()
        in_dim = n_features * seq_len
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_dim, 64),
            nn.ReLU(),
            nn.Dropout(config.DROPOUT),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

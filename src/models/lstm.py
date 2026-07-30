"""LSTM sequence classifier for wildfire risk."""

from __future__ import annotations

import torch
import torch.nn as nn

from src import config


class WildfireLSTM(nn.Module):
    def __init__(self, n_features: int, n_classes: int = config.NUM_CLASSES):
        super().__init__()
        self.lstm1 = nn.LSTM(
            input_size=n_features,
            hidden_size=config.LSTM_HIDDEN_1,
            batch_first=True,
        )
        self.dropout = nn.Dropout(config.DROPOUT)
        self.lstm2 = nn.LSTM(
            input_size=config.LSTM_HIDDEN_1,
            hidden_size=config.LSTM_HIDDEN_2,
            batch_first=True,
        )
        self.head = nn.Sequential(
            nn.Linear(config.LSTM_HIDDEN_2, 16),
            nn.ReLU(),
            nn.Linear(16, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, F)
        out, _ = self.lstm1(x)
        out = self.dropout(out)
        out, _ = self.lstm2(out)
        last = out[:, -1, :]
        return self.head(last)

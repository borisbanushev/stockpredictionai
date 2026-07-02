"""Models, following the readme's architecture choices:

* Generator — LSTM over a window of engineered features, predicting the next
  day's (scaled) close (section "The Generator - One layer RNN").
* Discriminator — 1D CNN over the close-price sequence with the predicted
  point appended, judging real vs generated continuations (section
  "The Discriminator - 1D CNN").
"""

from __future__ import annotations

import torch
from torch import nn


class LSTMGenerator(nn.Module):
    def __init__(self, n_features: int, hidden: int = 64, layers: int = 2,
                 dropout: float = 0.2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=n_features,
            hidden_size=hidden,
            num_layers=layers,
            batch_first=True,
            dropout=dropout if layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden, hidden // 2),
            nn.GELU(),  # readme's activation of choice
            nn.Dropout(dropout),
            nn.Linear(hidden // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :]).squeeze(-1)


class CNNDiscriminator(nn.Module):
    """Judges a (window + 1)-long close sequence as real or generated."""

    def __init__(self, seq_len: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=5, stride=2, padding=2),
            nn.LeakyReLU(0.01),
            nn.Conv1d(32, 64, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm1d(64),
            nn.LeakyReLU(0.01),
            nn.Conv1d(64, 128, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm1d(128),
            nn.LeakyReLU(0.01),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(128, 32),
            nn.LeakyReLU(0.01),
            nn.Linear(32, 1),
        )

    def forward(self, seq: torch.Tensor) -> torch.Tensor:
        return self.net(seq.unsqueeze(1)).squeeze(-1)

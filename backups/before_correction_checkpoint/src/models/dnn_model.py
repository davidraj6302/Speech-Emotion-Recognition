"""PyTorch Deep Neural Network (DNN) for utterance-level 39-dim MFCC SER."""

from __future__ import annotations

import torch
import torch.nn as nn


class EmotionDNN(nn.Module):
    """Multi-layer Perceptron with BatchNorm and Dropout over pooled 39-dim MFCC features."""

    def __init__(self, input_dim: int = 195, num_classes: int = 7, hidden_dims=(128, 64), dropout: float = 0.35) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.num_classes = int(num_classes)
        h1, h2 = int(hidden_dims[0]), int(hidden_dims[1])

        self.encoder = nn.Sequential(
            nn.Linear(self.input_dim, h1),
            nn.BatchNorm1d(h1),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(h1, h2),
            nn.BatchNorm1d(h2),
            nn.ReLU(),
            nn.Dropout(max(0.1, dropout - 0.05)),
        )
        self.head = nn.Linear(h2, self.num_classes)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Return 64-dim utterance-level latent representation."""
        return self.encoder(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        emb = self.encode(x)
        return self.head(emb)

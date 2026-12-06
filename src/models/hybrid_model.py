"""PyTorch DNN-HNN Hybrid architecture combining pooled and hierarchical sequence branches."""

from __future__ import annotations

import torch
import torch.nn as nn

from src.models.dnn_model import EmotionDNN
from src.models.hnn_model import EmotionHNN


class EmotionDNNHNNHybrid(nn.Module):
    """Feature-level fusion hybrid combining DNN (pooled) and HNN (hierarchical sequence) branches."""

    def __init__(
        self,
        pooled_dim: int = 195,
        frame_dim: int = 39,
        num_classes: int = 7,
        branch_dim: int = 64,
        dropout: float = 0.35,
    ) -> None:
        super().__init__()
        self.dnn_branch = EmotionDNN(
            input_dim=pooled_dim,
            num_classes=num_classes,
            hidden_dims=(128, branch_dim),
            dropout=dropout,
        )
        self.hnn_branch = EmotionHNN(
            frame_dim=frame_dim,
            num_classes=num_classes,
            hidden_dim=branch_dim,
            dropout=max(0.2, dropout - 0.05),
        )
        self.fusion = nn.Sequential(
            nn.LayerNorm(branch_dim * 2),
            nn.Linear(branch_dim * 2, branch_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.head = nn.Linear(branch_dim, num_classes)

    def forward(
        self,
        x_pooled: torch.Tensor,
        x_seq: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        z_dnn = self.dnn_branch.encode(x_pooled)
        z_hnn = self.hnn_branch.encode(x_seq, mask)
        fused = self.fusion(torch.cat([z_dnn, z_hnn], dim=1))
        return self.head(fused)

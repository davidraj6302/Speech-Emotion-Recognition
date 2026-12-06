"""PyTorch Hierarchical Neural Network (HNN) for frame-to-utterance SER."""

from __future__ import annotations

import torch
import torch.nn as nn


class EmotionHNN(nn.Module):
    """Two-level Hierarchical Neural Network over variable-length 39-dim MFCC sequences.

    Level 1 (Frame-Level Representation):
        Two masked 1D convolutional blocks extract local acoustic dynamics across
        neighboring speech frames while zeroing out padded positions.
    Level 2 (Utterance-Level Representation):
        Masked additive attention pooling + masked temporal mean pooling aggregate
        frame representations into a fixed-length utterance embedding without letting
        padded frames influence attention weights or pooled statistics.
    Classification Head:
        Maps the utterance embedding to class logits.
    """

    def __init__(
        self,
        frame_dim: int = 39,
        num_classes: int = 7,
        hidden_dim: int = 64,
        dropout: float = 0.30,
    ) -> None:
        super().__init__()
        self.frame_dim = int(frame_dim)
        self.num_classes = int(num_classes)
        self.hidden_dim = int(hidden_dim)

        # Level 1: Frame-level temporal convolutions
        self.conv1 = nn.Conv1d(self.frame_dim, self.hidden_dim, kernel_size=5, padding=2)
        self.bn1 = nn.BatchNorm1d(self.hidden_dim)
        self.conv2 = nn.Conv1d(self.hidden_dim, self.hidden_dim, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm1d(self.hidden_dim)
        self.act = nn.ReLU()
        self.frame_drop = nn.Dropout(max(0.1, dropout - 0.05))

        # Level 2: Masked attention pooling + utterance projection
        self.attn_proj = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.attn_vec = nn.Linear(self.hidden_dim, 1, bias=False)

        self.utt_proj = nn.Sequential(
            nn.Linear(self.hidden_dim * 2, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        # Classification head
        self.head = nn.Linear(self.hidden_dim, self.num_classes)

    def encode(self, x_seq: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Encode (B, T, 39) sequences with boolean valid-frame mask (B, T) -> (B, hidden_dim)."""
        # x_seq: (B, T, F) -> (B, F, T); zero out padded input frames before convolutions
        m_float = mask.unsqueeze(1).float()  # (B, 1, T)
        h = x_seq.transpose(1, 2) * m_float

        h = self.frame_drop(self.act(self.bn1(self.conv1(h)))) * m_float
        h = self.frame_drop(self.act(self.bn2(self.conv2(h)))) * m_float

        h_frames = h.transpose(1, 2)  # (B, T, H)

        # Masked attention scores
        attn_logits = self.attn_vec(torch.tanh(self.attn_proj(h_frames))).squeeze(-1)  # (B, T)
        attn_logits = attn_logits.masked_fill(~mask, -1e9)
        attn_weights = torch.softmax(attn_logits, dim=1).unsqueeze(-1)  # (B, T, 1)
        attn_pool = torch.sum(h_frames * attn_weights, dim=1)  # (B, H)

        # Masked mean pooling
        valid_counts = mask.sum(dim=1, keepdim=True).clamp(min=1).float()
        mean_pool = torch.sum(h_frames * mask.unsqueeze(-1).float(), dim=1) / valid_counts

        combined = torch.cat([attn_pool, mean_pool], dim=1)  # (B, 2H)
        return self.utt_proj(combined)

    def forward(self, x_seq: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        utt_emb = self.encode(x_seq, mask)
        return self.head(utt_emb)

"""Confusion matrix visualization utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns


def plot_confusion_matrix(
    cm: np.ndarray,
    labels: Sequence[str],
    title: str,
    out_path: Path,
) -> Path:
    """Save a high-resolution confusion matrix PNG with raw counts and row percentages."""
    cm_arr = np.asarray(cm, dtype=int)
    row_sums = np.maximum(cm_arr.sum(axis=1, keepdims=True), 1)
    cm_pct = cm_arr / row_sums * 100.0

    annot = np.empty_like(cm_arr, dtype=object)
    for i in range(cm_arr.shape[0]):
        for j in range(cm_arr.shape[1]):
            annot[i, j] = f"{cm_arr[i, j]}\n({cm_pct[i, j]:.0f}%)"

    fig, ax = plt.subplots(figsize=(8.5, 6.8))
    sns.heatmap(
        cm_arr,
        annot=annot,
        fmt="",
        cmap="Blues",
        xticklabels=list(labels),
        yticklabels=list(labels),
        cbar_kws={"label": "Utterance Count"},
        ax=ax,
    )
    ax.set_xlabel("Predicted Emotion", fontsize=11)
    ax.set_ylabel("True Emotion", fontsize=11)
    ax.set_title(title, fontsize=12, fontweight="bold")
    fig.tight_layout()

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path

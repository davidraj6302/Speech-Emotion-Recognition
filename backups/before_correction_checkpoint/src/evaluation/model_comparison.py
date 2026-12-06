"""Cross-model comparison charts and tables."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_model_comparison_chart(df: pd.DataFrame, out_path: Path) -> Path:
    """Generate comparison chart of actual EmoDB held-out test Accuracy and Macro F1."""
    plot_df = df.sort_values("macro_f1", ascending=True)
    y = np.arange(len(plot_df))
    h = 0.36

    fig, ax = plt.subplots(figsize=(11, max(5.2, 0.58 * len(plot_df))))
    bars1 = ax.barh(y + h / 2, plot_df["accuracy"] * 100.0, h, label="Test Accuracy (%)", color="#2b8cbe")
    bars2 = ax.barh(y - h / 2, plot_df["macro_f1"] * 100.0, h, label="Test Macro F1 (%)", color="#e34a33")

    for b in bars1:
        ax.text(b.get_width() + 0.8, b.get_y() + b.get_height() / 2, f"{b.get_width():.1f}%", va="center", fontsize=8.5)
    for b in bars2:
        ax.text(b.get_width() + 0.8, b.get_y() + b.get_height() / 2, f"{b.get_width():.1f}%", va="center", fontsize=8.5)

    ax.set_yticks(y)
    ax.set_yticklabels(plot_df["model_name"], fontsize=9.5)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Percentage (%)")
    ax.set_title("Berlin EmoDB Speaker-Disjoint Held-Out Test Comparison (231 Utterances, 7 Classes)")
    ax.legend(loc="lower right")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path

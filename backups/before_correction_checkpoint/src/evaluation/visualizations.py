"""Research-grade training, validation, acoustic, and diagnostic visualizations."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve
from sklearn.preprocessing import label_binarize


def plot_training_history(
    history_rows: List[Dict[str, Any]],
    model_title: str,
    out_dir: Path,
    slug: str,
    best_epoch: Optional[int] = None,
) -> Dict[str, str]:
    """Generate actual epoch-wise Loss and Accuracy curves and export CSV history."""
    df = pd.DataFrame(history_rows)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    csv_path = out_dir / f"{slug}_history.csv"
    df.to_csv(csv_path, index=False)

    if best_epoch is None and "val_loss" in df.columns:
        best_epoch = int(df.loc[df["val_loss"].idxmin(), "epoch"])

    # 1. Loss curve
    loss_path = out_dir / f"{slug}_loss_curve.png"
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(df["epoch"], df["train_loss"], label="Training Loss", lw=2, color="#1f77b4")
    ax.plot(df["epoch"], df["val_loss"], label="Validation Loss", lw=2, color="#d62728")
    if best_epoch is not None:
        ax.axvline(best_epoch, color="#2ca02c", linestyle="--", lw=1.5, label=f"Best Epoch ({best_epoch})")
    ax.set_title(f"{model_title} — Training vs Validation Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Cross-Entropy Loss")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(loss_path, dpi=180)
    plt.close(fig)

    # 2. Accuracy curve
    acc_path = out_dir / f"{slug}_accuracy_curve.png"
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(df["epoch"], df["train_acc"], label="Training Accuracy", lw=2, color="#1f77b4")
    ax.plot(df["epoch"], df["val_acc"], label="Validation Accuracy", lw=2, color="#d62728")
    if best_epoch is not None:
        ax.axvline(best_epoch, color="#2ca02c", linestyle="--", lw=1.5, label=f"Best Epoch ({best_epoch})")
    ax.set_title(f"{model_title} — Training vs Validation Accuracy")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0.0, 1.05)
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(acc_path, dpi=180)
    plt.close(fig)

    # 3. Combined 1x2 summary
    combo_path = out_dir / f"{slug}_training_history.png"
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    axes[0].plot(df["epoch"], df["train_loss"], label="Train Loss", lw=2)
    axes[0].plot(df["epoch"], df["val_loss"], label="Val Loss", lw=2)
    if best_epoch is not None:
        axes[0].axvline(best_epoch, color="green", linestyle="--", label=f"Best ({best_epoch})")
    axes[0].set_title(f"{model_title}: Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.25)

    axes[1].plot(df["epoch"], df["train_acc"], label="Train Acc", lw=2)
    axes[1].plot(df["epoch"], df["val_acc"], label="Val Acc", lw=2)
    if best_epoch is not None:
        axes[1].axvline(best_epoch, color="green", linestyle="--", label=f"Best ({best_epoch})")
    axes[1].set_title(f"{model_title}: Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_ylim(0.0, 1.05)
    axes[1].legend()
    axes[1].grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(combo_path, dpi=180)
    plt.close(fig)

    return {
        "history_csv": str(csv_path),
        "loss_png": str(loss_path),
        "accuracy_png": str(acc_path),
        "combined_png": str(combo_path),
    }


def plot_classical_cv_performance(
    cv_results: List[Dict[str, Any]],
    model_title: str,
    out_path: Path,
) -> Path:
    """Plot genuine GroupKFold CV macro-F1 across hyperparameter configurations."""
    df = pd.DataFrame(cv_results).sort_values("mean_val_f1", ascending=True)
    labels = [
        ", ".join(f"{k.replace('clf__', '')}={v}" for k, v in row["params"].items())
        for _, row in df.iterrows()
    ]
    fig, ax = plt.subplots(figsize=(10, max(4.5, 0.35 * len(labels))))
    y_pos = np.arange(len(labels))
    ax.barh(y_pos, df["mean_val_f1"], xerr=df["std_val_f1"], color="#2b8cbe", alpha=0.85, capsize=3)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel("5-Fold Speaker-Disjoint GroupKFold Macro F1")
    ax.set_title(f"{model_title} — Cross-Validation Hyperparameter Performance")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def plot_hmm_diagnostics(
    val_search: List[Dict[str, Any]],
    transition_matrices: Dict[str, List[List[float]]],
    out_dir: Path,
) -> Dict[str, str]:
    """Plot HMM state-count validation curve and sample class state transition heatmaps."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.DataFrame(val_search)
    search_path = out_dir / "hmm_state_validation.png"
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.plot(df["n_states"], df["val_macro_f1"], marker="o", lw=2, label="Validation Macro F1")
    ax.plot(df["n_states"], df["val_accuracy"], marker="s", lw=2, label="Validation Accuracy")
    ax.set_title("Gaussian HMM — Hidden State Tuning on Speaker-Disjoint Validation Set")
    ax.set_xlabel("Number of Hidden States per Emotion HMM")
    ax.set_ylabel("Score")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(search_path, dpi=180)
    plt.close(fig)

    # Transition matrix grid (first up to 4 classes or all 7)
    classes = sorted(transition_matrices.keys())
    n_cls = len(classes)
    cols = min(4, n_cls)
    rows = int(np.ceil(n_cls / cols))
    trans_path = out_dir / "hmm_transition_matrices.png"
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 3.4 * rows))
    axes_flat = np.atleast_1d(axes).ravel()
    for idx, cls in enumerate(classes):
        mat = np.asarray(transition_matrices[cls])
        sns.heatmap(mat, annot=True, fmt=".2f", cmap="YlGnBu", cbar=False, ax=axes_flat[idx], vmin=0, vmax=1)
        axes_flat[idx].set_title(f"{cls} ({mat.shape[0]} states)")
        axes_flat[idx].set_xlabel("To State")
        axes_flat[idx].set_ylabel("From State")
    for j in range(n_cls, len(axes_flat)):
        axes_flat[j].axis("off")
    fig.suptitle("Learned Gaussian HMM State Transition Matrices", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(trans_path, dpi=180)
    plt.close(fig)

    return {"state_validation_png": str(search_path), "transition_matrices_png": str(trans_path)}


def plot_per_class_metrics(
    per_class: Dict[str, Dict[str, float]],
    model_title: str,
    out_path: Path,
) -> Path:
    """Plot per-class precision, recall, and F1 grouped bar chart."""
    classes = list(per_class.keys())
    prec = [per_class[c]["precision"] for c in classes]
    rec = [per_class[c]["recall"] for c in classes]
    f1 = [per_class[c]["f1"] for c in classes]

    x = np.arange(len(classes))
    w = 0.26
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(x - w, prec, w, label="Precision", color="#4c72b0")
    ax.bar(x, rec, w, label="Recall", color="#55a868")
    ax.bar(x + w, f1, w, label="F1 Score", color="#c44e52")
    ax.set_xticks(x)
    ax.set_xticklabels(classes, rotation=20)
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title(f"{model_title} — Per-Class Precision, Recall & F1 (Held-Out Test)")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def plot_roc_pr_curves(
    y_true: Sequence[str],
    y_proba: np.ndarray,
    labels: Sequence[str],
    model_title: str,
    out_dir: Path,
    slug: str,
) -> Dict[str, str]:
    """Generate multi-class OvR ROC and Precision-Recall curves."""
    lbls = list(labels)
    y_bin = label_binarize(list(y_true), classes=lbls)
    probs = np.asarray(y_proba, dtype=np.float64)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    roc_path = out_dir / f"{slug}_roc_curves.png"
    fig, ax = plt.subplots(figsize=(8.5, 6))
    for i, lbl in enumerate(lbls):
        if np.sum(y_bin[:, i]) == 0:
            continue
        fpr, tpr, _ = roc_curve(y_bin[:, i], probs[:, i])
        auc_i = roc_auc_score(y_bin[:, i], probs[:, i])
        ax.plot(fpr, tpr, lw=1.7, label=f"{lbl} (AUC={auc_i:.2f})")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(f"{model_title} — One-vs-Rest ROC Curves")
    ax.legend(loc="lower right", fontsize=8.5)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(roc_path, dpi=180)
    plt.close(fig)

    pr_path = out_dir / f"{slug}_pr_curves.png"
    fig, ax = plt.subplots(figsize=(8.5, 6))
    for i, lbl in enumerate(lbls):
        if np.sum(y_bin[:, i]) == 0:
            continue
        p, r, _ = precision_recall_curve(y_bin[:, i], probs[:, i])
        ap_i = average_precision_score(y_bin[:, i], probs[:, i])
        ax.plot(r, p, lw=1.7, label=f"{lbl} (AP={ap_i:.2f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(f"{model_title} — Precision-Recall Curves")
    ax.legend(loc="lower left", fontsize=8.5)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(pr_path, dpi=180)
    plt.close(fig)

    return {"roc_png": str(roc_path), "pr_png": str(pr_path)}


def plot_dataset_distribution(emodb_df: pd.DataFrame, out_path: Path) -> Path:
    """Plot EmoDB emotion class distribution across speaker-disjoint train/val/test splits."""
    ct = pd.crosstab(emodb_df["emotion"], emodb_df["split"])
    ordered_cols = [c for c in ("train", "val", "test") if c in ct.columns]
    ct = ct[ordered_cols]

    fig, ax = plt.subplots(figsize=(10, 5.2))
    ct.plot(kind="bar", ax=ax, color=["#2b8cbe", "#fdae61", "#d7191c"][: len(ordered_cols)])
    ax.set_title("Berlin EmoDB Class Distribution Across Speaker-Disjoint Splits")
    ax.set_xlabel("Emotion Class")
    ax.set_ylabel("Utterance Count")
    ax.tick_params(axis="x", rotation=20)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def plot_mfcc_example(
    mfcc_39: np.ndarray,
    sample_rate: int,
    hop_length: int,
    title: str,
    out_path: Path,
) -> Path:
    """Visualize 13 Static MFCC, 13 Delta, and 13 Delta-Delta coefficients over time."""
    mat = np.asarray(mfcc_39)  # (n_frames, 39)
    times = np.arange(mat.shape[0]) * (hop_length / float(sample_rate))

    fig, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=True)
    panels = [
        (mat[:, :13].T, "Static MFCC (0..12)"),
        (mat[:, 13:26].T, "First-Order Delta MFCC (0..12)"),
        (mat[:, 26:39].T, "Second-Order Delta-Delta MFCC (0..12)"),
    ]
    for ax, (sub, label) in zip(axes, panels):
        im = ax.imshow(
            sub,
            aspect="auto",
            origin="lower",
            extent=[0, times[-1] if len(times) else 1, 0, 13],
            cmap="coolwarm",
        )
        ax.set_ylabel("Coeff")
        ax.set_title(label)
        fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    axes[-1].set_xlabel("Time (s)")
    fig.suptitle(title, fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path

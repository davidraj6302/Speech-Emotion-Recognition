"""Classification metrics computation including macro/weighted/per-class scores and ROC/PR AUC."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.preprocessing import label_binarize


def compute_classification_metrics(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    labels: Sequence[str],
    y_proba: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Compute standardized evaluation metrics on identical label definitions."""
    y_t = list(y_true)
    y_p = list(y_pred)
    lbls = list(labels)

    acc = float(accuracy_score(y_t, y_p))
    p_mac, r_mac, f1_mac, _ = precision_recall_fscore_support(
        y_t, y_p, labels=lbls, average="macro", zero_division=0
    )
    p_wt, r_wt, f1_wt, _ = precision_recall_fscore_support(
        y_t, y_p, labels=lbls, average="weighted", zero_division=0
    )
    p_cls, r_cls, f1_cls, sup_cls = precision_recall_fscore_support(
        y_t, y_p, labels=lbls, average=None, zero_division=0
    )

    per_class = {}
    for lbl, p, r, f, s in zip(lbls, p_cls, r_cls, f1_cls, sup_cls):
        per_class[lbl] = {
            "precision": float(p),
            "recall": float(r),
            "f1": float(f),
            "support": int(s),
        }

    cm = confusion_matrix(y_t, y_p, labels=lbls)

    roc_auc_macro: Optional[float] = None
    pr_auc_macro: Optional[float] = None
    auc_note: Optional[str] = None

    if y_proba is not None:
        probs = np.asarray(y_proba, dtype=np.float64)
        if probs.ndim == 2 and probs.shape == (len(y_t), len(lbls)):
            y_bin = label_binarize(y_t, classes=lbls)
            if y_bin.shape[1] == len(lbls) and np.all(np.sum(y_bin, axis=0) > 0):
                try:
                    roc_auc_macro = float(roc_auc_score(y_bin, probs, average="macro", multi_class="ovr"))
                except Exception as exc:
                    auc_note = f"ROC-AUC unavailable: {exc}"
                try:
                    pr_auc_macro = float(average_precision_score(y_bin, probs, average="macro"))
                except Exception as exc:
                    auc_note = f"PR-AUC unavailable: {exc}"
            else:
                auc_note = "Not all classes present in y_true for OvR AUC."
        else:
            auc_note = f"Probability matrix shape {probs.shape} does not match ({len(y_t)}, {len(lbls)})."
    else:
        auc_note = "Model does not expose multi-class probability scores."

    return {
        "accuracy": acc,
        "macro_precision": float(p_mac),
        "macro_recall": float(r_mac),
        "macro_f1": float(f1_mac),
        "weighted_precision": float(p_wt),
        "weighted_recall": float(r_wt),
        "weighted_f1": float(f1_wt),
        "roc_auc_macro": roc_auc_macro,
        "pr_auc_macro": pr_auc_macro,
        "auc_note": auc_note,
        "per_class": per_class,
        "labels": lbls,
        "confusion_matrix": cm.tolist(),
    }

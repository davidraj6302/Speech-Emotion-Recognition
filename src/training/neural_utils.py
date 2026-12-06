"""Shared utilities for PyTorch DNN, HNN, and Hybrid training without test leakage."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from scipy.optimize import minimize_scalar
from scipy.special import softmax
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.utils.class_weight import compute_class_weight

from config.settings import RANDOM_SEED
from src.audio.preprocessing import preprocess_audio
from src.datasets.manager import SampleRecord, load_emodb_records
from src.features.mfcc_extractor import extract_mfcc_39, extract_pooled_mfcc_39


def set_all_seeds(seed: int = RANDOM_SEED) -> None:
    """Fix Python, NumPy, and PyTorch seeds for reproducible neural training."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@dataclass
class PreparedNeuralData:
    """Container holding train/val/test tensors, training-only scalers, and class metadata."""

    classes: List[str]
    label_encoder: LabelEncoder
    class_weights: torch.Tensor
    pooled_scaler: StandardScaler
    frame_scaler: StandardScaler
    max_seq_len: int

    X_pool_tr: np.ndarray
    X_pool_val: np.ndarray
    X_pool_te: np.ndarray

    X_seq_tr: np.ndarray
    mask_tr: np.ndarray
    X_seq_val: np.ndarray
    mask_val: np.ndarray
    X_seq_te: np.ndarray
    mask_te: np.ndarray

    y_tr: np.ndarray
    y_val: np.ndarray
    y_te: np.ndarray

    y_tr_str: List[str]
    y_val_str: List[str]
    y_te_str: List[str]


def pad_sequences_with_mask(
    sequences: Sequence[np.ndarray],
    scaler: StandardScaler,
    max_len: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Standardize each frame sequence with training-only scaler and pad to (N, max_len, F)."""
    n = len(sequences)
    feat_dim = sequences[0].shape[1]
    padded = np.zeros((n, max_len, feat_dim), dtype=np.float32)
    mask = np.zeros((n, max_len), dtype=bool)
    for i, seq in enumerate(sequences):
        scaled = scaler.transform(np.asarray(seq, dtype=np.float64)).astype(np.float32)
        t = min(len(scaled), max_len)
        padded[i, :t, :] = scaled[:t]
        mask[i, :t] = True
    return padded, mask


def prepare_emodb_neural_data(max_seq_cap: int = 600) -> PreparedNeuralData:
    """Extract 39-dim pooled and frame sequences for EmoDB train/val/test with zero leakage."""
    records = load_emodb_records()

    def _collect(split_name: str):
        recs = [r for r in records if r.split == split_name]
        pooled, seqs, labels = [], [], []
        for r in recs:
            proc = preprocess_audio(audio_path=r.filepath)
            seq = extract_mfcc_39(audio=proc)
            pool = extract_pooled_mfcc_39(audio=proc)
            seqs.append(seq)
            pooled.append(pool)
            labels.append(r.emotion)
        return np.vstack(pooled), seqs, labels

    X_pool_tr_raw, seqs_tr, y_tr_str = _collect("train")
    X_pool_val_raw, seqs_val, y_val_str = _collect("val")
    X_pool_te_raw, seqs_te, y_te_str = _collect("test")

    le = LabelEncoder()
    y_tr = le.fit_transform(y_tr_str)
    y_val = le.transform(y_val_str)
    y_te = le.transform(y_te_str)

    cw = compute_class_weight(class_weight="balanced", classes=np.arange(len(le.classes_)), y=y_tr)
    class_weights = torch.tensor(cw, dtype=torch.float32)

    # Fit scalers strictly on training data
    pooled_scaler = StandardScaler().fit(X_pool_tr_raw)
    X_pool_tr = pooled_scaler.transform(X_pool_tr_raw).astype(np.float32)
    X_pool_val = pooled_scaler.transform(X_pool_val_raw).astype(np.float32)
    X_pool_te = pooled_scaler.transform(X_pool_te_raw).astype(np.float32)

    frame_scaler = StandardScaler().fit(np.vstack(seqs_tr))
    observed_max = max(max(len(s) for s in seqs_tr), max(len(s) for s in seqs_val))
    max_seq_len = min(int(max_seq_cap), int(observed_max))

    X_seq_tr, mask_tr = pad_sequences_with_mask(seqs_tr, frame_scaler, max_seq_len)
    X_seq_val, mask_val = pad_sequences_with_mask(seqs_val, frame_scaler, max_seq_len)
    X_seq_te, mask_te = pad_sequences_with_mask(seqs_te, frame_scaler, max_seq_len)

    return PreparedNeuralData(
        classes=le.classes_.tolist(),
        label_encoder=le,
        class_weights=class_weights,
        pooled_scaler=pooled_scaler,
        frame_scaler=frame_scaler,
        max_seq_len=max_seq_len,
        X_pool_tr=X_pool_tr,
        X_pool_val=X_pool_val,
        X_pool_te=X_pool_te,
        X_seq_tr=X_seq_tr,
        mask_tr=mask_tr,
        X_seq_val=X_seq_val,
        mask_val=mask_val,
        X_seq_te=X_seq_te,
        mask_te=mask_te,
        y_tr=y_tr,
        y_val=y_val,
        y_te=y_te,
        y_tr_str=y_tr_str,
        y_val_str=y_val_str,
        y_te_str=y_te_str,
    )


def calibrate_temperature_from_logits(logits: np.ndarray, y_true_idx: np.ndarray) -> float:
    """Fit post-hoc temperature scalar on validation logits only."""
    def nll(temp: float) -> float:
        probs = softmax(logits / temp, axis=1)
        probs = np.clip(probs, 1e-12, 1.0)
        return float(-np.mean(np.log(probs[np.arange(len(y_true_idx)), y_true_idx])))

    res = minimize_scalar(nll, bounds=(0.2, 10.0), method="bounded")
    return float(res.x) if res.success else 1.0


def evaluate_predictions(y_true_str: Sequence[str], pred_idx: np.ndarray, le: LabelEncoder) -> Dict[str, float]:
    pred_str = le.inverse_transform(pred_idx)
    acc = float(accuracy_score(y_true_str, pred_str))
    p_mac, r_mac, f1_mac, _ = precision_recall_fscore_support(y_true_str, pred_str, average="macro", zero_division=0)
    p_wt, r_wt, f1_wt, _ = precision_recall_fscore_support(y_true_str, pred_str, average="weighted", zero_division=0)
    return {
        "accuracy": acc,
        "macro_precision": float(p_mac),
        "macro_recall": float(r_mac),
        "macro_f1": float(f1_mac),
        "weighted_precision": float(p_wt),
        "weighted_recall": float(r_wt),
        "weighted_f1": float(f1_wt),
    }

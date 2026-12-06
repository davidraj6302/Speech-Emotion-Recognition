"""Neutral-only speech baseline and out-of-distribution emotional deviation model."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import librosa
import numpy as np
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

from config.settings import AUDIO_CONFIG, RANDOM_SEED


class NeutralSpeechBaseline:
    """One-class / Mahalanobis deviation model trained exclusively on neutral speech.

    Scientific scope: This model learns a reference distribution of neutral vocal acoustics
    from 39-dim MFCC pooled features. It does NOT perform 7-class supervised emotion
    classification; instead it quantifies acoustic deviation from neutral speech.
    """

    def __init__(self, variance_retain: float = 0.90, ocsvm_nu: float = 0.10) -> None:
        self.variance_retain = variance_retain
        self.ocsvm_nu = ocsvm_nu
        self.scaler = StandardScaler()
        self.pca: Optional[PCA] = None
        self.cov_model = LedoitWolf()
        self.ocsvm = OneClassSVM(kernel="rbf", gamma="scale", nu=ocsvm_nu)
        self.threshold: float = 0.0
        self.threshold_method: str = "neutral_val_youden_j"
        self.neutral_train_stats: Dict[str, float] = {}
        self.is_fitted: bool = False

    def fit(self, X_neutral_train: np.ndarray) -> "NeutralSpeechBaseline":
        """Fit scaler, PCA subspace, Ledoit-Wolf covariance, and One-Class SVM on neutral-only training data."""
        X = np.asarray(X_neutral_train, dtype=np.float64)
        if X.ndim != 2 or X.shape[0] < 5:
            raise ValueError(f"Need at least 5 neutral training samples, got shape {X.shape}.")

        Xs = self.scaler.fit_transform(X)
        max_components = max(2, min(X.shape[0] - 2, X.shape[1], 16))
        self.pca = PCA(n_components=min(max_components, Xs.shape[1]), random_state=RANDOM_SEED)
        Z = self.pca.fit_transform(Xs)

        # Keep enough components to explain target variance (at least 2)
        cumvar = np.cumsum(self.pca.explained_variance_ratio_)
        n_keep = int(np.searchsorted(cumvar, self.variance_retain) + 1)
        n_keep = max(2, min(n_keep, Z.shape[1]))
        if n_keep < Z.shape[1]:
            self.pca = PCA(n_components=n_keep, random_state=RANDOM_SEED)
            Z = self.pca.fit_transform(Xs)

        self.cov_model.fit(Z)
        self.ocsvm.fit(Z)

        train_dists = self.mahalanobis_distance(X)
        self.threshold = float(np.percentile(train_dists, 95))
        self.threshold_method = "neutral_train_95th_percentile"
        self.neutral_train_stats = {
            "n_samples": int(X.shape[0]),
            "n_features_raw": int(X.shape[1]),
            "n_pca_components": int(Z.shape[1]),
            "explained_variance_ratio": float(np.sum(self.pca.explained_variance_ratio_)),
            "train_dist_mean": float(np.mean(train_dists)),
            "train_dist_std": float(np.std(train_dists)),
            "train_dist_p95": float(np.percentile(train_dists, 95)),
        }
        self.is_fitted = True
        return self

    def mahalanobis_distance(self, X: np.ndarray) -> np.ndarray:
        """Compute regularized Mahalanobis distance in the neutral PCA subspace."""
        Xs = self.scaler.transform(np.asarray(X, dtype=np.float64))
        Z = self.pca.transform(Xs)
        return np.sqrt(np.maximum(0.0, self.cov_model.mahalanobis(Z)))

    def ocsvm_anomaly_score(self, X: np.ndarray) -> np.ndarray:
        """Return higher-is-more-anomalous One-Class SVM score (-decision_function)."""
        Xs = self.scaler.transform(np.asarray(X, dtype=np.float64))
        Z = self.pca.transform(Xs)
        return -self.ocsvm.decision_function(Z)

    def calibrate_threshold(
        self,
        X_val_neutral: np.ndarray,
        X_val_emotional: Optional[np.ndarray] = None,
    ) -> float:
        """Select anomaly threshold using validation data only (never test data)."""
        d_neu = self.mahalanobis_distance(X_val_neutral)
        if X_val_emotional is None or len(X_val_emotional) == 0:
            self.threshold = float(np.percentile(d_neu, 95))
            self.threshold_method = "neutral_val_95th_percentile"
            return self.threshold

        d_emo = self.mahalanobis_distance(X_val_emotional)
        scores = np.concatenate([d_neu, d_emo])
        y_true = np.concatenate([np.zeros(len(d_neu), dtype=int), np.ones(len(d_emo), dtype=int)])

        fpr, tpr, thresholds = roc_curve(y_true, scores)
        j_scores = tpr - fpr
        best_idx = int(np.argmax(j_scores))
        best_thr = float(thresholds[best_idx])
        if not np.isfinite(best_thr):
            best_thr = float(np.percentile(d_neu, 90))
        self.threshold = best_thr
        self.threshold_method = "validation_youden_j_max_tpr_minus_fpr"
        return self.threshold

    def predict_deviation(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Return (is_emotional_deviation_bool, mahalanobis_distance)."""
        dists = self.mahalanobis_distance(X)
        return (dists >= self.threshold), dists

    def evaluate(
        self,
        X_test_neutral: np.ndarray,
        X_test_emotional: np.ndarray,
        emotional_labels: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Evaluate neutral in-distribution fit and emotional OOD detection on held-out test set."""
        d_neu = self.mahalanobis_distance(X_test_neutral)
        d_emo = self.mahalanobis_distance(X_test_emotional)

        oc_neu = self.ocsvm_anomaly_score(X_test_neutral)
        oc_emo = self.ocsvm_anomaly_score(X_test_emotional)

        y_true = np.concatenate([np.zeros(len(d_neu), dtype=int), np.ones(len(d_emo), dtype=int)])
        scores = np.concatenate([d_neu, d_emo])
        preds = (scores >= self.threshold).astype(int)

        tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()
        tpr = float(tp / max(1, tp + fn))
        fpr = float(fp / max(1, fp + tn))
        tnr = float(tn / max(1, tn + fp))  # neutral in-distribution acceptance rate

        roc_auc = float(roc_auc_score(y_true, scores))
        pr_auc = float(average_precision_score(y_true, scores))

        oc_scores = np.concatenate([oc_neu, oc_emo])
        oc_roc_auc = float(roc_auc_score(y_true, oc_scores))
        oc_pr_auc = float(average_precision_score(y_true, oc_scores))

        fpr_curve, tpr_curve, _ = roc_curve(y_true, scores)
        prec_curve, rec_curve, _ = precision_recall_curve(y_true, scores)

        per_emotion: Dict[str, Dict[str, float]] = {}
        if emotional_labels is not None and len(emotional_labels) == len(d_emo):
            arr_lbl = np.asarray(emotional_labels)
            for emo in sorted(set(emotional_labels)):
                mask = arr_lbl == emo
                emo_d = d_emo[mask]
                per_emotion[emo] = {
                    "count": int(np.sum(mask)),
                    "mean_distance": float(np.mean(emo_d)),
                    "std_distance": float(np.std(emo_d)),
                    "ood_detection_rate": float(np.mean(emo_d >= self.threshold)),
                }

        return {
            "model_type": "NeutralSpeechBaseline (PCA + LedoitWolf Mahalanobis + OneClassSVM)",
            "is_supervised_7class_classifier": False,
            "threshold": float(self.threshold),
            "threshold_method": self.threshold_method,
            "neutral_train_stats": self.neutral_train_stats,
            "test_counts": {
                "neutral": int(len(d_neu)),
                "emotional": int(len(d_emo)),
            },
            "neutral_in_distribution": {
                "mean_distance": float(np.mean(d_neu)),
                "std_distance": float(np.std(d_neu)),
                "median_distance": float(np.median(d_neu)),
                "acceptance_rate_tnr": tnr,
                "false_positive_rate": fpr,
            },
            "emotional_ood_detection": {
                "mean_distance": float(np.mean(d_emo)),
                "std_distance": float(np.std(d_emo)),
                "median_distance": float(np.median(d_emo)),
                "true_positive_rate": tpr,
                "false_positive_rate": fpr,
                "roc_auc": roc_auc,
                "pr_auc": pr_auc,
                "ocsvm_roc_auc": oc_roc_auc,
                "ocsvm_pr_auc": oc_pr_auc,
                "confusion_matrix_tn_fp_fn_tp": [int(tn), int(fp), int(fn), int(tp)],
            },
            "per_emotion_deviation": per_emotion,
            "curves": {
                "roc_fpr": [float(v) for v in fpr_curve],
                "roc_tpr": [float(v) for v in tpr_curve],
                "pr_precision": [float(v) for v in prec_curve],
                "pr_recall": [float(v) for v in rec_curve],
                "neutral_distances": [float(v) for v in d_neu],
                "emotional_distances": [float(v) for v in d_emo],
            },
        }

    def save(self, model_dir: Path) -> Path:
        out_dir = Path(model_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / "neutral_baseline.joblib"
        joblib.dump(self, path)
        return path

    @classmethod
    def load(cls, model_path: Path) -> "NeutralSpeechBaseline":
        return joblib.load(model_path)


def extract_acoustic_descriptors(signal: np.ndarray, sr: int = AUDIO_CONFIG["target_sr"]) -> Dict[str, float]:
    """Extract interpretable acoustic descriptors (pitch, RMS, centroid, ZCR) for neutral vs emotional analysis."""
    n_fft = 1024
    hop = 256
    rms = librosa.feature.rms(y=signal, frame_length=n_fft, hop_length=hop)[0]
    centroid = librosa.feature.spectral_centroid(y=signal, sr=sr, n_fft=n_fft, hop_length=hop)[0]
    zcr = librosa.feature.zero_crossing_rate(signal, frame_length=n_fft, hop_length=hop)[0]
    f0 = librosa.yin(signal, fmin=65, fmax=400, sr=sr, frame_length=n_fft, hop_length=hop)

    min_len = min(len(f0), len(rms))
    energy_thr = max(float(np.max(rms)) * 0.10, 1e-5)
    voiced = f0[:min_len][(np.isfinite(f0[:min_len])) & (f0[:min_len] >= 65) & (f0[:min_len] <= 400) & (rms[:min_len] > energy_thr)]

    return {
        "pitch_mean_hz": float(np.mean(voiced)) if voiced.size else float("nan"),
        "pitch_std_hz": float(np.std(voiced)) if voiced.size else float("nan"),
        "rms_mean": float(np.mean(rms)),
        "rms_std": float(np.std(rms)),
        "spectral_centroid_hz": float(np.mean(centroid)),
        "zcr_mean": float(np.mean(zcr)),
    }

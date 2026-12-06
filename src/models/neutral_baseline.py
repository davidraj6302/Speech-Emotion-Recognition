"""Strict neutral-only one-class anomaly / deviation model for speech."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import joblib
import librosa
import numpy as np
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

from config.settings import AUDIO_CONFIG, RANDOM_SEED


@dataclass
class NeutralPrediction:
    """Inference output from the neutral-only anomaly detector."""

    status: str  # "Neutral-like speech" | "Deviates from neutral baseline"
    is_deviation: bool
    anomaly_score: float
    threshold: float
    method: str
    explanation: str
    secondary_scores: Dict[str, float]


class NeutralSpeechBaseline:
    """One-class anomaly detector trained EXCLUSIVELY on neutral speech recordings.

    Scientific scope:
    - Training, feature scaling, PCA projection, method selection, and threshold
      calibration use ONLY neutral-labelled speech recordings.
    - No emotional recordings are ever used during training or threshold tuning.
    - At inference, compares an utterance against the learned neutral acoustic
      distribution and reports whether it is neutral-like or deviates from neutral.
    """

    SUPPORTED_METHODS = ("mahalanobis", "ocsvm", "gaussian_nll")

    def __init__(
        self,
        method: str = "mahalanobis",
        variance_retain: float = 0.90,
        ocsvm_nu: float = 0.10,
        target_neutral_quantile: float = 0.90,
    ) -> None:
        if method not in self.SUPPORTED_METHODS:
            raise ValueError(f"Unsupported neutral method {method!r}; choose from {self.SUPPORTED_METHODS}")
        self.method = method
        self.variance_retain = float(variance_retain)
        self.ocsvm_nu = float(ocsvm_nu)
        self.target_neutral_quantile = float(target_neutral_quantile)

        self.scaler = StandardScaler()
        self.pca: Optional[PCA] = None
        self.cov_model = LedoitWolf()
        self.ocsvm = OneClassSVM(kernel="rbf", gamma="scale", nu=self.ocsvm_nu)
        self.gmm = GaussianMixture(n_components=1, covariance_type="diag", reg_covar=1e-3, random_state=RANDOM_SEED)

        self.threshold: float = 0.0
        self.threshold_method: str = "neutral_val_quantile"
        self.neutral_train_stats: Dict[str, Any] = {}
        self.method_comparison_neutral_cv: Dict[str, Any] = {}
        self.is_fitted: bool = False

    def fit(self, X_neutral_train: np.ndarray, y_labels: Optional[Sequence[str]] = None) -> "NeutralSpeechBaseline":
        """Fit scaler, PCA, and one-class detectors strictly on neutral-only training data."""
        if y_labels is not None:
            non_neutral = {str(lbl) for lbl in y_labels if str(lbl).strip().lower() not in ("neutral",)}
            if non_neutral:
                raise ValueError(
                    f"NeutralSpeechBaseline.fit received non-neutral labels: {sorted(non_neutral)}. "
                    "Only neutral recordings are allowed in training."
                )

        X = np.asarray(X_neutral_train, dtype=np.float64)
        if X.ndim != 2 or X.shape[0] < 5:
            raise ValueError(f"Need at least 5 neutral training samples, got shape {X.shape}.")

        Xs = self.scaler.fit_transform(X)
        max_components = max(2, min(X.shape[0] - 2, X.shape[1], 16))
        pca_full = PCA(n_components=min(max_components, Xs.shape[1]), random_state=RANDOM_SEED)
        Z = pca_full.fit_transform(Xs)

        cumvar = np.cumsum(pca_full.explained_variance_ratio_)
        n_keep = int(np.searchsorted(cumvar, self.variance_retain) + 1)
        n_keep = max(2, min(n_keep, Z.shape[1]))
        self.pca = PCA(n_components=n_keep, random_state=RANDOM_SEED)
        Z = self.pca.fit_transform(Xs)

        self.cov_model.fit(Z)
        self.ocsvm.fit(Z)
        self.gmm.fit(Z)

        train_scores = self.score_samples(X)
        self.threshold = float(np.quantile(train_scores, self.target_neutral_quantile))
        self.threshold_method = f"neutral_train_quantile_{self.target_neutral_quantile:.2f}"
        self.neutral_train_stats = {
            "n_neutral_train_samples": int(X.shape[0]),
            "n_features_raw": int(X.shape[1]),
            "n_pca_components": int(Z.shape[1]),
            "explained_variance_ratio": float(np.sum(self.pca.explained_variance_ratio_)),
            "train_score_mean": float(np.mean(train_scores)),
            "train_score_std": float(np.std(train_scores)),
            "train_score_p90": float(np.quantile(train_scores, 0.90)),
        }
        self.is_fitted = True
        return self

    def _transform_pca(self, X: np.ndarray) -> np.ndarray:
        if not self.is_fitted and self.pca is None:
            raise RuntimeError("NeutralSpeechBaseline is not fitted.")
        Xs = self.scaler.transform(np.asarray(X, dtype=np.float64))
        return self.pca.transform(Xs)

    def mahalanobis_distance(self, X: np.ndarray) -> np.ndarray:
        Z = self._transform_pca(X)
        return np.sqrt(np.maximum(0.0, self.cov_model.mahalanobis(Z)))

    def ocsvm_anomaly_score(self, X: np.ndarray) -> np.ndarray:
        Z = self._transform_pca(X)
        return -self.ocsvm.decision_function(Z)

    def gaussian_nll_score(self, X: np.ndarray) -> np.ndarray:
        Z = self._transform_pca(X)
        return -self.gmm.score_samples(Z)

    def score_samples(self, X: np.ndarray, method: Optional[str] = None) -> np.ndarray:
        """Compute higher-is-more-anomalous score using the selected neutral-only method."""
        m = method or self.method
        if m == "mahalanobis":
            return self.mahalanobis_distance(X)
        if m == "ocsvm":
            return self.ocsvm_anomaly_score(X)
        if m == "gaussian_nll":
            return self.gaussian_nll_score(X)
        raise ValueError(f"Unknown method: {m!r}")

    def calibrate_threshold_neutral_only(
        self,
        X_val_neutral: np.ndarray,
        y_val_labels: Optional[Sequence[str]] = None,
        quantile: Optional[float] = None,
    ) -> float:
        """Calibrate decision threshold using ONLY held-out neutral validation recordings.

        Emotional recordings must NEVER be passed to this method.
        """
        if y_val_labels is not None:
            non_neutral = {str(lbl) for lbl in y_val_labels if str(lbl).strip().lower() not in ("neutral",)}
            if non_neutral:
                raise ValueError(
                    f"Threshold calibration received non-neutral labels: {sorted(non_neutral)}. "
                    "Emotional recordings are strictly forbidden during threshold calibration."
                )

        q = float(quantile if quantile is not None else self.target_neutral_quantile)
        val_scores = self.score_samples(X_val_neutral)
        self.threshold = float(np.quantile(val_scores, q))
        self.threshold_method = f"neutral_only_val_quantile_{q:.2f}"
        return self.threshold

    def predict_deviation(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Return (is_emotional_deviation_bool, anomaly_scores)."""
        scores = self.score_samples(X)
        return (scores >= self.threshold), scores

    def predict_single(self, x_row: np.ndarray) -> NeutralPrediction:
        """Return a structured, interpretable decision for one utterance."""
        arr = np.asarray(x_row, dtype=np.float64).reshape(1, -1)
        score = float(self.score_samples(arr)[0])
        is_dev = bool(score >= self.threshold)
        status = "Deviates from neutral baseline" if is_dev else "Neutral-like speech"
        margin = score - self.threshold
        if is_dev:
            explanation = (
                f"Anomaly score ({score:.3f}) is {margin:+.3f} above the neutral-only threshold "
                f"({self.threshold:.3f}), indicating vocal characteristics that deviate from the learned neutral baseline. "
                "This detector does not classify specific emotion categories."
            )
        else:
            explanation = (
                f"Anomaly score ({score:.3f}) is below the neutral-only threshold ({self.threshold:.3f}; "
                f"margin {margin:+.3f}), consistent with the learned neutral speech distribution."
            )
        return NeutralPrediction(
            status=status,
            is_deviation=is_dev,
            anomaly_score=score,
            threshold=float(self.threshold),
            method=self.method,
            explanation=explanation,
            secondary_scores={
                "mahalanobis": float(self.mahalanobis_distance(arr)[0]),
                "ocsvm": float(self.ocsvm_anomaly_score(arr)[0]),
                "gaussian_nll": float(self.gaussian_nll_score(arr)[0]),
            },
        )

    def evaluate(
        self,
        X_test_neutral: np.ndarray,
        X_test_emotional: np.ndarray,
        emotional_labels: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Evaluate strictly on unseen neutral and unseen emotional test utterances.

        Positive class (1) = Emotional speech (anomaly relative to neutral baseline).
        Negative class (0) = Neutral speech (in-distribution).
        """
        s_neu = self.score_samples(X_test_neutral)
        s_emo = self.score_samples(X_test_emotional)

        y_true = np.concatenate([np.zeros(len(s_neu), dtype=int), np.ones(len(s_emo), dtype=int)])
        scores = np.concatenate([s_neu, s_emo])
        y_pred = (scores >= self.threshold).astype(int)

        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        tn, fp, fn, tp = cm.ravel()

        neutral_recall_tnr = float(tn / max(1, tn + fp))
        emotional_recall_tpr = float(tp / max(1, tp + fn))
        fpr = float(fp / max(1, fp + tn))
        fnr = float(fn / max(1, tp + fn))
        precision = float(precision_score(y_true, y_pred, zero_division=0))
        f1 = float(f1_score(y_true, y_pred, zero_division=0))
        bal_acc = float(balanced_accuracy_score(y_true, y_pred))
        overall_acc = float((tp + tn) / max(1, len(y_true)))

        roc_auc = float(roc_auc_score(y_true, scores))
        pr_auc = float(average_precision_score(y_true, scores))

        fpr_curve, tpr_curve, _ = roc_curve(y_true, scores)
        prec_curve, rec_curve, _ = precision_recall_curve(y_true, scores)

        # Also report all three one-class scorers at test time for transparency
        all_method_aucs: Dict[str, Dict[str, float]] = {}
        for m in self.SUPPORTED_METHODS:
            m_neu = self.score_samples(X_test_neutral, method=m)
            m_emo = self.score_samples(X_test_emotional, method=m)
            m_scores = np.concatenate([m_neu, m_emo])
            all_method_aucs[m] = {
                "roc_auc": float(roc_auc_score(y_true, m_scores)),
                "pr_auc": float(average_precision_score(y_true, m_scores)),
            }

        per_emotion: Dict[str, Dict[str, float]] = {}
        if emotional_labels is not None and len(emotional_labels) == len(s_emo):
            arr_lbl = np.asarray(emotional_labels)
            for emo in sorted(set(emotional_labels)):
                mask = arr_lbl == emo
                emo_s = s_emo[mask]
                per_emotion[emo] = {
                    "count": int(np.sum(mask)),
                    "mean_score": float(np.mean(emo_s)),
                    "std_score": float(np.std(emo_s)),
                    "deviation_detection_rate": float(np.mean(emo_s >= self.threshold)),
                }

        return {
            "model_type": f"NeutralSpeechBaseline ({self.method})",
            "selected_method": self.method,
            "is_supervised_7class_classifier": False,
            "strict_neutral_only_training": True,
            "positive_class_definition": "Emotional speech (1 = deviates from neutral baseline; 0 = neutral-like)",
            "threshold": float(self.threshold),
            "threshold_method": self.threshold_method,
            "neutral_train_stats": self.neutral_train_stats,
            "neutral_only_cv_comparison": self.method_comparison_neutral_cv,
            "test_counts": {
                "neutral": int(len(s_neu)),
                "emotional": int(len(s_emo)),
            },
            "metrics": {
                "neutral_detection_recall": neutral_recall_tnr,
                "specificity": neutral_recall_tnr,
                "emotional_anomaly_detection_recall": emotional_recall_tpr,
                "precision": precision,
                "f1_score": f1,
                "balanced_accuracy": bal_acc,
                "overall_accuracy": overall_acc,
                "roc_auc": roc_auc,
                "pr_auc": pr_auc,
                "false_positive_rate": fpr,
                "false_negative_rate": fnr,
                "confusion_matrix": cm.tolist(),
                "confusion_matrix_labels": ["Neutral (0)", "Emotional Anomaly (1)"],
            },
            "all_methods_test_auc_reference": all_method_aucs,
            "neutral_in_distribution": {
                "mean_score": float(np.mean(s_neu)),
                "std_score": float(np.std(s_neu)),
                "median_score": float(np.median(s_neu)),
                "acceptance_rate_tnr": neutral_recall_tnr,
                "false_positive_rate": fpr,
            },
            "emotional_ood_detection": {
                "mean_score": float(np.mean(s_emo)),
                "std_score": float(np.std(s_emo)),
                "median_score": float(np.median(s_emo)),
                "true_positive_rate": emotional_recall_tpr,
                "false_positive_rate": fpr,
                "roc_auc": roc_auc,
                "pr_auc": pr_auc,
            },
            "per_emotion_deviation": per_emotion,
            "curves": {
                "roc_fpr": [float(v) for v in fpr_curve],
                "roc_tpr": [float(v) for v in tpr_curve],
                "pr_precision": [float(v) for v in prec_curve],
                "pr_recall": [float(v) for v in rec_curve],
                "neutral_scores": [float(v) for v in s_neu],
                "emotional_scores": [float(v) for v in s_emo],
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


def select_neutral_method_by_neutral_only_loso(
    X_neutral: np.ndarray,
    speakers: Sequence[str],
    quantile: float = 0.90,
) -> Tuple[str, Dict[str, Any]]:
    """Compare one-class methods using ONLY neutral recordings (Leave-One-Speaker-Out CV).

    Never touches emotional recordings. Evaluates each method's ability to generalize
    across unseen neutral speakers: measures out-of-fold neutral acceptance rate when
    thresholds are set at the training-fold quantile and relative score dispersion (IQR/median).
    """
    X = np.asarray(X_neutral, dtype=np.float64)
    spk_arr = np.asarray(list(speakers))
    unique_spks = sorted(set(spk_arr))

    summary: Dict[str, Any] = {}
    for method in NeutralSpeechBaseline.SUPPORTED_METHODS:
        oof_accepted = []
        oof_scores = []
        for val_spk in unique_spks:
            tr_mask = spk_arr != val_spk
            va_mask = spk_arr == val_spk
            detector = NeutralSpeechBaseline(method=method, target_neutral_quantile=quantile)
            detector.fit(X[tr_mask])
            tr_scores = detector.score_samples(X[tr_mask])
            thr = float(np.quantile(tr_scores, quantile))
            va_scores = detector.score_samples(X[va_mask])
            oof_scores.extend(va_scores.tolist())
            oof_accepted.extend((va_scores < thr).tolist())

        arr_scores = np.asarray(oof_scores, dtype=np.float64)
        med = float(np.median(arr_scores))
        iqr = float(np.percentile(arr_scores, 75) - np.percentile(arr_scores, 25))
        acceptance = float(np.mean(oof_accepted))
        # Prefer method whose OOF neutral acceptance is close to target (quantile) with tight dispersion
        dispersion = float(iqr / max(abs(med), 1e-6))
        summary[method] = {
            "oof_neutral_acceptance_at_train_q90": acceptance,
            "target_acceptance": quantile,
            "acceptance_gap": float(abs(acceptance - quantile)),
            "oof_relative_dispersion_iqr_over_med": dispersion,
        }

    # Select method with smallest calibration gap to target quantile (tie-break by lowest dispersion)
    best_method = min(
        summary.keys(),
        key=lambda m: (summary[m]["acceptance_gap"], summary[m]["oof_relative_dispersion_iqr_over_med"]),
    )
    return best_method, summary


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
    voiced = f0[:min_len][
        np.isfinite(f0[:min_len])
        & (f0[:min_len] >= 65)
        & (f0[:min_len] <= 400)
        & (rms[:min_len] > energy_thr)
    ]

    return {
        "pitch_mean_hz": float(np.mean(voiced)) if voiced.size else float("nan"),
        "pitch_std_hz": float(np.std(voiced)) if voiced.size else float("nan"),
        "rms_mean": float(np.mean(rms)),
        "rms_std": float(np.std(rms)),
        "spectral_centroid_hz": float(np.mean(centroid)),
        "zcr_mean": float(np.mean(zcr)),
    }

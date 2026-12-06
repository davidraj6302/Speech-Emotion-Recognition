"""CLI command: python -m src.training.train_neutral

Trains the NeutralSpeechBaseline STRICTLY on neutral speech recordings.
Emotional recordings are NEVER used for training, normalization, threshold calibration,
hyperparameter tuning, or model selection; they appear ONLY in independent testing.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from config.settings import (
    CUSTOM_AUDIO_CSV,
    FIGURES_DIR,
    METRICS_DIR,
    NEW_MODELS_DIR,
    ensure_project_dirs,
)
from src.audio.preprocessing import preprocess_audio
from src.datasets.manager import load_custom_english_records, load_neutral_dataset
from src.evaluation.confusion_matrix import plot_confusion_matrix
from src.features.mfcc_extractor import (
    FEATURE_CONFIG_MFCC_39,
    extract_mfcc_39,
    extract_pooled_mfcc_39,
    save_feature_metadata,
)
from src.models.neutral_baseline import (
    NeutralSpeechBaseline,
    extract_acoustic_descriptors,
    select_neutral_method_by_neutral_only_loso,
)


def _extract_group(records):
    X_pooled = []
    acoustics = []
    mfcc_means = []
    delta_mags = []
    labels = []
    speakers = []
    for rec in records:
        proc = preprocess_audio(audio_path=rec.filepath)
        frames39 = extract_mfcc_39(audio=proc)
        pooled = extract_pooled_mfcc_39(audio=proc)
        desc = extract_acoustic_descriptors(proc.signal, proc.sample_rate)

        X_pooled.append(pooled)
        acoustics.append(desc)
        mfcc_means.append(np.mean(frames39[:, :13], axis=0))
        delta_mags.append(float(np.mean(np.abs(frames39[:, 13:26]))))
        labels.append(rec.emotion)
        speakers.append(rec.speaker_id)

    return np.vstack(X_pooled), acoustics, np.vstack(mfcc_means), np.asarray(delta_mags), labels, speakers


def _summarize_acoustics(acoustics: List[Dict[str, float]], mfcc_means: np.ndarray, delta_mags: np.ndarray) -> Dict[str, Any]:
    def _finite_mean(key):
        vals = [d[key] for d in acoustics if np.isfinite(d[key])]
        return float(np.mean(vals)) if vals else None

    def _finite_std(key):
        vals = [d[key] for d in acoustics if np.isfinite(d[key])]
        return float(np.std(vals)) if vals else None

    return {
        "count": len(acoustics),
        "pitch_mean_hz": _finite_mean("pitch_mean_hz"),
        "pitch_std_across_utterances_hz": _finite_std("pitch_mean_hz"),
        "rms_mean": _finite_mean("rms_mean"),
        "spectral_centroid_hz": _finite_mean("spectral_centroid_hz"),
        "zcr_mean": _finite_mean("zcr_mean"),
        "mean_abs_delta_mfcc": float(np.mean(delta_mags)),
        "mfcc_0_to_12_mean": [float(v) for v in np.mean(mfcc_means, axis=0)],
        "mfcc_0_to_12_std": [float(v) for v in np.std(mfcc_means, axis=0)],
    }


def _plot_neutral_analysis(metrics: Dict[str, Any], out_path: Path) -> None:
    curves = metrics["curves"]
    s_neu = np.asarray(curves["neutral_scores"])
    s_emo = np.asarray(curves["emotional_scores"])

    fig, axes = plt.subplots(2, 2, figsize=(13, 10))

    # 1. Anomaly score distribution
    ax = axes[0, 0]
    lo = min(float(np.min(s_neu)), float(np.min(s_emo)))
    hi = max(float(np.max(s_neu)), float(np.max(s_emo)))
    bins = np.linspace(lo - 0.1, hi + 0.1, 25)
    ax.hist(s_neu, bins=bins, alpha=0.65, label=f"Unseen Neutral (n={len(s_neu)})", color="#2b8cbe", density=True)
    ax.hist(s_emo, bins=bins, alpha=0.55, label=f"Unseen Emotional (n={len(s_emo)})", color="#e34a33", density=True)
    ax.axvline(metrics["threshold"], color="black", linestyle="--", linewidth=1.5, label=f"Neutral-Only Thr={metrics['threshold']:.2f}")
    ax.set_title(f"Neutral Anomaly Score ({metrics['selected_method']})")
    ax.set_xlabel("Anomaly Score (higher = further from neutral)")
    ax.set_ylabel("Density")
    ax.legend()

    # 2. ROC Curve
    ax = axes[0, 1]
    ax.plot(curves["roc_fpr"], curves["roc_tpr"], color="#1b9e77", lw=2, label=f"ROC-AUC = {metrics['metrics']['roc_auc']:.3f}")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5)
    ax.set_title("Independent Test ROC Curve (Positive = Emotional)")
    ax.set_xlabel("False Positive Rate (Neutral flagged)")
    ax.set_ylabel("True Positive Rate (Emotional detected)")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.25)

    # 3. Per-emotion mean score
    ax = axes[1, 0]
    per_emo = metrics["per_emotion_deviation"]
    emo_names = ["Neutral"] + sorted(per_emo.keys())
    emo_means = [metrics["neutral_in_distribution"]["mean_score"]] + [per_emo[k]["mean_score"] for k in sorted(per_emo.keys())]
    colors = ["#2b8cbe"] + ["#e34a33"] * len(per_emo)
    ax.bar(emo_names, emo_means, color=colors, alpha=0.85)
    ax.axhline(metrics["threshold"], color="black", linestyle="--", lw=1.2)
    ax.set_title("Mean Anomaly Score by Emotion Class (Held-Out Test)")
    ax.set_ylabel("Mean Anomaly Score")
    ax.tick_params(axis="x", rotation=25)

    # 4. Acoustic comparison (MFCC 1-12 means)
    ax = axes[1, 1]
    ac_neu = metrics["acoustic_comparison"]["neutral"]
    ac_emo = metrics["acoustic_comparison"]["emotional"]
    idx = np.arange(1, 13)
    ax.plot(idx, ac_neu["mfcc_0_to_12_mean"][1:], marker="o", label="Neutral MFCC 1..12", color="#2b8cbe")
    ax.plot(idx, ac_emo["mfcc_0_to_12_mean"][1:], marker="s", label="Emotional MFCC 1..12", color="#e34a33")
    ax.set_title("Mean MFCC 1..12 Profile: Neutral vs Emotional (Test)")
    ax.set_xlabel("MFCC Coefficient Index")
    ax.set_ylabel("Mean Value")
    ax.legend()
    ax.grid(alpha=0.25)

    fig.suptitle("Strict Neutral-Only Baseline & Independent Emotional Test Analysis", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def main() -> int:
    ensure_project_dirs()
    print("Training STRICT Neutral-Only Speech Baseline (ZERO emotional data in training/validation)...")

    neutral_records, emotional_records = load_neutral_dataset()
    neu_train = [r for r in neutral_records if r.split == "train"]
    neu_val = [r for r in neutral_records if r.split == "val"]
    neu_test = [r for r in neutral_records if r.split == "test"]
    emo_test = [r for r in emotional_records if r.split == "test"]

    # Double-check zero non-neutral samples in training/validation
    assert all(r.emotion == "Neutral" for r in neu_train), "Non-neutral found in neu_train!"
    assert all(r.emotion == "Neutral" for r in neu_val), "Non-neutral found in neu_val!"

    print(f"Neutral ONLY -> train={len(neu_train)} (5 speakers), val={len(neu_val)} (1 speaker), test={len(neu_test)} (4 speakers)")
    print(f"Independent Emotional Test -> {len(emo_test)} (4 unseen speakers; NOT used in training/validation)")

    X_neu_tr, _, _, _, y_neu_tr, spk_neu_tr = _extract_group(neu_train)
    X_neu_val, _, _, _, y_neu_val, spk_neu_val = _extract_group(neu_val)
    X_neu_te, ac_neu_te, mfcc_neu_te, delta_neu_te, _, _ = _extract_group(neu_test)
    X_emo_te, ac_emo_te, mfcc_emo_te, delta_emo_te, emo_te_labels, _ = _extract_group(emo_test)

    # Neutral-only Leave-One-Speaker-Out CV across the 6 neutral train+val speakers (52 clips)
    X_neu_dev = np.vstack([X_neu_tr, X_neu_val])
    spk_neu_dev = list(spk_neu_tr) + list(spk_neu_val)
    target_quantile = 0.85  # Neutral-only quantile target (85% unseen-neutral acceptance)
    best_method, cv_summary = select_neutral_method_by_neutral_only_loso(
        X_neu_dev, spk_neu_dev, quantile=target_quantile
    )
    print(f"Neutral-only LOSO selected method: {best_method}")
    print("Neutral-only LOSO CV summary:", json.dumps(cv_summary, indent=2))

    # Fit strictly on neu_train (43 clips) and calibrate threshold strictly on neu_val (9 clips)
    model = NeutralSpeechBaseline(
        method=best_method,
        variance_retain=0.90,
        ocsvm_nu=0.10,
        target_neutral_quantile=target_quantile,
    )
    model.method_comparison_neutral_cv = cv_summary
    model.fit(X_neu_tr, y_labels=y_neu_tr)
    model.calibrate_threshold_neutral_only(X_neu_val, y_val_labels=y_neu_val, quantile=target_quantile)

    # Evaluate independently on unseen test neutral (27) + unseen test emotional (204)
    metrics = model.evaluate(X_neu_te, X_emo_te, emotional_labels=emo_te_labels)
    metrics["neutral_validation_count"] = int(len(neu_val))
    metrics["acoustic_comparison"] = {
        "neutral": _summarize_acoustics(ac_neu_te, mfcc_neu_te, delta_neu_te),
        "emotional": _summarize_acoustics(ac_emo_te, mfcc_emo_te, delta_emo_te),
    }

    # Also test against custom English emotional recordings (15 clips) if available
    if CUSTOM_AUDIO_CSV.is_file():
        eng_recs = load_custom_english_records(CUSTOM_AUDIO_CSV)
        X_eng_te, _, _, _, eng_labels, _ = _extract_group(eng_recs)
        eng_eval = model.evaluate(X_neu_te, X_eng_te, emotional_labels=eng_labels)
        metrics["auxiliary_custom_english_test"] = {
            "note": "Evaluates 27 unseen German EmoDB neutral clips vs 15 custom English emotional clips (cross-language domain shift applies).",
            "test_counts": eng_eval["test_counts"],
            "metrics": eng_eval["metrics"],
            "per_emotion_deviation": eng_eval["per_emotion_deviation"],
        }

    metrics["limitations"] = [
        "Trained exclusively on 43 neutral EmoDB recordings (5 German speakers); threshold calibrated strictly on 9 held-out neutral validation utterances (speaker 13).",
        "Zero emotional recordings were used for scaling, PCA, method selection, or threshold calibration.",
        "Detects deviation from neutral vocal acoustics only; cannot distinguish specific emotional categories (e.g., Angry vs Happy).",
        "Low-arousal emotional states (Boredom, Disgust) share acoustic similarities with neutral speech, limiting recall without emotional training data.",
    ]

    model_dir = NEW_MODELS_DIR / "neutral_baseline"
    model.save(model_dir)
    save_feature_metadata(model_dir / "feature_metadata.json", FEATURE_CONFIG_MFCC_39)

    metrics_path = METRICS_DIR / "neutral_baseline_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    fig_path = FIGURES_DIR / "neutral_baseline_analysis.png"
    _plot_neutral_analysis(metrics, fig_path)

    cm = np.asarray(metrics["metrics"]["confusion_matrix"])
    plot_confusion_matrix(
        cm,
        labels=["Neutral-Like", "Emotional Anomaly"],
        title="Neutral-Only Baseline — Independent Test Confusion Matrix (n=231)",
        out_path=FIGURES_DIR / "confusion_neutral_baseline.png",
    )

    m = metrics["metrics"]
    print(
        f"\nStrict Neutral-Only Baseline Results (Independent Test: 27 Neutral, 204 Emotional):\n"
        f"  Method={best_method} | Threshold={metrics['threshold']:.4f} ({metrics['threshold_method']})\n"
        f"  Neutral Recall (Specificity)={m['neutral_detection_recall']:.4f} | Emotional Recall (TPR)={m['emotional_anomaly_detection_recall']:.4f}\n"
        f"  Precision={m['precision']:.4f} | F1={m['f1_score']:.4f} | Balanced Acc={m['balanced_accuracy']:.4f}\n"
        f"  ROC-AUC={m['roc_auc']:.4f} | PR-AUC={m['pr_auc']:.4f} | FPR={m['false_positive_rate']:.4f} | FNR={m['false_negative_rate']:.4f}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

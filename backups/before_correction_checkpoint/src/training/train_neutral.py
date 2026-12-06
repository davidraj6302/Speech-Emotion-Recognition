"""CLI command: python -m src.training.train_neutral"""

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
    FIGURES_DIR,
    METRICS_DIR,
    NEW_MODELS_DIR,
    ensure_project_dirs,
)
from src.audio.preprocessing import preprocess_audio
from src.datasets.manager import load_neutral_dataset
from src.features.mfcc_extractor import (
    FEATURE_CONFIG_MFCC_39,
    extract_mfcc_39,
    extract_pooled_mfcc_39,
    save_feature_metadata,
)
from src.models.neutral_baseline import NeutralSpeechBaseline, extract_acoustic_descriptors


def _extract_group(records):
    X_pooled = []
    acoustics = []
    mfcc_means = []
    delta_mags = []
    labels = []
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

    return np.vstack(X_pooled), acoustics, np.vstack(mfcc_means), np.asarray(delta_mags), labels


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
    d_neu = np.asarray(curves["neutral_distances"])
    d_emo = np.asarray(curves["emotional_distances"])

    fig, axes = plt.subplots(2, 2, figsize=(13, 10))

    # 1. Distance distribution
    ax = axes[0, 0]
    bins = np.linspace(0, max(float(np.max(d_emo)), float(np.max(d_neu))) * 1.05, 25)
    ax.hist(d_neu, bins=bins, alpha=0.65, label=f"Neutral (n={len(d_neu)})", color="#2b8cbe", density=True)
    ax.hist(d_emo, bins=bins, alpha=0.55, label=f"Emotional (n={len(d_emo)})", color="#e34a33", density=True)
    ax.axvline(metrics["threshold"], color="black", linestyle="--", linewidth=1.5, label=f"Threshold={metrics['threshold']:.2f}")
    ax.set_title("Mahalanobis Distance from Neutral Reference")
    ax.set_xlabel("Distance")
    ax.set_ylabel("Density")
    ax.legend()

    # 2. ROC Curve
    ax = axes[0, 1]
    ax.plot(curves["roc_fpr"], curves["roc_tpr"], color="#1b9e77", lw=2, label=f"Mahalanobis ROC-AUC = {metrics['emotional_ood_detection']['roc_auc']:.3f}")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5)
    ax.set_title("Emotional vs Neutral ROC Curve (Held-out Test)")
    ax.set_xlabel("False Positive Rate (Neutral flagged)")
    ax.set_ylabel("True Positive Rate (Emotional detected)")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.25)

    # 3. Per-emotion mean distance
    ax = axes[1, 0]
    per_emo = metrics["per_emotion_deviation"]
    emo_names = ["Neutral"] + sorted(per_emo.keys())
    emo_means = [metrics["neutral_in_distribution"]["mean_distance"]] + [per_emo[k]["mean_distance"] for k in sorted(per_emo.keys())]
    colors = ["#2b8cbe"] + ["#e34a33"] * len(per_emo)
    ax.bar(emo_names, emo_means, color=colors, alpha=0.85)
    ax.axhline(metrics["threshold"], color="black", linestyle="--", lw=1.2)
    ax.set_title("Mean Acoustic Deviation by Emotion Class")
    ax.set_ylabel("Mean Mahalanobis Distance")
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

    fig.suptitle("Neutral Speech Baseline & Deviation Analysis", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def main() -> int:
    ensure_project_dirs()
    print("Training Neutral-Only Speech Baseline...")

    neutral_records, emotional_records = load_neutral_dataset()
    neu_train = [r for r in neutral_records if r.split == "train"]
    neu_val = [r for r in neutral_records if r.split == "val"]
    neu_test = [r for r in neutral_records if r.split == "test"]

    emo_val = [r for r in emotional_records if r.split == "val"]
    emo_test = [r for r in emotional_records if r.split == "test"]

    print(f"Neutral counts -> train={len(neu_train)}, val={len(neu_val)}, test={len(neu_test)}")
    print(f"Emotional counts -> val={len(emo_val)}, test={len(emo_test)}")

    X_neu_tr, _, _, _, _ = _extract_group(neu_train)
    X_neu_val, _, _, _, _ = _extract_group(neu_val)
    X_emo_val, _, _, _, _ = _extract_group(emo_val)
    X_neu_te, ac_neu_te, mfcc_neu_te, delta_neu_te, _ = _extract_group(neu_test)
    X_emo_te, ac_emo_te, mfcc_emo_te, delta_emo_te, emo_te_labels = _extract_group(emo_test)

    model = NeutralSpeechBaseline(variance_retain=0.90, ocsvm_nu=0.10)
    model.fit(X_neu_tr)
    model.calibrate_threshold(X_neu_val, X_emo_val)

    metrics = model.evaluate(X_neu_te, X_emo_te, emotional_labels=emo_te_labels)
    metrics["acoustic_comparison"] = {
        "neutral": _summarize_acoustics(ac_neu_te, mfcc_neu_te, delta_neu_te),
        "emotional": _summarize_acoustics(ac_emo_te, mfcc_emo_te, delta_emo_te),
    }
    metrics["limitations"] = [
        "Trained exclusively on neutral speech from EmoDB (43 train utterances across 5 German speakers).",
        "Cannot classify among multiple emotion categories; detects acoustic deviation from neutral speech only.",
        "Low-arousal emotions such as Boredom or Sadness overlap acoustically with Neutral speech more than Anger or Happiness.",
    ]

    model_dir = NEW_MODELS_DIR / "neutral_baseline"
    model.save(model_dir)
    save_feature_metadata(model_dir / "feature_metadata.json", FEATURE_CONFIG_MFCC_39)

    metrics_path = METRICS_DIR / "neutral_baseline_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    fig_path = FIGURES_DIR / "neutral_baseline_analysis.png"
    _plot_neutral_analysis(metrics, fig_path)

    print(
        f"Neutral baseline complete | Test ROC-AUC={metrics['emotional_ood_detection']['roc_auc']:.4f} | "
        f"PR-AUC={metrics['emotional_ood_detection']['pr_auc']:.4f} | "
        f"TPR={metrics['emotional_ood_detection']['true_positive_rate']:.4f} | "
        f"FPR={metrics['emotional_ood_detection']['false_positive_rate']:.4f}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

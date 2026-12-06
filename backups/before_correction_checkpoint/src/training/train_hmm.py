"""CLI command: python -m src.training.train_hmm"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Dict, List

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, precision_recall_fscore_support

from config.settings import METRICS_DIR, NEW_MODELS_DIR, RANDOM_SEED, ensure_project_dirs
from src.audio.preprocessing import preprocess_audio
from src.datasets.manager import load_emodb_records
from src.features.mfcc_extractor import (
    FEATURE_CONFIG_MFCC_39,
    extract_mfcc_39,
    save_feature_metadata,
)
from src.models.hmm_model import EmotionGaussianHMM


def _extract_sequences(records):
    seqs, labels, speakers = [], [], []
    for rec in records:
        proc = preprocess_audio(audio_path=rec.filepath)
        seq = extract_mfcc_39(audio=proc)
        seqs.append(seq)
        labels.append(rec.emotion)
        speakers.append(rec.speaker_id)
    return seqs, np.asarray(labels), np.asarray(speakers)


def main() -> int:
    parser = argparse.ArgumentParser(description="Train and validate Gaussian HMM SER model.")
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args()

    ensure_project_dirs()
    model_dir = NEW_MODELS_DIR / "hmm_mfcc_39"
    model_path = model_dir / "hmm_model.joblib"
    meta_path = model_dir / "metadata.json"

    if args.skip_existing and model_path.is_file() and meta_path.is_file():
        print("[SKIP] hmm_mfcc_39 already exists.")
        return 0

    print("Loading EmoDB speaker-disjoint train / val / test splits for HMM...")
    records = load_emodb_records()
    train_recs = [r for r in records if r.split == "train"]
    val_recs = [r for r in records if r.split == "val"]
    test_recs = [r for r in records if r.split == "test"]

    seqs_tr, y_tr, _ = _extract_sequences(train_recs)
    seqs_val, y_val, _ = _extract_sequences(val_recs)
    seqs_te, y_te, _ = _extract_sequences(test_recs)

    print(f"Sequences -> train={len(seqs_tr)}, val={len(seqs_val)}, test={len(seqs_te)}")

    candidate_states = [2, 3, 4, 5, 6, 8]
    val_history: List[Dict[str, float]] = []
    best_model = None
    best_val_f1 = -1.0

    for n_states in candidate_states:
        print(f"  Fitting class-conditional GaussianHMM with n_states={n_states}...")
        hmm_clf = EmotionGaussianHMM(
            n_states=n_states,
            covariance_type="diag",
            n_iter=60,
            min_covar=1e-3,
            random_state=RANDOM_SEED,
        )
        hmm_clf.fit(seqs_tr, y_tr)
        val_pred = hmm_clf.predict(seqs_val)
        val_acc = float(accuracy_score(y_val, val_pred))
        _, _, val_f1, _ = precision_recall_fscore_support(y_val, val_pred, average="macro", zero_division=0)
        val_history.append({
            "n_states": n_states,
            "val_accuracy": val_acc,
            "val_macro_f1": float(val_f1),
        })
        print(f"    n_states={n_states} -> Val Acc={val_acc:.4f}, Val Macro F1={val_f1:.4f}")
        if float(val_f1) > best_val_f1:
            best_val_f1 = float(val_f1)
            best_model = hmm_clf

    assert best_model is not None
    best_temp = best_model.calibrate_temperature(seqs_val, y_val)
    print(f"\nSelected HMM n_states={best_model.n_states} (Val Macro F1={best_val_f1:.4f}, Temp={best_temp:.3f})")

    # Evaluate on held-out test set
    test_pred = best_model.predict(seqs_te)
    test_acc = float(accuracy_score(y_te, test_pred))
    p_mac, r_mac, f1_mac, _ = precision_recall_fscore_support(y_te, test_pred, average="macro", zero_division=0)
    p_wt, r_wt, f1_wt, _ = precision_recall_fscore_support(y_te, test_pred, average="weighted", zero_division=0)

    print(f"HMM Held-Out Test -> Accuracy={test_acc:.4f}, Macro F1={f1_mac:.4f}")
    print(classification_report(y_te, test_pred, zero_division=0))

    model_dir.mkdir(parents=True, exist_ok=True)
    best_model.save(model_dir)
    save_feature_metadata(model_dir / "feature_metadata.json", FEATURE_CONFIG_MFCC_39)

    meta = {
        "model_key": "hmm_mfcc_39",
        "display_name": "Gaussian HMM (39-dim MFCC Sequences)",
        "model_family": "hmm_sequence",
        "dataset": "emodb",
        "language": "deu",
        "feature_config": FEATURE_CONFIG_MFCC_39,
        "frame_dim": 39,
        "classes": best_model.classes_,
        "train_samples": int(len(seqs_tr)),
        "val_samples": int(len(seqs_val)),
        "test_samples": int(len(seqs_te)),
        "speaker_disjoint": True,
        "selected_n_states": int(best_model.n_states),
        "covariance_type": best_model.covariance_type,
        "calibrated_temperature": float(best_temp),
        "validation_search": val_history,
        "transition_matrices": best_model.get_transition_summary(),
        "test_metrics": {
            "accuracy": test_acc,
            "macro_precision": float(p_mac),
            "macro_recall": float(r_mac),
            "macro_f1": float(f1_mac),
            "weighted_precision": float(p_wt),
            "weighted_recall": float(r_wt),
            "weighted_f1": float(f1_wt),
        },
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    (METRICS_DIR / "hmm_metrics.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())

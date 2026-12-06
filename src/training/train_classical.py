"""CLI command: python -m src.training.train_classical"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, precision_recall_fscore_support

from config.settings import METRICS_DIR, NEW_MODELS_DIR, ensure_project_dirs
from src.audio.preprocessing import preprocess_audio
from src.datasets.manager import SampleRecord, load_emodb_records
from src.features.mfcc_extractor import (
    FEATURE_CONFIG_MFCC_39,
    FEATURE_CONFIG_STATIC_13,
    extract_pooled_mfcc_39,
    extract_pooled_static_13,
    save_feature_metadata,
)
from src.models.random_forest_model import train_random_forest_classifier
from src.models.svm_model import train_svm_classifier


def _extract_feature_sets(records: List[SampleRecord]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    X13, X39, y, speakers = [], [], [], []
    for rec in records:
        proc = preprocess_audio(audio_path=rec.filepath)
        X13.append(extract_pooled_static_13(audio=proc))
        X39.append(extract_pooled_mfcc_39(audio=proc))
        y.append(rec.emotion)
        speakers.append(rec.speaker_id)
    return np.vstack(X13), np.vstack(X39), np.asarray(y), np.asarray(speakers)


def main() -> int:
    parser = argparse.ArgumentParser(description="Train static-13 and 39-dim MFCC SVM & Random Forest models.")
    parser.add_argument("--skip-existing", action="store_true", help="Skip models whose artifacts already exist.")
    args = parser.parse_args()

    ensure_project_dirs()
    print("Loading Berlin EmoDB records for classical ML training...")
    records = load_emodb_records()

    # Use train + val speakers (all 6 official EmoDB train speakers = 304) for GroupKFold tuning;
    # keep official test speakers (4 speakers = 231) strictly held-out.
    train_records = [r for r in records if r.split in ("train", "val")]
    test_records = [r for r in records if r.split == "test"]

    print(f"Extracting static-13 and 39-dim MFCC features for {len(train_records)} train and {len(test_records)} test clips...")
    X13_tr, X39_tr, y_tr, groups_tr = _extract_feature_sets(train_records)
    X13_te, X39_te, y_te, _ = _extract_feature_sets(test_records)

    experiments = [
        ("svm_static_13", "SVM (Static 13 MFCC)", FEATURE_CONFIG_STATIC_13, train_svm_classifier, X13_tr, X13_te),
        ("rf_static_13", "Random Forest (Static 13 MFCC)", FEATURE_CONFIG_STATIC_13, train_random_forest_classifier, X13_tr, X13_te),
        ("svm_mfcc_39", "SVM (39-dim MFCC)", FEATURE_CONFIG_MFCC_39, train_svm_classifier, X39_tr, X39_te),
        ("rf_mfcc_39", "Random Forest (39-dim MFCC)", FEATURE_CONFIG_MFCC_39, train_random_forest_classifier, X39_tr, X39_te),
    ]

    summary_metrics: Dict[str, dict] = {}
    for model_key, display_name, feat_cfg, trainer_fn, X_tr, X_te in experiments:
        model_dir = NEW_MODELS_DIR / model_key
        model_path = model_dir / "model.joblib"
        meta_path = model_dir / "metadata.json"

        if args.skip_existing and model_path.is_file() and meta_path.is_file():
            print(f"[SKIP] {model_key} already exists.")
            summary_metrics[model_key] = json.loads(meta_path.read_text(encoding="utf-8"))
            continue

        model_dir.mkdir(parents=True, exist_ok=True)
        print(f"\nTraining {display_name} ({X_tr.shape[1]} pooled features)...")
        fitted_pipe, label_encoder, cv_summary = trainer_fn(X_tr, y_tr, groups_tr)

        y_te_enc = label_encoder.transform(y_te)
        y_pred_enc = fitted_pipe.predict(X_te)
        y_pred = label_encoder.inverse_transform(y_pred_enc)

        acc = float(accuracy_score(y_te, y_pred))
        p_mac, r_mac, f1_mac, _ = precision_recall_fscore_support(y_te, y_pred, average="macro", zero_division=0)
        p_wt, r_wt, f1_wt, _ = precision_recall_fscore_support(y_te, y_pred, average="weighted", zero_division=0)

        joblib.dump(fitted_pipe, model_path)
        joblib.dump(label_encoder, model_dir / "label_encoder.joblib")
        save_feature_metadata(model_dir / "feature_metadata.json", feat_cfg)

        meta = {
            "model_key": model_key,
            "display_name": display_name,
            "model_family": "classical_ml",
            "dataset": "emodb",
            "language": "deu",
            "feature_config": feat_cfg,
            "input_dim": int(X_tr.shape[1]),
            "classes": label_encoder.classes_.tolist(),
            "train_samples": int(len(y_tr)),
            "test_samples": int(len(y_te)),
            "speaker_disjoint": True,
            "cv_protocol": "5-fold GroupKFold over 6 EmoDB training speakers",
            "cv_best_macro_f1": cv_summary["best_cv_macro_f1"],
            "best_params": cv_summary["best_params"],
            "cv_results": cv_summary["cv_results"],
            "test_metrics": {
                "accuracy": acc,
                "macro_precision": float(p_mac),
                "macro_recall": float(r_mac),
                "macro_f1": float(f1_mac),
                "weighted_precision": float(p_wt),
                "weighted_recall": float(r_wt),
                "weighted_f1": float(f1_wt),
            },
        }
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        summary_metrics[model_key] = meta

        print(f"  CV Macro F1: {cv_summary['best_cv_macro_f1']:.4f} | Best Params: {cv_summary['best_params']}")
        print(f"  Test Accuracy: {acc:.4f} | Test Macro F1: {f1_mac:.4f}")
        print(classification_report(y_te, y_pred, zero_division=0))

    (METRICS_DIR / "classical_models_summary.json").write_text(
        json.dumps(summary_metrics, indent=2), encoding="utf-8"
    )
    print("\nClassical ML training complete.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

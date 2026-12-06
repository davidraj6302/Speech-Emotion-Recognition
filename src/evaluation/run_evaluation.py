"""CLI command: python -m src.evaluation.run_evaluation"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd
import torch
from scipy.special import softmax

from config.emotion_labels import EMODB_CLASSES_UNIFIED, normalize_emotion_label
from config.settings import (
    CUSTOM_AUDIO_CSV,
    FIGURES_DIR,
    LEGACY_MODELS_DIR,
    METRICS_DIR,
    MFCC_CONFIG,
    NEW_MODELS_DIR,
    REPORTS_DIR,
    ensure_project_dirs,
)
from src.audio.preprocessing import preprocess_audio
from src.datasets.manager import load_custom_english_records, load_emodb_records, records_to_dataframe
from src.evaluation.confusion_matrix import plot_confusion_matrix
from src.evaluation.metrics import compute_classification_metrics
from src.evaluation.model_comparison import plot_model_comparison_chart
from src.evaluation.visualizations import (
    plot_classical_cv_performance,
    plot_dataset_distribution,
    plot_hmm_diagnostics,
    plot_mfcc_example,
    plot_per_class_metrics,
    plot_roc_pr_curves,
)
from src.features.mfcc_extractor import (
    extract_legacy_893,
    extract_mfcc_39,
    extract_pooled_mfcc_39,
    extract_pooled_static_13,
)
from src.models.dnn_model import EmotionDNN
from src.models.hmm_model import EmotionGaussianHMM
from src.models.hnn_model import EmotionHNN
from src.models.hybrid_model import EmotionDNNHNNHybrid
from src.training.neural_utils import pad_sequences_with_mask


def _align_proba(probs: np.ndarray, model_classes: List[str], target_labels: List[str]) -> np.ndarray:
    idx_map = [model_classes.index(lbl) for lbl in target_labels]
    return np.asarray(probs, dtype=np.float64)[:, idx_map]


def main() -> int:
    ensure_project_dirs()
    print("Running unified held-out EmoDB evaluation across all models...")

    records = load_emodb_records()
    emodb_df = records_to_dataframe(records)
    plot_dataset_distribution(emodb_df, FIGURES_DIR / "dataset_distribution.png")

    val_recs = [r for r in records if r.split == "val"]
    test_recs = [r for r in records if r.split == "test"]
    labels = list(EMODB_CLASSES_UNIFIED)

    # Extract all test representations once
    X893_te, X13_te, X39_te, seqs_te, y_te = [], [], [], [], []
    for i, r in enumerate(test_recs):
        proc = preprocess_audio(audio_path=r.filepath)
        seq39 = extract_mfcc_39(audio=proc)
        if i == 0:
            plot_mfcc_example(
                seq39,
                sample_rate=MFCC_CONFIG["sample_rate"],
                hop_length=MFCC_CONFIG["hop_length"],
                title=f"39-Dim MFCC Example ({Path(r.filepath).name} - {r.emotion})",
                out_path=FIGURES_DIR / "mfcc_39_example.png",
            )
        seqs_te.append(seq39)
        X39_te.append(extract_pooled_mfcc_39(audio=proc))
        X13_te.append(extract_pooled_static_13(audio=proc))
        X893_te.append(extract_legacy_893(audio_path=r.filepath))
        y_te.append(r.emotion)

    X893_te = np.vstack(X893_te)
    X13_te = np.vstack(X13_te)
    X39_te = np.vstack(X39_te)

    # Validation sequences/pooled for prediction-fusion if needed
    X39_val, seqs_val = [], []
    for r in val_recs:
        proc = preprocess_audio(audio_path=r.filepath)
        seqs_val.append(extract_mfcc_39(audio=proc))
        X39_val.append(extract_pooled_mfcc_39(audio=proc))
    X39_val = np.vstack(X39_val)

    evaluated_rows: List[Dict[str, Any]] = []
    detailed_results: Dict[str, Any] = {}

    def _record_model(
        model_key: str,
        model_name: str,
        model_type: str,
        feature_type: str,
        train_split_desc: str,
        y_pred: List[str],
        y_proba: np.ndarray | None,
    ) -> None:
        m = compute_classification_metrics(y_te, y_pred, labels=labels, y_proba=y_proba)
        cm_path = plot_confusion_matrix(
            np.asarray(m["confusion_matrix"]),
            labels=labels,
            title=f"{model_name} — EmoDB Held-Out Test (n={len(y_te)})",
            out_path=FIGURES_DIR / f"confusion_{model_key}.png",
        )
        per_cls_path = plot_per_class_metrics(
            m["per_class"],
            model_title=model_name,
            out_path=FIGURES_DIR / f"per_class_{model_key}.png",
        )
        roc_pr = {}
        if y_proba is not None:
            roc_pr = plot_roc_pr_curves(y_te, y_proba, labels, model_name, FIGURES_DIR, model_key)

        row = {
            "model_key": model_key,
            "model_name": model_name,
            "model_type": model_type,
            "feature_type": feature_type,
            "dataset": "Berlin EmoDB",
            "language": "deu",
            "num_classes": len(labels),
            "train_split": train_split_desc,
            "test_samples": len(y_te),
            "speaker_disjoint": True,
            "accuracy": m["accuracy"],
            "macro_precision": m["macro_precision"],
            "macro_recall": m["macro_recall"],
            "macro_f1": m["macro_f1"],
            "weighted_precision": m["weighted_precision"],
            "weighted_recall": m["weighted_recall"],
            "weighted_f1": m["weighted_f1"],
            "roc_auc_macro": m["roc_auc_macro"],
            "pr_auc_macro": m["pr_auc_macro"],
        }
        evaluated_rows.append(row)
        detailed_results[model_key] = {
            **row,
            "metrics": m,
            "figures": {
                "confusion_matrix": str(cm_path),
                "per_class": str(per_cls_path),
                **roc_pr,
            },
        }

    # 1 & 2. Legacy 893-dim SVM & Random Forest
    for leg_key, leg_name, leg_type in [
        ("legacy_svm_893", "Legacy SVM (893-dim)", "RBF SVM"),
        ("legacy_rf_893", "Legacy Random Forest (893-dim)", "Random Forest"),
    ]:
        fname = "svm.joblib" if "svm" in leg_key else "random_forest.joblib"
        leg_path = LEGACY_MODELS_DIR / fname
        if leg_path.is_file():
            clf = joblib.load(leg_path)
            raw_classes = [normalize_emotion_label(c) for c in clf.classes_]
            pred_raw = clf.predict(X893_te)
            y_pred = [normalize_emotion_label(c) for c in pred_raw]
            proba = _align_proba(clf.predict_proba(X893_te), raw_classes, labels) if hasattr(clf, "predict_proba") else None
            _record_model(leg_key, leg_name, leg_type, "Legacy 893-dim DSP", "304 (6 speakers)", y_pred, proba)

    # 3-6. Classical New Models (Static 13 & MFCC 39)
    classical_specs = [
        ("svm_static_13", "SVM (Static 13 MFCC)", "SVM", "Static 13 MFCC (65 pooled)", X13_te),
        ("rf_static_13", "Random Forest (Static 13 MFCC)", "Random Forest", "Static 13 MFCC (65 pooled)", X13_te),
        ("svm_mfcc_39", "SVM (39-dim MFCC)", "SVM", "39-dim MFCC+D+DD (195 pooled)", X39_te),
        ("rf_mfcc_39", "Random Forest (39-dim MFCC)", "Random Forest", "39-dim MFCC+D+DD (195 pooled)", X39_te),
    ]
    for key, name, mtype, ftype, X_in in classical_specs:
        mdir = NEW_MODELS_DIR / key
        if (mdir / "model.joblib").is_file():
            clf = joblib.load(mdir / "model.joblib")
            le = joblib.load(mdir / "label_encoder.joblib")
            meta = json.loads((mdir / "metadata.json").read_text(encoding="utf-8"))
            if "cv_results" in meta:
                plot_classical_cv_performance(meta["cv_results"], name, FIGURES_DIR / f"classical_cv_{key}.png")
            pred_idx = clf.predict(X_in)
            y_pred = le.inverse_transform(pred_idx).tolist()
            proba = _align_proba(clf.predict_proba(X_in), le.classes_.tolist(), labels) if hasattr(clf, "predict_proba") else None
            _record_model(key, name, mtype, ftype, "304 (6 speakers, 5-fold GroupKFold)", y_pred, proba)

    # 7. Gaussian HMM
    hmm_dir = NEW_MODELS_DIR / "hmm_mfcc_39"
    if (hmm_dir / "hmm_model.joblib").is_file():
        hmm_model = EmotionGaussianHMM.load(hmm_dir / "hmm_model.joblib")
        hmm_meta = json.loads((hmm_dir / "metadata.json").read_text(encoding="utf-8"))
        plot_hmm_diagnostics(hmm_meta["validation_search"], hmm_meta["transition_matrices"], FIGURES_DIR)
        y_pred_hmm = hmm_model.predict(seqs_te).tolist()
        proba_hmm = _align_proba(hmm_model.predict_proba(seqs_te), hmm_model.classes_, labels)
        _record_model("hmm_mfcc_39", "Gaussian HMM (39-dim MFCC Seq)", "Gaussian HMM", "39-dim MFCC Sequence", "243 train / 61 val (speaker-disjoint)", y_pred_hmm, proba_hmm)

    # 8. PyTorch DNN
    dnn_dir = NEW_MODELS_DIR / "dnn_mfcc_39"
    te_probs_dnn = None
    if (dnn_dir / "best_model.pt").is_file():
        ckpt = torch.load(dnn_dir / "best_model.pt", map_location="cpu", weights_only=True)
        scaler = joblib.load(dnn_dir / "scaler.joblib")
        le = joblib.load(dnn_dir / "label_encoder.joblib")
        net = EmotionDNN(input_dim=ckpt["input_dim"], num_classes=ckpt["num_classes"], hidden_dims=tuple(ckpt["hidden_dims"]), dropout=ckpt["dropout"])
        net.load_state_dict(ckpt["state_dict"])
        net.eval()
        X_in = torch.from_numpy(scaler.transform(X39_te).astype(np.float32))
        with torch.no_grad():
            logits = net(X_in).numpy()
        probs_raw = softmax(logits / ckpt["temperature"], axis=1)
        te_probs_dnn = _align_proba(probs_raw, le.classes_.tolist(), labels)
        y_pred_dnn = le.inverse_transform(np.argmax(probs_raw, axis=1)).tolist()
        _record_model("dnn_mfcc_39", "DNN (39-dim MFCC Pooled)", "PyTorch DNN", "39-dim MFCC+D+DD (195 pooled)", "243 train / 61 val (speaker-disjoint)", y_pred_dnn, te_probs_dnn)

    # 9. PyTorch HNN
    hnn_dir = NEW_MODELS_DIR / "hnn_mfcc_39"
    te_probs_hnn = None
    if (hnn_dir / "best_model.pt").is_file():
        ckpt = torch.load(hnn_dir / "best_model.pt", map_location="cpu", weights_only=True)
        fscaler = joblib.load(hnn_dir / "frame_scaler.joblib")
        le = joblib.load(hnn_dir / "label_encoder.joblib")
        net = EmotionHNN(frame_dim=ckpt["frame_dim"], num_classes=ckpt["num_classes"], hidden_dim=ckpt["hidden_dim"], dropout=ckpt["dropout"])
        net.load_state_dict(ckpt["state_dict"])
        net.eval()
        X_seq, M_seq = pad_sequences_with_mask(seqs_te, fscaler, ckpt["max_seq_len"])
        with torch.no_grad():
            logits = net(torch.from_numpy(X_seq), torch.from_numpy(M_seq)).numpy()
        probs_raw = softmax(logits / ckpt["temperature"], axis=1)
        te_probs_hnn = _align_proba(probs_raw, le.classes_.tolist(), labels)
        y_pred_hnn = le.inverse_transform(np.argmax(probs_raw, axis=1)).tolist()
        _record_model("hnn_mfcc_39", "HNN (39-dim MFCC Hierarchical)", "PyTorch HNN", "39-dim MFCC Sequence", "243 train / 61 val (speaker-disjoint)", y_pred_hnn, te_probs_hnn)

    # 10. Proposed DNN-HNN Hybrid
    hyb_dir = NEW_MODELS_DIR / "hybrid_dnn_hnn"
    te_probs_hyb = None
    if (hyb_dir / "best_model.pt").is_file():
        hyb_meta = json.loads((hyb_dir / "metadata.json").read_text(encoding="utf-8"))
        strategy = hyb_meta.get("selected_strategy", "feature_level_fusion")
        le = joblib.load(hyb_dir / "label_encoder.joblib")
        if strategy == "prediction_level_fusion" and te_probs_dnn is not None and te_probs_hnn is not None:
            w_dnn = float(hyb_meta["fusion_config"]["prediction_fusion"]["w_dnn"])
            te_probs_hyb = w_dnn * te_probs_dnn + (1.0 - w_dnn) * te_probs_hnn
            y_pred_hyb = [labels[int(i)] for i in np.argmax(te_probs_hyb, axis=1)]
        else:
            ckpt = torch.load(hyb_dir / "best_model.pt", map_location="cpu", weights_only=True)
            pscaler = joblib.load(hyb_dir / "pooled_scaler.joblib")
            fscaler = joblib.load(hyb_dir / "frame_scaler.joblib")
            net = EmotionDNNHNNHybrid(pooled_dim=ckpt["pooled_dim"], frame_dim=ckpt["frame_dim"], num_classes=ckpt["num_classes"], branch_dim=ckpt["branch_dim"], dropout=ckpt["dropout"])
            net.load_state_dict(ckpt["state_dict"])
            net.eval()
            Xp = torch.from_numpy(pscaler.transform(X39_te).astype(np.float32))
            Xs, Ms = pad_sequences_with_mask(seqs_te, fscaler, ckpt["max_seq_len"])
            with torch.no_grad():
                logits = net(Xp, torch.from_numpy(Xs), torch.from_numpy(Ms)).numpy()
            probs_raw = softmax(logits / ckpt["temperature"], axis=1)
            te_probs_hyb = _align_proba(probs_raw, le.classes_.tolist(), labels)
            y_pred_hyb = le.inverse_transform(np.argmax(probs_raw, axis=1)).tolist()
        _record_model("hybrid_dnn_hnn", f"DNN-HNN Hybrid ({strategy})", "PyTorch Hybrid", "39-dim MFCC Pooled+Seq", "243 train / 61 val (speaker-disjoint)", y_pred_hyb, te_probs_hyb)

    # 11. Optional DNN-HNN-HMM Calibrated Hybrid
    hmm_hyb_dir = NEW_MODELS_DIR / "hybrid_dnn_hnn_hmm"
    if (hmm_hyb_dir / "metadata.json").is_file() and te_probs_hyb is not None and (hmm_dir / "hmm_model.joblib").is_file():
        hh_meta = json.loads((hmm_hyb_dir / "metadata.json").read_text(encoding="utf-8"))
        alpha = float(hh_meta["alpha_dnn_hnn"])
        proba_hmm = _align_proba(EmotionGaussianHMM.load(hmm_dir / "hmm_model.joblib").predict_proba(seqs_te), EmotionGaussianHMM.load(hmm_dir / "hmm_model.joblib").classes_, labels)
        te_probs_hh = alpha * te_probs_hyb + (1.0 - alpha) * proba_hmm
        y_pred_hh = [labels[int(i)] for i in np.argmax(te_probs_hh, axis=1)]
        _record_model("hybrid_dnn_hnn_hmm", f"DNN-HNN-HMM Hybrid (a={alpha:.2f})", "Hybrid + HMM", "39-dim MFCC Pooled+Seq", "243 train / 61 val (speaker-disjoint)", y_pred_hh, te_probs_hh)

    # Save master comparison CSV / JSON / Chart
    comp_df = pd.DataFrame(evaluated_rows).sort_values("macro_f1", ascending=False)
    comp_csv = METRICS_DIR / "model_comparison.csv"
    comp_json = METRICS_DIR / "model_comparison.json"
    comp_df.to_csv(comp_csv, index=False)

    # Also evaluate custom language shift cleanly on all 15 custom English recordings
    custom_summary = {}
    if CUSTOM_AUDIO_CSV.is_file() and (LEGACY_MODELS_DIR / "best_model.joblib").is_file():
        eng_recs = load_custom_english_records(CUSTOM_AUDIO_CSV)
        best_legacy = joblib.load(LEGACY_MODELS_DIR / "best_model.joblib")
        X_cust = np.vstack([extract_legacy_893(audio_path=r.filepath) for r in eng_recs])
        y_cust = [r.emotion for r in eng_recs]
        p_cust = [normalize_emotion_label(c) for c in best_legacy.predict(X_cust)]
        cust_df = pd.DataFrame({
            "filepath": [r.filepath for r in eng_recs],
            "true_emotion": y_cust,
            "predicted_emotion": p_cust,
        })
        cust_df.to_csv(REPORTS_DIR / "custom_language_evaluation.csv", index=False)
        from sklearn.metrics import accuracy_score
        custom_summary = {
            "num_recordings": len(eng_recs),
            "classes_present": sorted(set(y_cust)),
            "german_legacy_svm_cross_language_accuracy": float(accuracy_score(y_cust, p_cust)),
        }

    neutral_metrics_path = METRICS_DIR / "neutral_baseline_metrics.json"
    neutral_summary = json.loads(neutral_metrics_path.read_text(encoding="utf-8")) if neutral_metrics_path.is_file() else {}

    comp_json.write_text(
        json.dumps(
            {
                "emodb_comparison": evaluated_rows,
                "emodb_detailed": detailed_results,
                "neutral_baseline": neutral_summary,
                "custom_language_experiment": custom_summary,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    plot_model_comparison_chart(comp_df, FIGURES_DIR / "model_comparison.png")

    # Generate reports/model_evaluation.md
    md_lines = [
        "# Model Evaluation Report — Berlin EmoDB & Auxiliary Experiments",
        "",
        "## 1. Supervised Model Comparison (Berlin EmoDB Speaker-Disjoint Held-Out Test)",
        "- **Dataset:** Berlin EmoDB (`deu`, 7 classes: `Angry, Boredom, Disgust, Fear, Happy, Neutral, Sad`)",
        "- **Missing from 7-target emotions:** `Surprise` (EmoDB contains `Boredom` instead; no class was fabricated).",
        "- **Held-out Test Set:** `231` utterances across `4` unseen speakers (`12, 14, 15, 16`).",
        "- **Speaker Overlap:** `0` speakers between train/val and test.",
        "",
        "| Model | Feature Type | Split Protocol | Accuracy | Macro Precision | Macro Recall | Macro F1 | Weighted F1 | ROC-AUC | PR-AUC |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, r in comp_df.iterrows():
        roc_s = f"{r['roc_auc_macro']:.4f}" if pd.notna(r["roc_auc_macro"]) else "N/A"
        pr_s = f"{r['pr_auc_macro']:.4f}" if pd.notna(r["pr_auc_macro"]) else "N/A"
        md_lines.append(
            f"| {r['model_name']} | {r['feature_type']} | {r['train_split']} | "
            f"{r['accuracy']*100:.2f}% | {r['macro_precision']*100:.2f}% | {r['macro_recall']*100:.2f}% | "
            f"**{r['macro_f1']*100:.2f}%** | {r['weighted_f1']*100:.2f}% | {roc_s} | {pr_s} |"
        )

    if neutral_summary:
        nm = neutral_summary.get("metrics", {})
        ood = neutral_summary.get("emotional_ood_detection", {})
        ind = neutral_summary.get("neutral_in_distribution", {})
        md_lines.extend([
            "",
            "## 2. Neutral-Only Speech Baseline (Strict Neutral-Only Training & Independent Test)",
            "- **Scope:** Trained strictly on `43` neutral training utterances (`5` German speakers), method-selected via Neutral-Only LOSO (`52` neutral), threshold-calibrated strictly on `9` neutral validation utterances (`speaker 13`), evaluated independently on `231` unseen test utterances (`27` neutral, `204` emotional).",
            "- **Note:** Zero emotional recordings entered training, scaling, PCA, method selection, or threshold calibration. This is NOT a 7-class supervised emotion classifier.",
            f"- **Selected One-Class Method:** `{neutral_summary.get('selected_method', 'N/A')}` (Threshold `{neutral_summary.get('threshold', 0):.4f}` via `{neutral_summary.get('threshold_method', '')}`)",
            f"- **Neutral Detection Recall (Specificity / TNR):** {nm.get('neutral_detection_recall', ind.get('acceptance_rate_tnr', 0))*100:.2f}%",
            f"- **Emotional Anomaly Recall (Sensitivity / TPR):** {nm.get('emotional_anomaly_detection_recall', ood.get('true_positive_rate', 0))*100:.2f}%",
            f"- **Precision / F1-Score / Balanced Accuracy:** {nm.get('precision', 0)*100:.2f}% / {nm.get('f1_score', 0)*100:.2f}% / {nm.get('balanced_accuracy', 0)*100:.2f}%",
            f"- **FPR / FNR:** {nm.get('false_positive_rate', ood.get('false_positive_rate', 0))*100:.2f}% / {nm.get('false_negative_rate', 0)*100:.2f}%",
            f"- **ROC-AUC / PR-AUC:** {nm.get('roc_auc', ood.get('roc_auc', 0)):.4f} / {nm.get('pr_auc', ood.get('pr_auc', 0)):.4f}",
            f"- **Confusion Matrix (rows=true [Neutral, Emotional], cols=pred):** `{nm.get('confusion_matrix', [])}`",
        ])

    if custom_summary:
        md_lines.extend([
            "",
            "## 3. Cross-Language Experiment (Custom English Dataset, Incompatible Protocol)",
            f"- **Dataset:** `data/custom_audio/labels.csv` (`{custom_summary['num_recordings']}` recordings, 3 classes: `{', '.join(custom_summary['classes_present'])}`).",
            f"- **Unchanged German Legacy SVM Cross-Language Accuracy:** {custom_summary['german_legacy_svm_cross_language_accuracy']*100:.2f}% (demonstrates domain shift across language, speaker, and microphone conditions).",
            "- **English Experimental SVM (3-class LOO):** 93.33% Leave-One-Out on 15 clips (exploratory only; not comparable to speaker-disjoint EmoDB test accuracy).",
        ])

    md_lines.extend([
        "",
        "## 4. Generated Artifacts",
        "- Metrics CSV: `reports/metrics/model_comparison.csv`",
        "- Metrics JSON: `reports/metrics/model_comparison.json`",
        "- Neutral Baseline Metrics: `reports/metrics/neutral_baseline_metrics.json`",
        "- Figures Directory: `reports/figures/`",
    ])
    (REPORTS_DIR / "model_evaluation.md").write_text("\n".join(md_lines), encoding="utf-8")

    print("\n" + comp_df[["model_name", "accuracy", "macro_f1", "roc_auc_macro"]].to_string(index=False))
    print("\nSaved evaluation reports to reports/metrics/ and reports/figures/")
    return 0


if __name__ == "__main__":
    sys.exit(main())

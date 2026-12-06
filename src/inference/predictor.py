"""Unified, metadata-validated emotion predictor across legacy, classical, HMM, and neural models."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import torch
from scipy.special import softmax

from config.emotion_labels import describe_class_coverage, normalize_emotion_label
from config.settings import LEGACY_MODELS_DIR, NEW_MODELS_DIR
from src.audio.preprocessing import ProcessedAudio
from src.features.mfcc_extractor import (
    FEATURE_CONFIG_LEGACY_893,
    FEATURE_CONFIG_MFCC_39,
    FEATURE_CONFIG_STATIC_13,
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


@dataclass
class ModelDescriptor:
    """Metadata describing a genuinely trained, loadable model."""

    key: str
    display_name: str
    model_family: str
    dataset: str
    language: str
    feature_config: str
    classes: List[str]
    score_type: str  # e.g. calibrated_probabilities | platt_scaled_scores | tree_vote_proportions | uncalibrated_decision_score
    artifact_path: Path
    metadata_path: Optional[Path] = None
    is_legacy: bool = False
    warning: Optional[str] = None


@dataclass
class PredictionOutput:
    """Structured emotion prediction output with honest score calibration labels."""

    model_key: str
    model_name: str
    predicted_emotion: str
    top_score: float
    class_scores: Dict[str, float]
    score_type: str
    score_explanation: str
    feature_config: str
    classes: List[str]
    coverage_warning: Optional[str] = None


def discover_available_models() -> Dict[str, ModelDescriptor]:
    """Return only models whose weights/artifacts and metadata actually exist and validate."""
    models: Dict[str, ModelDescriptor] = {}

    # 1. Legacy German EmoDB model
    legacy_best = LEGACY_MODELS_DIR / "best_model.joblib"
    legacy_meta_path = LEGACY_MODELS_DIR / "metadata.json"
    if legacy_best.is_file() and legacy_meta_path.is_file():
        meta = json.loads(legacy_meta_path.read_text(encoding="utf-8"))
        classes = [normalize_emotion_label(c) for c in meta.get("labels", [])]
        models["legacy_german_emodb"] = ModelDescriptor(
            key="legacy_german_emodb",
            display_name=f"German EmoDB (Legacy 893-dim {meta.get('selected_model', 'SVM')})",
            model_family="legacy_classical",
            dataset="Berlin EmoDB",
            language="deu",
            feature_config=FEATURE_CONFIG_LEGACY_893,
            classes=classes,
            score_type="platt_scaled_scores",
            artifact_path=legacy_best,
            metadata_path=legacy_meta_path,
            is_legacy=True,
        )

    # 2. Legacy English Experimental model
    eng_path = LEGACY_MODELS_DIR / "english_experimental_model.joblib"
    if eng_path.is_file():
        models["legacy_english_exp"] = ModelDescriptor(
            key="legacy_english_exp",
            display_name="English Experimental (Legacy 893-dim SVM, 3 classes)",
            model_family="legacy_english",
            dataset="Custom English (15 clips)",
            language="eng",
            feature_config=FEATURE_CONFIG_LEGACY_893,
            classes=["Angry", "Happy", "Sad"],
            score_type="uncalibrated_decision_score",
            artifact_path=eng_path,
            is_legacy=True,
            warning=(
                "Experimental model trained on 15 custom English recordings across 3 classes "
                "(93.33% LOO accuracy). Does not support all 7 target emotions or unseen-speaker generalization."
            ),
        )

    # 3. New trained models under models/new_models/
    new_order = [
        ("hybrid_dnn_hnn", "best_model.pt"),
        ("dnn_mfcc_39", "best_model.pt"),
        ("hnn_mfcc_39", "best_model.pt"),
        ("svm_mfcc_39", "model.joblib"),
        ("rf_mfcc_39", "model.joblib"),
        ("hmm_mfcc_39", "hmm_model.joblib"),
        ("svm_static_13", "model.joblib"),
        ("rf_static_13", "model.joblib"),
    ]
    for key, fname in new_order:
        mdir = NEW_MODELS_DIR / key
        art = mdir / fname
        mpath = mdir / "metadata.json"
        if art.is_file() and mpath.is_file():
            meta = json.loads(mpath.read_text(encoding="utf-8"))
            family = meta.get("model_family", "unknown")
            if family in ("pytorch_dnn", "pytorch_hnn", "pytorch_hybrid", "hmm_sequence"):
                stype = "temperature_calibrated_softmax"
            elif "Random Forest" in meta.get("display_name", ""):
                stype = "tree_vote_proportions"
            else:
                stype = "platt_scaled_scores"

            models[key] = ModelDescriptor(
                key=key,
                display_name=meta.get("display_name", key),
                model_family=family,
                dataset="Berlin EmoDB",
                language="deu",
                feature_config=meta.get("feature_config", FEATURE_CONFIG_MFCC_39),
                classes=list(meta.get("classes", [])),
                score_type=stype,
                artifact_path=art,
                metadata_path=mpath,
                is_legacy=False,
            )

    # 4. Optional DNN-HNN-HMM hybrid
    hh_dir = NEW_MODELS_DIR / "hybrid_dnn_hnn_hmm"
    if (
        (hh_dir / "metadata.json").is_file()
        and "hybrid_dnn_hnn" in models
        and "hmm_mfcc_39" in models
    ):
        meta = json.loads((hh_dir / "metadata.json").read_text(encoding="utf-8"))
        models["hybrid_dnn_hnn_hmm"] = ModelDescriptor(
            key="hybrid_dnn_hnn_hmm",
            display_name=meta.get("display_name", "DNN-HNN-HMM Hybrid"),
            model_family="calibrated_hybrid_ensemble",
            dataset="Berlin EmoDB",
            language="deu",
            feature_config=FEATURE_CONFIG_MFCC_39,
            classes=list(meta.get("classes", [])),
            score_type="temperature_calibrated_ensemble",
            artifact_path=hh_dir / "metadata.json",
            metadata_path=hh_dir / "metadata.json",
            is_legacy=False,
        )

    return models


_LOADED_CACHE: Dict[str, Any] = {}


def _score_explanation(score_type: str) -> str:
    explanations = {
        "temperature_calibrated_softmax": "Temperature-scaled softmax probabilities calibrated on the speaker-disjoint validation set (still not guaranteed perfectly calibrated out-of-domain).",
        "temperature_calibrated_ensemble": "Convex blend of validation temperature-calibrated DNN-HNN and HMM probability distributions.",
        "platt_scaled_scores": "Platt-scaled SVM probability estimates (cross-validated sigmoid over SVM margins, not guaranteed calibrated on new speakers/languages).",
        "tree_vote_proportions": "Random Forest class vote proportions across decision trees (uncalibrated empirical frequencies).",
        "uncalibrated_decision_score": "Softmax-normalized raw SVM margin scores (no probability calibration was fitted).",
    }
    return explanations.get(score_type, "Model output scores (not necessarily calibrated probabilities).")


def _predict_single_probs(desc: ModelDescriptor, proc: ProcessedAudio) -> tuple[List[str], np.ndarray]:
    key = desc.key
    mdir = desc.artifact_path.parent

    if desc.model_family in ("legacy_classical", "legacy_english"):
        if key not in _LOADED_CACHE:
            _LOADED_CACHE[key] = joblib.load(desc.artifact_path)
        clf = _LOADED_CACHE[key]
        feat = extract_legacy_893(audio=proc).reshape(1, -1)
        classes = [normalize_emotion_label(c) for c in clf.classes_]
        if hasattr(clf, "predict_proba"):
            probs = clf.predict_proba(feat)[0]
        elif hasattr(clf, "decision_function"):
            df_vals = np.asarray(clf.decision_function(feat), dtype=np.float64).ravel()
            if df_vals.size == 1 and len(classes) == 2:
                p1 = 1.0 / (1.0 + np.exp(-df_vals[0]))
                probs = np.array([1.0 - p1, p1])
            else:
                probs = softmax(df_vals)
        else:
            pred = normalize_emotion_label(clf.predict(feat)[0])
            probs = np.array([1.0 if c == pred else 0.0 for c in classes])
        return classes, np.asarray(probs, dtype=np.float64)

    if desc.model_family == "classical_ml":
        if key not in _LOADED_CACHE:
            _LOADED_CACHE[key] = (
                joblib.load(desc.artifact_path),
                joblib.load(mdir / "label_encoder.joblib"),
            )
        clf, le = _LOADED_CACHE[key]
        feat = (
            extract_pooled_static_13(audio=proc).reshape(1, -1)
            if desc.feature_config == FEATURE_CONFIG_STATIC_13
            else extract_pooled_mfcc_39(audio=proc).reshape(1, -1)
        )
        probs = clf.predict_proba(feat)[0]
        return le.classes_.tolist(), np.asarray(probs, dtype=np.float64)

    if desc.model_family == "hmm_sequence":
        if key not in _LOADED_CACHE:
            _LOADED_CACHE[key] = EmotionGaussianHMM.load(desc.artifact_path)
        hmm = _LOADED_CACHE[key]
        seq = extract_mfcc_39(audio=proc)
        probs = hmm.predict_proba([seq])[0]
        return list(hmm.classes_), np.asarray(probs, dtype=np.float64)

    if desc.model_family == "pytorch_dnn":
        if key not in _LOADED_CACHE:
            ckpt = torch.load(desc.artifact_path, map_location="cpu", weights_only=True)
            net = EmotionDNN(
                input_dim=ckpt["input_dim"],
                num_classes=ckpt["num_classes"],
                hidden_dims=tuple(ckpt["hidden_dims"]),
                dropout=ckpt["dropout"],
            )
            net.load_state_dict(ckpt["state_dict"])
            net.eval()
            _LOADED_CACHE[key] = (
                net,
                joblib.load(mdir / "scaler.joblib"),
                joblib.load(mdir / "label_encoder.joblib"),
                float(ckpt["temperature"]),
            )
        net, scaler, le, temp = _LOADED_CACHE[key]
        feat = scaler.transform(extract_pooled_mfcc_39(audio=proc).reshape(1, -1)).astype(np.float32)
        with torch.no_grad():
            logits = net(torch.from_numpy(feat)).numpy()[0]
        probs = softmax(logits / temp)
        return le.classes_.tolist(), np.asarray(probs, dtype=np.float64)

    if desc.model_family == "pytorch_hnn":
        if key not in _LOADED_CACHE:
            ckpt = torch.load(desc.artifact_path, map_location="cpu", weights_only=True)
            net = EmotionHNN(
                frame_dim=ckpt["frame_dim"],
                num_classes=ckpt["num_classes"],
                hidden_dim=ckpt["hidden_dim"],
                dropout=ckpt["dropout"],
            )
            net.load_state_dict(ckpt["state_dict"])
            net.eval()
            _LOADED_CACHE[key] = (
                net,
                joblib.load(mdir / "frame_scaler.joblib"),
                joblib.load(mdir / "label_encoder.joblib"),
                int(ckpt["max_seq_len"]),
                float(ckpt["temperature"]),
            )
        net, fscaler, le, max_len, temp = _LOADED_CACHE[key]
        seq = extract_mfcc_39(audio=proc)
        Xs, Ms = pad_sequences_with_mask([seq], fscaler, max_len)
        with torch.no_grad():
            logits = net(torch.from_numpy(Xs), torch.from_numpy(Ms)).numpy()[0]
        probs = softmax(logits / temp)
        return le.classes_.tolist(), np.asarray(probs, dtype=np.float64)

    if desc.model_family == "pytorch_hybrid":
        meta = json.loads((mdir / "metadata.json").read_text(encoding="utf-8"))
        strategy = meta.get("selected_strategy", "feature_level_fusion")
        if strategy == "prediction_level_fusion":
            avail = discover_available_models()
            c_dnn, p_dnn = _predict_single_probs(avail["dnn_mfcc_39"], proc)
            c_hnn, p_hnn = _predict_single_probs(avail["hnn_mfcc_39"], proc)
            w_dnn = float(meta["fusion_config"]["prediction_fusion"]["w_dnn"])
            p_hnn_aligned = np.array([p_hnn[c_hnn.index(c)] for c in c_dnn])
            return c_dnn, w_dnn * p_dnn + (1.0 - w_dnn) * p_hnn_aligned

        if key not in _LOADED_CACHE:
            ckpt = torch.load(desc.artifact_path, map_location="cpu", weights_only=True)
            net = EmotionDNNHNNHybrid(
                pooled_dim=ckpt["pooled_dim"],
                frame_dim=ckpt["frame_dim"],
                num_classes=ckpt["num_classes"],
                branch_dim=ckpt["branch_dim"],
                dropout=ckpt["dropout"],
            )
            net.load_state_dict(ckpt["state_dict"])
            net.eval()
            _LOADED_CACHE[key] = (
                net,
                joblib.load(mdir / "pooled_scaler.joblib"),
                joblib.load(mdir / "frame_scaler.joblib"),
                joblib.load(mdir / "label_encoder.joblib"),
                int(ckpt["max_seq_len"]),
                float(ckpt["temperature"]),
            )
        net, pscaler, fscaler, le, max_len, temp = _LOADED_CACHE[key]
        xp = pscaler.transform(extract_pooled_mfcc_39(audio=proc).reshape(1, -1)).astype(np.float32)
        seq = extract_mfcc_39(audio=proc)
        xs, ms = pad_sequences_with_mask([seq], fscaler, max_len)
        with torch.no_grad():
            logits = net(torch.from_numpy(xp), torch.from_numpy(xs), torch.from_numpy(ms)).numpy()[0]
        probs = softmax(logits / temp)
        return le.classes_.tolist(), np.asarray(probs, dtype=np.float64)

    if desc.model_family == "calibrated_hybrid_ensemble":
        meta = json.loads(Path(desc.metadata_path).read_text(encoding="utf-8"))
        avail = discover_available_models()
        c_hyb, p_hyb = _predict_single_probs(avail["hybrid_dnn_hnn"], proc)
        c_hmm, p_hmm = _predict_single_probs(avail["hmm_mfcc_39"], proc)
        alpha = float(meta["alpha_dnn_hnn"])
        p_hmm_aligned = np.array([p_hmm[c_hmm.index(c)] for c in c_hyb])
        return c_hyb, alpha * p_hyb + (1.0 - alpha) * p_hmm_aligned

    raise ValueError(f"Unsupported model family: {desc.model_family}")


def predict_emotion(proc: ProcessedAudio, model_key: str) -> PredictionOutput:
    """Run emotion prediction for a preprocessed audio object using a validated model."""
    avail = discover_available_models()
    if model_key not in avail:
        raise ValueError(f"Model '{model_key}' is not available or has missing artifacts.")
    desc = avail[model_key]

    classes, probs = _predict_single_probs(desc, proc)
    ranked = sorted(zip(classes, probs.tolist()), key=lambda item: item[1], reverse=True)
    top_label, top_score = ranked[0]

    coverage = describe_class_coverage(classes)
    warning_parts: List[str] = []
    if desc.warning:
        warning_parts.append(desc.warning)
    if not coverage["is_full_seven_target"]:
        missing = coverage["missing_from_target_seven"]
        warning_parts.append(
            f"This model predicts {len(classes)} classes ({', '.join(classes)}). "
            f"Target class(es) absent from training data: {', '.join(missing)}."
        )

    return PredictionOutput(
        model_key=desc.key,
        model_name=desc.display_name,
        predicted_emotion=top_label,
        top_score=float(top_score),
        class_scores={k: float(v) for k, v in ranked},
        score_type=desc.score_type,
        score_explanation=_score_explanation(desc.score_type),
        feature_config=desc.feature_config,
        classes=classes,
        coverage_warning=" ".join(warning_parts) if warning_parts else None,
    )

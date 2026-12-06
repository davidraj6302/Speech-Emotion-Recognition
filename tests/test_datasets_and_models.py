"""Unit and integration tests for datasets, labels, models, serialization, and evaluation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from config.emotion_labels import describe_class_coverage, normalize_emotion_label
from src.datasets.manager import load_custom_english_records, load_emodb_records, load_neutral_dataset
from src.datasets.validation import validate_dataset_records
from src.evaluation.confusion_matrix import plot_confusion_matrix
from src.evaluation.metrics import compute_classification_metrics
from src.evaluation.visualizations import plot_training_history
from src.models.dnn_model import EmotionDNN
from src.models.hmm_model import EmotionGaussianHMM
from src.models.hnn_model import EmotionHNN
from src.models.hybrid_model import EmotionDNNHNNHybrid
from src.models.neutral_baseline import NeutralSpeechBaseline


def test_label_mapping_and_missing_classes() -> None:
    assert normalize_emotion_label("anger") == "Angry"
    assert normalize_emotion_label("happiness") == "Happy"
    assert normalize_emotion_label("sadness") == "Sad"
    assert normalize_emotion_label("neutral") == "Neutral"
    assert normalize_emotion_label("boredom") == "Boredom"  # Not fabricated as Surprise

    cov = describe_class_coverage(["anger", "boredom", "disgust", "fear", "happiness", "neutral", "sadness"])
    assert cov["missing_from_target_seven"] == ["Surprise"]
    assert cov["is_full_seven_target"] is False


def test_dataset_loading_and_zero_speaker_leakage() -> None:
    emodb = load_emodb_records()
    assert len(emodb) == 535

    report = validate_dataset_records(emodb, check_audio_decode=False)
    assert report["is_valid"] is True
    assert report["speaker_overlaps"] == {}
    assert set(report["split_class_counts"]["train"].keys()) == set(report["split_class_counts"]["val"].keys())
    assert set(report["split_class_counts"]["train"].keys()) == set(report["split_class_counts"]["test"].keys())

    custom = load_custom_english_records()
    assert len(custom) == 15

    neu, emo = load_neutral_dataset()
    assert len(neu) == 79
    assert len(emo) == 456


def test_neural_model_shapes_and_hnn_padding_mask_invariance() -> None:
    torch.manual_seed(42)
    dnn = EmotionDNN(input_dim=195, num_classes=7)
    dnn.eval()
    x_pool = torch.randn(4, 195)
    out_dnn = dnn(x_pool)
    assert out_dnn.shape == (4, 7)

    hnn = EmotionHNN(frame_dim=39, num_classes=7, hidden_dim=32)
    hnn.eval()
    x_seq = torch.randn(2, 30, 39)
    mask = torch.ones(2, 30, dtype=torch.bool)
    mask[0, 20:] = False
    mask[1, 25:] = False

    out_a = hnn(x_seq, mask)
    assert out_a.shape == (2, 7)

    # Corrupt padded positions with extreme values; masked HNN output must stay identical
    x_seq_corrupt = x_seq.clone()
    x_seq_corrupt[0, 20:, :] = 9999.0
    x_seq_corrupt[1, 25:, :] = -9999.0
    out_b = hnn(x_seq_corrupt, mask)
    assert torch.allclose(out_a, out_b, atol=1e-5)

    hybrid = EmotionDNNHNNHybrid(pooled_dim=195, frame_dim=39, num_classes=7)
    hybrid.eval()
    out_hyb = hybrid(x_pool[:2], x_seq, mask)
    assert out_hyb.shape == (2, 7)


def test_hmm_and_neutral_baseline_roundtrip_serialization(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    seqs = [rng.normal(loc=0.0 if i < 4 else 3.0, size=(25, 39)) for i in range(8)]
    labels = ["Neutral"] * 4 + ["Angry"] * 4

    hmm = EmotionGaussianHMM(n_states=2, n_iter=15)
    hmm.fit(seqs, labels)
    probs = hmm.predict_proba(seqs)
    assert probs.shape == (8, 2)
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-5)

    saved_hmm = hmm.save(tmp_path / "hmm")
    loaded_hmm = EmotionGaussianHMM.load(saved_hmm)
    assert np.allclose(loaded_hmm.predict_proba(seqs), probs, atol=1e-5)

    X_neu = rng.normal(0.0, 1.0, size=(20, 39))
    X_emo = rng.normal(4.0, 1.0, size=(10, 39))
    nb = NeutralSpeechBaseline(method="gaussian_nll").fit(X_neu, y_labels=["Neutral"] * 20)
    nb.calibrate_threshold_neutral_only(X_neu[:8], y_val_labels=["Neutral"] * 8, quantile=0.85)
    saved_nb = nb.save(tmp_path / "nb")
    loaded_nb = NeutralSpeechBaseline.load(saved_nb)
    flags, dists = loaded_nb.predict_deviation(X_emo)
    assert dists.shape == (10,)
    assert np.mean(dists) > np.mean(loaded_nb.score_samples(X_neu))
    assert np.any(flags)

    pred_one = loaded_nb.predict_single(X_emo[0])
    assert pred_one.status in ("Neutral-like speech", "Deviates from neutral baseline")

    # Strict neutral-only enforcement: non-neutral labels must raise ValueError
    with pytest.raises(ValueError):
        NeutralSpeechBaseline().fit(X_neu, y_labels=["Neutral"] * 19 + ["Angry"])
    with pytest.raises(ValueError):
        loaded_nb.calibrate_threshold_neutral_only(X_emo, y_val_labels=["Angry"] * 10)


def test_metrics_and_visualizations_generation(tmp_path: Path) -> None:
    labels = ["Angry", "Happy", "Neutral"]
    y_true = ["Angry", "Angry", "Happy", "Happy", "Neutral", "Neutral"]
    y_pred = ["Angry", "Happy", "Happy", "Happy", "Neutral", "Neutral"]
    y_prob = np.array([
        [0.8, 0.1, 0.1],
        [0.3, 0.6, 0.1],
        [0.1, 0.8, 0.1],
        [0.2, 0.7, 0.1],
        [0.1, 0.1, 0.8],
        [0.1, 0.2, 0.7],
    ])
    m = compute_classification_metrics(y_true, y_pred, labels=labels, y_proba=y_prob)
    assert pytest.approx(m["accuracy"], rel=1e-5) == 5 / 6
    assert m["roc_auc_macro"] is not None

    cm_path = plot_confusion_matrix(np.asarray(m["confusion_matrix"]), labels, "Test CM", tmp_path / "cm.png")
    assert cm_path.is_file()

    hist = [
        {"epoch": 1, "train_loss": 1.2, "val_loss": 1.3, "train_acc": 0.4, "val_acc": 0.35},
        {"epoch": 2, "train_loss": 0.9, "val_loss": 1.0, "train_acc": 0.6, "val_acc": 0.55},
    ]
    paths = plot_training_history(hist, "Test Net", tmp_path / "figs", "test_net", best_epoch=2)
    assert Path(paths["loss_png"]).is_file()
    assert Path(paths["accuracy_png"]).is_file()
    assert Path(paths["history_csv"]).is_file()

"""CLI command: python -m src.training.train_hybrid"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from typing import Dict, List

import joblib
import numpy as np
import torch
import torch.nn as nn
from scipy.special import softmax
from sklearn.metrics import accuracy_score, classification_report, f1_score
from torch.utils.data import DataLoader, TensorDataset

from config.settings import FIGURES_DIR, METRICS_DIR, NEW_MODELS_DIR, RANDOM_SEED, ensure_project_dirs
from src.audio.preprocessing import preprocess_audio
from src.datasets.manager import load_emodb_records
from src.evaluation.visualizations import plot_training_history
from src.features.mfcc_extractor import FEATURE_CONFIG_MFCC_39, extract_mfcc_39, save_feature_metadata
from src.models.dnn_model import EmotionDNN
from src.models.hmm_model import EmotionGaussianHMM
from src.models.hnn_model import EmotionHNN
from src.models.hybrid_model import EmotionDNNHNNHybrid
from src.training.neural_utils import (
    calibrate_temperature_from_logits,
    evaluate_predictions,
    prepare_emodb_neural_data,
    set_all_seeds,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Train DNN-HNN Hybrid and evaluate HMM integration.")
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--lr", type=float, default=8e-4)
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args()

    ensure_project_dirs()
    model_dir = NEW_MODELS_DIR / "hybrid_dnn_hnn"
    weights_path = model_dir / "best_model.pt"
    meta_path = model_dir / "metadata.json"

    if args.skip_existing and weights_path.is_file() and meta_path.is_file():
        print("[SKIP] hybrid_dnn_hnn already exists.")
        return 0

    set_all_seeds(RANDOM_SEED)
    print("Preparing speaker-disjoint EmoDB data for DNN-HNN Hybrid...")
    data = prepare_emodb_neural_data()

    # ------------------------------------------------------------
    # Strategy A: End-to-End Feature-Level Fusion (DNN + HNN)
    # ------------------------------------------------------------
    tr_ds = TensorDataset(
        torch.from_numpy(data.X_pool_tr),
        torch.from_numpy(data.X_seq_tr),
        torch.from_numpy(data.mask_tr),
        torch.from_numpy(data.y_tr).long(),
    )
    tr_loader = DataLoader(tr_ds, batch_size=args.batch_size, shuffle=True)

    Xp_val = torch.from_numpy(data.X_pool_val)
    Xs_val = torch.from_numpy(data.X_seq_val)
    M_val = torch.from_numpy(data.mask_val)
    y_val_t = torch.from_numpy(data.y_val).long()

    Xp_te = torch.from_numpy(data.X_pool_te)
    Xs_te = torch.from_numpy(data.X_seq_te)
    M_te = torch.from_numpy(data.mask_te)

    hybrid_net = EmotionDNNHNNHybrid(
        pooled_dim=int(data.X_pool_tr.shape[1]),
        frame_dim=39,
        num_classes=len(data.classes),
        branch_dim=64,
        dropout=0.35,
    )
    criterion = nn.CrossEntropyLoss(weight=data.class_weights)
    optimizer = torch.optim.AdamW(hybrid_net.parameters(), lr=args.lr, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=6)

    history: List[Dict[str, float]] = []
    best_val_loss = float("inf")
    best_val_f1 = -1.0
    best_epoch = 1
    best_state = copy.deepcopy(hybrid_net.state_dict())
    patience = 22
    no_improve = 0

    for epoch in range(1, args.epochs + 1):
        hybrid_net.train()
        tr_loss_sum = 0.0
        tr_preds, tr_targets = [], []
        for xpb, xsb, mb, yb in tr_loader:
            optimizer.zero_grad()
            logits = hybrid_net(xpb, xsb, mb)
            loss = criterion(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(hybrid_net.parameters(), 2.0)
            optimizer.step()

            tr_loss_sum += float(loss.item()) * len(yb)
            tr_preds.extend(torch.argmax(logits, dim=1).tolist())
            tr_targets.extend(yb.tolist())

        train_loss = tr_loss_sum / len(tr_ds)
        train_acc = float(accuracy_score(tr_targets, tr_preds))

        hybrid_net.eval()
        with torch.no_grad():
            val_logits = hybrid_net(Xp_val, Xs_val, M_val)
            val_loss = float(criterion(val_logits, y_val_t).item())
            val_pred_idx = torch.argmax(val_logits, dim=1).numpy()
            val_acc = float(accuracy_score(data.y_val, val_pred_idx))
            val_f1 = float(f1_score(data.y_val, val_pred_idx, average="macro", zero_division=0))

        scheduler.step(val_loss)
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "train_acc": train_acc,
                "val_acc": val_acc,
                "val_macro_f1": val_f1,
                "lr": float(optimizer.param_groups[0]["lr"]),
            }
        )

        if val_loss < best_val_loss - 1e-4:
            best_val_loss = val_loss
            best_val_f1 = val_f1
            best_epoch = epoch
            best_state = copy.deepcopy(hybrid_net.state_dict())
            no_improve = 0
        else:
            no_improve += 1

        if epoch % 10 == 0 or epoch == 1:
            print(
                f"Epoch {epoch:03d} | train_loss={train_loss:.4f} val_loss={val_loss:.4f} | "
                f"train_acc={train_acc:.4f} val_acc={val_acc:.4f} val_f1={val_f1:.4f}"
            )
        if no_improve >= patience:
            print(f"Early stopping at epoch {epoch} (best epoch={best_epoch}, best val_loss={best_val_loss:.4f})")
            break

    hybrid_net.load_state_dict(best_state)
    hybrid_net.eval()
    with torch.no_grad():
        val_logits_feat = hybrid_net(Xp_val, Xs_val, M_val).numpy()
        te_logits_feat = hybrid_net(Xp_te, Xs_te, M_te).numpy()

    temp_feat = calibrate_temperature_from_logits(val_logits_feat, data.y_val)
    val_probs_feat = softmax(val_logits_feat / temp_feat, axis=1)
    te_probs_feat = softmax(te_logits_feat / temp_feat, axis=1)
    val_f1_feat = float(f1_score(data.y_val, np.argmax(val_probs_feat, axis=1), average="macro", zero_division=0))
    te_metrics_feat = evaluate_predictions(data.y_te_str, np.argmax(te_probs_feat, axis=1), data.label_encoder)

    # ------------------------------------------------------------
    # Strategy B: Prediction-Level Fusion (Trained DNN + Trained HNN)
    # ------------------------------------------------------------
    dnn_ckpt = torch.load(NEW_MODELS_DIR / "dnn_mfcc_39" / "best_model.pt", map_location="cpu", weights_only=True)
    dnn_net = EmotionDNN(input_dim=dnn_ckpt["input_dim"], num_classes=dnn_ckpt["num_classes"], hidden_dims=tuple(dnn_ckpt["hidden_dims"]), dropout=dnn_ckpt["dropout"])
    dnn_net.load_state_dict(dnn_ckpt["state_dict"])
    dnn_net.eval()

    hnn_ckpt = torch.load(NEW_MODELS_DIR / "hnn_mfcc_39" / "best_model.pt", map_location="cpu", weights_only=True)
    hnn_net = EmotionHNN(frame_dim=hnn_ckpt["frame_dim"], num_classes=hnn_ckpt["num_classes"], hidden_dim=hnn_ckpt["hidden_dim"], dropout=hnn_ckpt["dropout"])
    hnn_net.load_state_dict(hnn_ckpt["state_dict"])
    hnn_net.eval()

    with torch.no_grad():
        val_probs_dnn = softmax(dnn_net(Xp_val).numpy() / dnn_ckpt["temperature"], axis=1)
        te_probs_dnn = softmax(dnn_net(Xp_te).numpy() / dnn_ckpt["temperature"], axis=1)
        val_probs_hnn = softmax(hnn_net(Xs_val, M_val).numpy() / hnn_ckpt["temperature"], axis=1)
        te_probs_hnn = softmax(hnn_net(Xs_te, M_te).numpy() / hnn_ckpt["temperature"], axis=1)

    best_w_dnn = 0.5
    best_val_f1_pred = -1.0
    for w in np.linspace(0.0, 1.0, 21):
        blend_val = w * val_probs_dnn + (1.0 - w) * val_probs_hnn
        f1_w = float(f1_score(data.y_val, np.argmax(blend_val, axis=1), average="macro", zero_division=0))
        if f1_w > best_val_f1_pred:
            best_val_f1_pred = f1_w
            best_w_dnn = float(w)

    te_probs_pred_fusion = best_w_dnn * te_probs_dnn + (1.0 - best_w_dnn) * te_probs_hnn
    te_metrics_pred = evaluate_predictions(data.y_te_str, np.argmax(te_probs_pred_fusion, axis=1), data.label_encoder)

    # Select final DNN-HNN fusion strategy strictly by validation macro-F1
    if val_f1_feat >= best_val_f1_pred:
        selected_strategy = "feature_level_fusion"
        val_probs_primary = val_probs_feat
        te_probs_primary = te_probs_feat
        primary_test_metrics = te_metrics_feat
        primary_val_f1 = val_f1_feat
    else:
        selected_strategy = "prediction_level_fusion"
        val_probs_primary = best_w_dnn * val_probs_dnn + (1.0 - best_w_dnn) * val_probs_hnn
        te_probs_primary = te_probs_pred_fusion
        primary_test_metrics = te_metrics_pred
        primary_val_f1 = best_val_f1_pred

    print(f"\nStrategy A (Feature Fusion) -> Val Macro F1={val_f1_feat:.4f} | Test Acc={te_metrics_feat['accuracy']:.4f}, Test F1={te_metrics_feat['macro_f1']:.4f}")
    print(f"Strategy B (Pred Fusion, w_dnn={best_w_dnn:.2f}) -> Val Macro F1={best_val_f1_pred:.4f} | Test Acc={te_metrics_pred['accuracy']:.4f}, Test F1={te_metrics_pred['macro_f1']:.4f}")
    print(f"Selected primary DNN-HNN strategy (by validation macro F1): {selected_strategy}")

    # Save primary DNN-HNN Hybrid artifacts
    model_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": best_state,
            "pooled_dim": int(data.X_pool_tr.shape[1]),
            "frame_dim": 39,
            "num_classes": len(data.classes),
            "branch_dim": 64,
            "dropout": 0.35,
            "max_seq_len": int(data.max_seq_len),
            "temperature": float(temp_feat),
        },
        weights_path,
    )
    joblib.dump(data.pooled_scaler, model_dir / "pooled_scaler.joblib")
    joblib.dump(data.frame_scaler, model_dir / "frame_scaler.joblib")
    joblib.dump(data.label_encoder, model_dir / "label_encoder.joblib")
    save_feature_metadata(model_dir / "feature_metadata.json", FEATURE_CONFIG_MFCC_39)

    chart_paths = plot_training_history(history, "DNN-HNN Feature-Fusion Hybrid", FIGURES_DIR, "hybrid", best_epoch=best_epoch)

    hybrid_meta = {
        "model_key": "hybrid_dnn_hnn",
        "display_name": "DNN-HNN Hybrid",
        "model_family": "pytorch_hybrid",
        "framework": "PyTorch",
        "dataset": "emodb",
        "language": "deu",
        "feature_config": FEATURE_CONFIG_MFCC_39,
        "classes": data.classes,
        "train_samples": int(len(data.y_tr)),
        "val_samples": int(len(data.y_val)),
        "test_samples": int(len(data.y_te)),
        "speaker_disjoint": True,
        "selected_strategy": selected_strategy,
        "fusion_config": {
            "feature_fusion": {"best_epoch": int(best_epoch), "temperature": float(temp_feat), "val_macro_f1": val_f1_feat, "test_metrics": te_metrics_feat},
            "prediction_fusion": {"w_dnn": best_w_dnn, "w_hnn": 1.0 - best_w_dnn, "val_macro_f1": best_val_f1_pred, "test_metrics": te_metrics_pred},
        },
        "best_epoch": int(best_epoch),
        "best_val_macro_f1": float(primary_val_f1),
        "history": history,
        "chart_paths": chart_paths,
        "test_metrics": primary_test_metrics,
    }
    meta_path.write_text(json.dumps(hybrid_meta, indent=2), encoding="utf-8")
    (METRICS_DIR / "hybrid_metrics.json").write_text(json.dumps(hybrid_meta, indent=2), encoding="utf-8")

    # ------------------------------------------------------------
    # Optional HMM Integration (DNN-HNN-HMM Hybrid)
    # ------------------------------------------------------------
    hmm_path = NEW_MODELS_DIR / "hmm_mfcc_39" / "hmm_model.joblib"
    if hmm_path.is_file():
        print("\nEvaluating HMM integration on calibrated probabilities...")
        hmm_model = EmotionGaussianHMM.load(hmm_path)
        records = load_emodb_records()
        val_seqs = [extract_mfcc_39(audio=preprocess_audio(audio_path=r.filepath)) for r in records if r.split == "val"]
        te_seqs = [extract_mfcc_39(audio=preprocess_audio(audio_path=r.filepath)) for r in records if r.split == "test"]

        # Align HMM columns to LabelEncoder class order
        hmm_col_map = [hmm_model.classes_.index(c) for c in data.classes]
        val_probs_hmm = hmm_model.predict_proba(val_seqs)[:, hmm_col_map]
        te_probs_hmm = hmm_model.predict_proba(te_seqs)[:, hmm_col_map]

        best_alpha = 0.85
        best_val_f1_hmm = -1.0
        for alpha in np.linspace(0.5, 0.95, 10):
            comb_val = alpha * val_probs_primary + (1.0 - alpha) * val_probs_hmm
            f1_a = float(f1_score(data.y_val, np.argmax(comb_val, axis=1), average="macro", zero_division=0))
            if f1_a > best_val_f1_hmm:
                best_val_f1_hmm = f1_a
                best_alpha = float(alpha)

        te_probs_hmm_hybrid = best_alpha * te_probs_primary + (1.0 - best_alpha) * te_probs_hmm
        te_metrics_hmm_hybrid = evaluate_predictions(data.y_te_str, np.argmax(te_probs_hmm_hybrid, axis=1), data.label_encoder)

        hmm_hybrid_dir = NEW_MODELS_DIR / "hybrid_dnn_hnn_hmm"
        hmm_hybrid_dir.mkdir(parents=True, exist_ok=True)
        hmm_hybrid_meta = {
            "model_key": "hybrid_dnn_hnn_hmm",
            "display_name": "DNN-HNN-HMM Hybrid",
            "model_family": "calibrated_hybrid_ensemble",
            "dataset": "emodb",
            "language": "deu",
            "feature_config": FEATURE_CONFIG_MFCC_39,
            "classes": data.classes,
            "train_samples": int(len(data.y_tr)),
            "val_samples": int(len(data.y_val)),
            "test_samples": int(len(data.y_te)),
            "speaker_disjoint": True,
            "base_strategy": selected_strategy,
            "alpha_dnn_hnn": best_alpha,
            "weight_hmm": 1.0 - best_alpha,
            "val_macro_f1": best_val_f1_hmm,
            "improved_over_dnn_hnn_on_val": bool(best_val_f1_hmm > primary_val_f1),
            "test_metrics": te_metrics_hmm_hybrid,
        }
        (hmm_hybrid_dir / "metadata.json").write_text(json.dumps(hmm_hybrid_meta, indent=2), encoding="utf-8")
        (METRICS_DIR / "hybrid_dnn_hnn_hmm_metrics.json").write_text(json.dumps(hmm_hybrid_meta, indent=2), encoding="utf-8")
        print(
            f"DNN-HNN-HMM (alpha={best_alpha:.2f}) -> Val F1={best_val_f1_hmm:.4f} (vs {primary_val_f1:.4f}) | "
            f"Test Acc={te_metrics_hmm_hybrid['accuracy']:.4f}, Test F1={te_metrics_hmm_hybrid['macro_f1']:.4f}"
        )

    return 0


if __name__ == "__main__":
    sys.exit(main())

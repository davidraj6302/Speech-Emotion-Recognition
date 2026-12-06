"""CLI command: python -m src.training.train_dnn"""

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
from src.evaluation.visualizations import plot_training_history
from src.features.mfcc_extractor import FEATURE_CONFIG_MFCC_39, save_feature_metadata
from src.models.dnn_model import EmotionDNN
from src.training.neural_utils import (
    calibrate_temperature_from_logits,
    evaluate_predictions,
    prepare_emodb_neural_data,
    set_all_seeds,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Train PyTorch DNN on 39-dim pooled MFCCs.")
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args()

    ensure_project_dirs()
    model_dir = NEW_MODELS_DIR / "dnn_mfcc_39"
    weights_path = model_dir / "best_model.pt"
    meta_path = model_dir / "metadata.json"

    if args.skip_existing and weights_path.is_file() and meta_path.is_file():
        print("[SKIP] dnn_mfcc_39 already exists.")
        return 0

    set_all_seeds(RANDOM_SEED)
    print("Preparing speaker-disjoint EmoDB data for DNN...")
    data = prepare_emodb_neural_data()

    tr_ds = TensorDataset(torch.from_numpy(data.X_pool_tr), torch.from_numpy(data.y_tr).long())
    tr_loader = DataLoader(tr_ds, batch_size=args.batch_size, shuffle=True)

    X_val_t = torch.from_numpy(data.X_pool_val)
    y_val_t = torch.from_numpy(data.y_val).long()
    X_te_t = torch.from_numpy(data.X_pool_te)

    model = EmotionDNN(input_dim=data.X_pool_tr.shape[1], num_classes=len(data.classes), hidden_dims=(128, 64), dropout=0.35)
    criterion = nn.CrossEntropyLoss(weight=data.class_weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=6)

    history: List[Dict[str, float]] = []
    best_val_loss = float("inf")
    best_val_f1 = -1.0
    best_epoch = 1
    best_state = copy.deepcopy(model.state_dict())
    patience = 20
    no_improve = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        tr_loss_sum = 0.0
        tr_preds, tr_targets = [], []
        for xb, yb in tr_loader:
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

            tr_loss_sum += float(loss.item()) * len(yb)
            tr_preds.extend(torch.argmax(logits, dim=1).tolist())
            tr_targets.extend(yb.tolist())

        train_loss = tr_loss_sum / len(tr_ds)
        train_acc = float(accuracy_score(tr_targets, tr_preds))

        model.eval()
        with torch.no_grad():
            val_logits = model(X_val_t)
            val_loss = float(criterion(val_logits, y_val_t).item())
            val_pred_idx = torch.argmax(val_logits, dim=1).numpy()
            val_acc = float(accuracy_score(data.y_val, val_pred_idx))
            val_f1 = float(f1_score(data.y_val, val_pred_idx, average="macro", zero_division=0))

        scheduler.step(val_loss)
        lr_now = float(optimizer.param_groups[0]["lr"])
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "train_acc": train_acc,
                "val_acc": val_acc,
                "val_macro_f1": val_f1,
                "lr": lr_now,
            }
        )

        # Checkpoint selection based on validation loss with macro-F1 tie-break
        if val_loss < best_val_loss - 1e-4:
            best_val_loss = val_loss
            best_val_f1 = val_f1
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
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

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        val_logits_np = model(X_val_t).numpy()
        te_logits_np = model(X_te_t).numpy()

    temp = calibrate_temperature_from_logits(val_logits_np, data.y_val)
    te_probs = softmax(te_logits_np / temp, axis=1)
    te_pred_idx = np.argmax(te_probs, axis=1)
    test_metrics = evaluate_predictions(data.y_te_str, te_pred_idx, data.label_encoder)

    print(f"\nDNN Held-Out Test (best_epoch={best_epoch}, temp={temp:.3f}):")
    print(f"  Accuracy={test_metrics['accuracy']:.4f} | Macro F1={test_metrics['macro_f1']:.4f}")
    print(classification_report(data.y_te_str, data.label_encoder.inverse_transform(te_pred_idx), zero_division=0))

    model_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": best_state,
            "input_dim": int(data.X_pool_tr.shape[1]),
            "num_classes": len(data.classes),
            "hidden_dims": [128, 64],
            "dropout": 0.35,
            "temperature": float(temp),
        },
        weights_path,
    )
    joblib.dump(data.pooled_scaler, model_dir / "scaler.joblib")
    joblib.dump(data.label_encoder, model_dir / "label_encoder.joblib")
    save_feature_metadata(model_dir / "feature_metadata.json", FEATURE_CONFIG_MFCC_39)

    chart_paths = plot_training_history(history, "DNN (39-dim Pooled MFCC)", FIGURES_DIR, "dnn", best_epoch=best_epoch)

    meta = {
        "model_key": "dnn_mfcc_39",
        "display_name": "DNN (39-dim MFCC Pooled)",
        "model_family": "pytorch_dnn",
        "framework": "PyTorch",
        "dataset": "emodb",
        "language": "deu",
        "feature_config": FEATURE_CONFIG_MFCC_39,
        "input_dim": int(data.X_pool_tr.shape[1]),
        "classes": data.classes,
        "train_samples": int(len(data.y_tr)),
        "val_samples": int(len(data.y_val)),
        "test_samples": int(len(data.y_te)),
        "speaker_disjoint": True,
        "best_epoch": int(best_epoch),
        "best_val_loss": float(best_val_loss),
        "best_val_macro_f1": float(best_val_f1),
        "calibrated_temperature": float(temp),
        "epochs_trained": len(history),
        "history": history,
        "chart_paths": chart_paths,
        "test_metrics": test_metrics,
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    (METRICS_DIR / "dnn_metrics.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())

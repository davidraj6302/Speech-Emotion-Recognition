
from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier

from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix
)

from src_features import extract_features
from dataset_utils import load_emodb_split, TRAIN_TABLE, TEST_TABLE


ROOT = Path(__file__).resolve().parent


def make_xy(rows, name):
    X, y, groups = [], [], []

    for i, (path, label) in enumerate(rows, 1):
        try:
            X.append(extract_features(audio_path=path))
            y.append(label)

            # EmoDB speaker ID is the first two filename characters.
            groups.append(Path(path).stem[:2])

        except Exception as e:
            warnings.warn(f"Skipped {path}: {e}")

        if i % 50 == 0:
            print(f"{name}: {i}/{len(rows)}")

    if not X:
        raise RuntimeError(f"No usable {name} audio samples.")

    return (
        np.vstack(X),
        np.asarray(y),
        np.asarray(groups)
    )


def main():

    (ROOT / "models").mkdir(exist_ok=True)
    (ROOT / "reports").mkdir(exist_ok=True)

    print("Loading official EmoDB train/test tables...")

    train_rows = load_emodb_split(
        ROOT / "data" / "emodb", TRAIN_TABLE
    )

    test_rows = load_emodb_split(
        ROOT / "data" / "emodb", TEST_TABLE
    )

    Xtr, ytr, groups = make_xy(train_rows, "Train")
    Xte, yte, _ = make_xy(test_rows, "Test")

    print("\nTraining samples:", len(ytr))
    print("Test samples:", len(yte))
    print("Training speakers:", len(np.unique(groups)))

    if len(np.unique(groups)) < 4:
        raise RuntimeError(
            "At least four training speakers are needed "
            "for 4-fold GroupKFold."
        )

    cv = GroupKFold(n_splits=4)

    models = {
        "SVM": (
            Pipeline([
                ("scale", StandardScaler()),
                ("clf", SVC(
                    probability=True,
                    class_weight="balanced",
                    random_state=42
                ))
            ]),
            {
                "clf__C": [1, 10, 30],
                "clf__gamma": ["scale", "auto"],
                "clf__kernel": ["rbf"]
            }
        ),

        "Random Forest": (
            RandomForestClassifier(
                class_weight="balanced",
                random_state=42,
                n_jobs=-1
            ),
            {
                "n_estimators": [300, 500],
                "max_depth": [None, 20],
                "min_samples_leaf": [1, 2]
            }
        )
    }

    results = []
    fitted = {}

    labels = sorted(set(ytr) | set(yte))

    for name, (model, params) in models.items():

        print(f"\nCross-validating {name}...")

        search = GridSearchCV(
            estimator=model,
            param_grid=params,
            scoring="f1_macro",
            cv=cv,
            n_jobs=-1,
            refit=True,
            verbose=1
        )

        search.fit(Xtr, ytr, groups=groups)

        best_model = search.best_estimator_
        fitted[name] = best_model

        # Official test evaluation happens only after model selection.
        pred = best_model.predict(Xte)

        p, r, f, _ = precision_recall_fscore_support(
            yte,
            pred,
            average="macro",
            zero_division=0
        )

        accuracy = accuracy_score(yte, pred)

        results.append({
            "model": name,
            "cv_macro_f1": search.best_score_,
            "accuracy": accuracy,
            "macro_precision": p,
            "macro_recall": r,
            "macro_f1": f
        })

        print("\nBest parameters:", search.best_params_)
        print("CV macro F1:", round(search.best_score_, 4))
        print("\nOfficial test classification report:")

        print(classification_report(
            yte,
            pred,
            labels=labels,
            zero_division=0
        ))

        cm = confusion_matrix(
            yte,
            pred,
            labels=labels
        )

        plt.figure(figsize=(8, 6))

        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=labels,
            yticklabels=labels
        )

        plt.xlabel("Predicted")
        plt.ylabel("Actual")
        plt.title(f"{name} — EmoDB test")
        plt.tight_layout()

        filename = name.lower().replace(" ", "_")

        plt.savefig(
            ROOT / "reports" / f"confusion_{filename}.png",
            dpi=160
        )

        plt.close()

        joblib.dump(
            best_model,
            ROOT / "models" / f"{filename}.joblib"
        )

    # Select model using training-only cross-validation score.
    df = pd.DataFrame(results).sort_values(
        "cv_macro_f1",
        ascending=False
    )

    df.to_csv(
        ROOT / "reports" / "model_comparison.csv",
        index=False
    )

    print("\nFinal model comparison:")
    print(df.to_string(index=False))

    best = str(df.iloc[0]["model"])

    joblib.dump(
        fitted[best],
        ROOT / "models" / "best_model.joblib"
    )

    metadata = {
        "selected_model": best,
        "labels": labels,
        "sample_rate": 16000,
        "train_samples": len(ytr),
        "test_samples": len(yte),
        "metrics": results
    }

    (ROOT / "models" / "metadata.json").write_text(
        json.dumps(metadata, indent=2)
    )

    print("\nSaved best model:", best)
    print("Training and evaluation completed.")


if __name__ == "__main__":
    main()

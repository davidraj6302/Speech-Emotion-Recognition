from pathlib import Path
import joblib
import numpy as np

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from dataset_utils import load_custom_manifest
from src_features import extract_features

ROOT = Path(__file__).resolve().parent

def main():
    rows = load_custom_manifest(ROOT / "data" / "custom_audio" / "labels.csv")

    X = np.array([extract_features(audio_path=p) for p, _ in rows])
    y = np.array([label for _, label in rows])

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("svm", SVC(
            kernel="rbf",
            C=1,
            gamma="scale",
            class_weight="balanced"
        ))
    ])

    loo = LeaveOneOut()
    predictions = cross_val_predict(model, X, y, cv=loo)

    print("\nENGLISH SPEECH EXPERIMENT")
    print("------------------------")
    print("Total recordings:", len(y))
    print("Feature dimensions:", X.shape[1])
    print("Leave-one-out accuracy:", round(accuracy_score(y, predictions) * 100, 2), "%")

    print("\nClassification report:")
    print(classification_report(y, predictions, zero_division=0))

    print("\nConfusion matrix:")
    print(confusion_matrix(y, predictions, labels=["anger", "happiness", "sadness"]))

    model.fit(X, y)

    output = ROOT / "models" / "english_experimental_model.joblib"
    joblib.dump(model, output)

    print("\nEnglish experimental model saved:", output)

if __name__ == "__main__":
    main()


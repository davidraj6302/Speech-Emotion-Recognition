"""Random Forest classifier wrapper for SER using static-13 or 39-dim pooled MFCC features."""

from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler

from config.settings import RANDOM_SEED


def train_random_forest_classifier(
    X_train: np.ndarray,
    y_train: np.ndarray,
    groups: np.ndarray,
    n_splits: int = 5,
) -> Tuple[Pipeline, LabelEncoder, Dict[str, Any]]:
    """Tune and fit a balanced Random Forest using speaker-disjoint GroupKFold.

    Includes a StandardScaler inside the training-only Pipeline for uniform interface
    (scale-invariant for trees, fitted strictly on training folds).
    """
    le = LabelEncoder()
    y_enc = le.fit_transform(y_train)

    pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "clf",
                RandomForestClassifier(
                    class_weight="balanced",
                    random_state=RANDOM_SEED,
                    n_jobs=-1,
                ),
            ),
        ]
    )

    param_grid = {
        "clf__n_estimators": [200, 400, 600],
        "clf__max_depth": [None, 15, 25],
        "clf__min_samples_leaf": [1, 2, 4],
    }

    n_groups = len(np.unique(groups))
    cv = GroupKFold(n_splits=min(n_splits, n_groups))

    search = GridSearchCV(
        estimator=pipe,
        param_grid=param_grid,
        scoring="f1_macro",
        cv=cv,
        n_jobs=-1,
        refit=True,
        return_train_score=True,
    )
    search.fit(X_train, y_enc, groups=groups)

    cv_summary = {
        "best_params": dict(search.best_params_),
        "best_cv_macro_f1": float(search.best_score_),
        "cv_results": [
            {
                "params": {k: (str(v) if not isinstance(v, (int, float)) else v) for k, v in p.items()},
                "mean_val_f1": float(m_te),
                "std_val_f1": float(s_te),
                "mean_train_f1": float(m_tr),
            }
            for p, m_te, s_te, m_tr in zip(
                search.cv_results_["params"],
                search.cv_results_["mean_test_score"],
                search.cv_results_["std_test_score"],
                search.cv_results_["mean_train_score"],
            )
        ],
    }

    return search.best_estimator_, le, cv_summary

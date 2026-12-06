"""Class-conditional Gaussian HMM sequence classifier over 39-dim MFCC frames."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import joblib
import numpy as np
from hmmlearn.hmm import GaussianHMM
from scipy.special import softmax
from sklearn.preprocessing import StandardScaler

from config.settings import RANDOM_SEED


class EmotionGaussianHMM:
    """Supervised sequence classifier using one GaussianHMM per emotion class.

    Sequences are frame-level 39-dim MFCC matrices of variable length (T_i, 39).
    Frame features are standardized using a StandardScaler fit strictly on training frames.
    Utterance classification uses length-normalized log-likelihoods across class HMMs
    with validation-calibrated temperature scaling.
    """

    def __init__(
        self,
        n_states: int = 4,
        covariance_type: str = "diag",
        n_iter: int = 60,
        min_covar: float = 1e-3,
        temperature: float = 1.0,
        random_state: int = RANDOM_SEED,
    ) -> None:
        self.n_states = int(n_states)
        self.covariance_type = covariance_type
        self.n_iter = int(n_iter)
        self.min_covar = float(min_covar)
        self.temperature = float(temperature)
        self.random_state = int(random_state)
        self.scaler = StandardScaler()
        self.class_hmms: Dict[str, GaussianHMM] = {}
        self.classes_: List[str] = []
        self.class_log_priors_: Dict[str, float] = {}

    def fit(self, sequences: Sequence[np.ndarray], labels: Sequence[str]) -> "EmotionGaussianHMM":
        """Fit scaler and one GaussianHMM per emotion class on training sequences only."""
        if len(sequences) != len(labels) or len(sequences) == 0:
            raise ValueError("sequences and labels must be non-empty and equal length.")

        all_frames = np.vstack([np.asarray(s, dtype=np.float64) for s in sequences])
        self.scaler.fit(all_frames)

        self.classes_ = sorted(set(str(l) for l in labels))
        self.class_hmms = {}
        self.class_log_priors_ = {}
        n_total = len(labels)

        for cls in self.classes_:
            cls_seqs = [
                self.scaler.transform(np.asarray(s, dtype=np.float64))
                for s, l in zip(sequences, labels)
                if str(l) == cls
            ]
            lengths = [len(s) for s in cls_seqs]
            X_cls = np.vstack(cls_seqs)

            # Cap states if total frames for a rare class are small
            eff_states = max(2, min(self.n_states, max(2, min(lengths) // 2)))
            hmm = GaussianHMM(
                n_components=eff_states,
                covariance_type=self.covariance_type,
                n_iter=self.n_iter,
                min_covar=self.min_covar,
                random_state=self.random_state,
            )
            hmm.fit(X_cls, lengths=lengths)
            self.class_hmms[cls] = hmm
            self.class_log_priors_[cls] = float(np.log(len(cls_seqs) / n_total))

        return self

    def score_sequences(self, sequences: Sequence[np.ndarray]) -> np.ndarray:
        """Compute length-normalized log-likelihood matrix of shape (n_samples, n_classes)."""
        if not self.class_hmms:
            raise RuntimeError("EmotionGaussianHMM is not fitted.")

        scores = np.zeros((len(sequences), len(self.classes_)), dtype=np.float64)
        for i, seq in enumerate(sequences):
            X = self.scaler.transform(np.asarray(seq, dtype=np.float64))
            n_frames = max(1, len(X))
            for j, cls in enumerate(self.classes_):
                try:
                    ll = self.class_hmms[cls].score(X) / float(n_frames)
                except Exception:
                    ll = -1e6
                scores[i, j] = ll
        return scores

    def predict_proba(self, sequences: Sequence[np.ndarray]) -> np.ndarray:
        """Return temperature-scaled normalized likelihood scores across emotion classes."""
        ll_scores = self.score_sequences(sequences)
        scaled = ll_scores / max(1e-6, self.temperature)
        return softmax(scaled, axis=1)

    def predict(self, sequences: Sequence[np.ndarray]) -> np.ndarray:
        """Predict most likely emotion class per utterance."""
        probs = self.predict_proba(sequences)
        idx = np.argmax(probs, axis=1)
        return np.asarray([self.classes_[i] for i in idx])

    def calibrate_temperature(
        self,
        val_sequences: Sequence[np.ndarray],
        val_labels: Sequence[str],
    ) -> float:
        """Fit scalar temperature on validation log-likelihoods by minimizing NLL."""
        from scipy.optimize import minimize_scalar

        ll = self.score_sequences(val_sequences)
        cls_to_idx = {c: i for i, c in enumerate(self.classes_)}
        y_idx = np.asarray([cls_to_idx[str(l)] for l in val_labels], dtype=int)

        def nll(temp: float) -> float:
            probs = softmax(ll / temp, axis=1)
            probs = np.clip(probs, 1e-12, 1.0)
            return float(-np.mean(np.log(probs[np.arange(len(y_idx)), y_idx])))

        res = minimize_scalar(nll, bounds=(0.1, 20.0), method="bounded")
        self.temperature = float(res.x) if res.success else 1.0
        return self.temperature

    def get_transition_summary(self) -> Dict[str, List[List[float]]]:
        """Return learned state transition matrices per emotion class."""
        return {cls: hmm.transmat_.tolist() for cls, hmm in self.class_hmms.items()}

    def save(self, model_dir: Path) -> Path:
        out_dir = Path(model_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / "hmm_model.joblib"
        joblib.dump(self, path)
        return path

    @classmethod
    def load(cls, path: Path) -> "EmotionGaussianHMM":
        return joblib.load(path)

"""Estimator for miner #03 -- L2 logistic regression over behavioral ratios.

Model identity (published in the manifest; overridable via .env):
    family : logistic-behavioral-ratios
A StandardScaler + L2 LogisticRegression pipeline. The features are already a
compact, low-dimensional description of a player's decision distribution, so a
well-regularized linear decision boundary in standardized ratio-space separates
the flatter, more mechanical bot distributions from human play while staying
robust to the validator's windowed / coarsened action payload. Scaling and the
linear estimator are held inside the Detector so the whole object pickles.
"""

from __future__ import annotations

from typing import Any, Dict

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# --- Manifest identity defaults (env POKER44_MODEL_* overrides these) --------
MODEL_NAME = "poker44-logreg-ratios-detector"
MODEL_VERSION = "1.0"
FRAMEWORK = "scikit-learn-logistic-regression"
MODEL_NOTES = "L2 logistic regression over standardized action-type ratio, entropy, aggression and line-transition features."
TRAINING_DATA_STATEMENT = (
    "Trained only on the public Poker44 benchmark (/api/v1/benchmark) labeled chunk batches; "
    "retrained automatically on new daily releases."
)
PRIVATE_DATA_ATTESTATION = "No validator-private evaluation data is used for training; only public benchmark releases."
DATA_ATTESTATION = "Features derive solely from miner-visible hand payloads; no hole cards, boards, or outcomes are used."


class Detector:
    MODEL_FAMILY = "logistic-behavioral-ratios"

    def __init__(self) -> None:
        self.pipeline = Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        C=0.25,
                        class_weight="balanced",
                        solver="lbfgs",
                        max_iter=5000,
                        random_state=3,
                    ),
                ),
            ]
        )
        self._fitted = False

    @property
    def is_fitted(self) -> bool:
        return self._fitted

    def fit(self, X: np.ndarray, y: np.ndarray) -> Dict[str, Any]:
        X = np.nan_to_num(np.asarray(X, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
        y = np.asarray(y, dtype=int)
        self.pipeline.fit(X, y)
        self._fitted = True
        return {"n": int(len(y)), "family": self.MODEL_FAMILY}

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X = np.nan_to_num(np.asarray(X, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
        proba = self.pipeline.predict_proba(X)
        classes = list(self.pipeline.named_steps["clf"].classes_)
        idx = classes.index(1) if 1 in classes else (len(classes) - 1)
        return np.asarray(proba[:, idx], dtype=float)

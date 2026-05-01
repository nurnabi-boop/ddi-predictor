"""
Random Forest model for Drug-Drug Interaction prediction.

The RF operates on pair-level molecular features (Hadamard product +
absolute difference + union of Morgan fingerprints) and outputs both
a binary dangerous/safe label and a danger probability score.

Advantages over GNN
-------------------
• Works without a pre-built drug graph (fully inductive)
• Interpretable feature importances
• No GPU required
• Robust on small datasets
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)


class DDIRandomForest:
    """
    Sklearn-based RF pipeline for DDI binary classification.

    The pipeline is:
        pair features  →  StandardScaler  →  RandomForest  →  Platt calibration

    Calibration with CalibratedClassifierCV (sigmoid / Platt scaling) converts
    raw RF vote fractions into well-calibrated probabilities, which is
    especially important for imbalanced datasets.
    """

    def __init__(
        self,
        n_estimators:  int   = 300,
        max_depth:     Optional[int] = None,
        min_samples_leaf: int = 2,
        class_weight:  str   = "balanced",
        calibration:   str   = "sigmoid",   # "sigmoid" | "isotonic" | None
        random_state:  int   = 42,
    ):
        self.scaler = StandardScaler()

        base_rf = RandomForestClassifier(
            n_estimators      = n_estimators,
            max_depth         = max_depth,
            min_samples_leaf  = min_samples_leaf,
            class_weight      = class_weight,
            n_jobs            = -1,
            random_state      = random_state,
        )

        if calibration:
            self.model = CalibratedClassifierCV(
                base_rf,
                cv      = min(5, 3),   # use 3-fold for small datasets
                method  = calibration,
            )
        else:
            self.model = base_rf

        self.is_fitted    = False
        self.feature_size: Optional[int] = None
        self.classes_     = np.array([0, 1])

    # ── Training ──────────────────────────────────────────────────────────────

    def fit(self, X: np.ndarray, y: np.ndarray) -> "DDIRandomForest":
        """
        Fit the scaler + RF on pair features.

        Parameters
        ----------
        X : (N, 3*fp_size) – output of utils.features.make_pair_features
        y : (N,)           – binary labels (0=safe, 1=dangerous)
        """
        self.feature_size = X.shape[1]
        X_scaled = self.scaler.fit_transform(X)
        self.model.fit(X_scaled, y)
        self.is_fitted = True
        logger.info("RF fitted on %d samples, %d features.", X.shape[0], X.shape[1])
        return self

    # ── Inference ─────────────────────────────────────────────────────────────

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Return class probabilities.

        Returns
        -------
        (N, 2) array where column 1 = P(dangerous).
        """
        self._assert_fitted()
        X_scaled = self.scaler.transform(X)
        return self.model.predict_proba(X_scaled)

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        """Binary predictions using a custom threshold."""
        proba = self.predict_proba(X)[:, 1]
        return (proba >= threshold).astype(int)

    def predict_pair(
        self,
        fp1: np.ndarray,
        fp2: np.ndarray,
        threshold: float = 0.5,
    ) -> Dict:
        """
        Predict interaction for a single drug pair.

        Returns a dict with probability and binary label.
        """
        from utils.features import make_pair_features
        feat  = make_pair_features(fp1, fp2).reshape(1, -1)
        proba = self.predict_proba(feat)[0, 1]
        return {
            "danger_probability": float(proba),
            "is_dangerous":       bool(proba >= threshold),
        }

    # ── Feature importances ───────────────────────────────────────────────────

    @property
    def feature_importances_(self) -> Optional[np.ndarray]:
        """Return importances from the underlying RF (if uncalibrated)."""
        rf = self._base_rf
        return rf.feature_importances_ if rf is not None else None

    @property
    def _base_rf(self) -> Optional[RandomForestClassifier]:
        if isinstance(self.model, RandomForestClassifier):
            return self.model
        if isinstance(self.model, CalibratedClassifierCV):
            # Extract from first calibrated estimator
            try:
                return self.model.calibrated_classifiers_[0].estimator
            except (AttributeError, IndexError):
                return None
        return None

    # ── Persistence ───────────────────────────────────────────────────────────

    def save(self, path: Path) -> None:
        import joblib
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)
        logger.info("RF model saved → %s", path)

    @classmethod
    def load(cls, path: Path) -> "DDIRandomForest":
        import joblib
        model = joblib.load(path)
        logger.info("RF model loaded ← %s", path)
        return model

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _assert_fitted(self) -> None:
        if not self.is_fitted:
            raise RuntimeError("Model is not fitted yet. Call .fit() first.")

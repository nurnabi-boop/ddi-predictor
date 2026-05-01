"""
Train the Random Forest DDI model and evaluate on a hold-out split.

Run
---
    python -m training.train_rf

Outputs
-------
    saved_models/rf_model.joblib
    saved_models/rf_metadata.json
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    roc_auc_score,
    average_precision_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score

# ── Allow running from project root ──────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data.dataset import DrugCatalogue, load_interactions, build_rf_dataset
from models.rf_model import DDIRandomForest

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")
logger = logging.getLogger(__name__)

SAVE_DIR = Path(__file__).resolve().parent.parent / "saved_models"


def train_rf(
    test_size:  float = 0.2,
    random_seed: int  = 42,
) -> DDIRandomForest:
    # ── Data ─────────────────────────────────────────────────────────────────
    catalogue    = DrugCatalogue()
    interactions = load_interactions()
    X, y         = build_rf_dataset(catalogue, interactions)

    logger.info("Dataset: %d samples | %d positive | %d negative",
                len(y), y.sum(), (y == 0).sum())

    # ── Train / test split ────────────────────────────────────────────────────
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_seed
    )

    # ── Fit ───────────────────────────────────────────────────────────────────
    rf = DDIRandomForest(n_estimators=300, calibration="sigmoid", random_state=random_seed)
    rf.fit(X_train, y_train)

    # ── Evaluate ──────────────────────────────────────────────────────────────
    proba_test = rf.predict_proba(X_test)[:, 1]
    y_pred     = (proba_test >= 0.5).astype(int)

    acc     = accuracy_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, proba_test)
    avg_pr  = average_precision_score(y_test, proba_test)

    logger.info("─── Test-set metrics ───")
    logger.info("  Accuracy        : %.4f", acc)
    logger.info("  ROC-AUC         : %.4f", roc_auc)
    logger.info("  Avg Precision   : %.4f", avg_pr)
    logger.info("\n%s", classification_report(y_test, y_pred,
                                              target_names=["safe", "dangerous"]))

    # ── Cross-validated AUC ───────────────────────────────────────────────────
    from models.rf_model import DDIRandomForest as _RF
    cv_rf   = _RF(n_estimators=200, calibration=None, random_state=random_seed)
    cv_rf.fit(X, y)   # refit base (non-calibrated) for sklearn CV
    skf     = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_seed)
    cv_aucs = cross_val_score(
        cv_rf._base_rf, cv_rf.scaler.transform(X), y,
        cv=skf, scoring="roc_auc"
    )
    logger.info("5-fold CV ROC-AUC: %.4f ± %.4f", cv_aucs.mean(), cv_aucs.std())

    # ── Save ──────────────────────────────────────────────────────────────────
    SAVE_DIR.mkdir(parents=True, exist_ok=True)
    rf.save(SAVE_DIR / "rf_model.joblib")

    metadata = {
        "model_type":      "RandomForest",
        "n_estimators":    300,
        "calibration":     "sigmoid",
        "fp_size":         1024,
        "pair_feature_size": X.shape[1],
        "n_drugs":         len(catalogue),
        "n_train_samples": len(X_train),
        "test_accuracy":   round(acc, 4),
        "test_roc_auc":    round(roc_auc, 4),
        "test_avg_pr":     round(avg_pr, 4),
        "cv_roc_auc_mean": round(float(cv_aucs.mean()), 4),
        "cv_roc_auc_std":  round(float(cv_aucs.std()), 4),
    }
    with open(SAVE_DIR / "rf_metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)
    logger.info("Metadata saved → %s/rf_metadata.json", SAVE_DIR)

    return rf


if __name__ == "__main__":
    train_rf()

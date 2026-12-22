"""
Credit risk evaluation metrics: AUC, KS, Brier, calibration helpers.

Author: Krishn Patel
M.Sc. Mathematics, 2025 to 2027
Department of Mathematics, IIT Bombay
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def ks_statistic(y_true, y_prob) -> float:
    """Kolmogorov Smirnov statistic between default and non default score CDFs."""
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob).astype(float)
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    return float(np.max(np.abs(tpr - fpr)))


def best_f1_threshold(y_true, y_prob) -> float:
    """Pick probability cutoff that maximizes F1 on the given labels."""
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob).astype(float)
    candidates = np.unique(np.quantile(y_prob, np.linspace(0.05, 0.95, 37)))
    best_t, best_f1 = 0.5, -1.0
    for t in candidates:
        pred = (y_prob >= t).astype(int)
        f1 = f1_score(y_true, pred, zero_division=0)
        if f1 > best_f1:
            best_f1, best_t = f1, float(t)
    return best_t


def evaluate_pd(y_true, y_prob, threshold: float | None = None) -> dict[str, float]:
    """Standard PD model metrics including KS and Brier."""
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob).astype(float)
    if threshold is None:
        threshold = best_f1_threshold(y_true, y_prob)
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "ks": ks_statistic(y_true, y_prob),
        "average_precision": float(average_precision_score(y_true, y_prob)),
        "brier": float(brier_score_loss(y_true, y_prob)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "threshold": float(threshold),
    }


def calibration_table(y_true, y_prob, n_bins: int = 10) -> pd.DataFrame:
    """Reliability table for probability calibration plots."""
    frac_pos, mean_pred = calibration_curve(
        np.asarray(y_true).astype(int),
        np.asarray(y_prob).astype(float),
        n_bins=n_bins,
        strategy="quantile",
    )
    return pd.DataFrame({"mean_predicted": mean_pred, "frac_positive": frac_pos})


def gini_from_auc(auc: float) -> float:
    """Gini coefficient from ROC AUC."""
    return float(2 * auc - 1)

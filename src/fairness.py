"""
Segment monitoring helpers framed as fairness style checks.

Author: Krishn Patel
M.Sc. Mathematics, 2025 to 2027
Department of Mathematics, IIT Bombay

These checks compare PD, approval, and default rates across income bands and
region proxies for model monitoring. They are not a legal fairness determination.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.metrics_utils import evaluate_pd


def segment_report(
    df: pd.DataFrame,
    y_true,
    y_prob,
    segment_col: str,
    score: np.ndarray | None = None,
    approve_threshold_prob: float = 0.12,
) -> pd.DataFrame:
    """
    Per segment PD metrics and approval rates.

    Approval uses a probability cutoff (reject if PD >= threshold). Score based
    approval can be layered by the caller when score is supplied.
    """
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob).astype(float)
    segments = df[segment_col].astype(str).values

    rows = []
    for seg in sorted(pd.unique(segments)):
        mask = segments == seg
        if mask.sum() < 30:
            continue
        m = evaluate_pd(y_true[mask], y_prob[mask])
        approved = y_prob[mask] < approve_threshold_prob
        rows.append(
            {
                "segment_type": segment_col,
                "segment": seg,
                "n": int(mask.sum()),
                "default_rate": float(y_true[mask].mean()),
                "mean_pd": float(y_prob[mask].mean()),
                "roc_auc": m["roc_auc"] if y_true[mask].sum() not in (0, mask.sum()) else float("nan"),
                "ks": m["ks"] if y_true[mask].sum() not in (0, mask.sum()) else float("nan"),
                "brier": m["brier"],
                "approval_rate": float(approved.mean()),
                "default_rate_approved": float(y_true[mask][approved].mean()) if approved.any() else float("nan"),
            }
        )
    return pd.DataFrame(rows)


def disparity_summary(report: pd.DataFrame, metric: str = "approval_rate") -> dict:
    """Summarize max vs min segment gap for a monitoring metric."""
    if report.empty or metric not in report.columns:
        return {}
    vals = report[metric].dropna()
    if vals.empty:
        return {}
    return {
        "metric": metric,
        "min_segment": str(report.loc[vals.idxmin(), "segment"]),
        "max_segment": str(report.loc[vals.idxmax(), "segment"]),
        "min_value": float(vals.min()),
        "max_value": float(vals.max()),
        "absolute_gap": float(vals.max() - vals.min()),
        "ratio_max_over_min": float(vals.max() / max(vals.min(), 1e-9)),
    }

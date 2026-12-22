"""
Portfolio expected loss and cutoff optimization helpers.

Author: Krishn Patel
M.Sc. Mathematics, 2025 to 2027
Department of Mathematics, IIT Bombay
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import LGD


def expected_loss(pd_prob, exposure, lgd: float = LGD) -> np.ndarray:
    """EL = PD * LGD * EAD for each account."""
    pd_prob = np.asarray(pd_prob, dtype=float)
    exposure = np.asarray(exposure, dtype=float)
    return pd_prob * lgd * exposure


def cutoff_frontier(
    y_true,
    y_prob,
    exposure,
    score: np.ndarray | None = None,
    lgd: float = LGD,
    cutoffs: np.ndarray | None = None,
) -> pd.DataFrame:
    """
    Sweep score or probability cutoffs and report approval rate, default rate among
    approved, portfolio EL, and capital style loss impact.
    """
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob).astype(float)
    exposure = np.asarray(exposure).astype(float)
    ranking = score if score is not None else -y_prob  # higher score = safer

    if cutoffs is None:
        cutoffs = np.quantile(ranking, np.linspace(0.05, 0.95, 19))

    rows = []
    total_el = float(expected_loss(y_prob, exposure, lgd=lgd).sum())
    for c in cutoffs:
        approved = ranking >= c
        n_app = int(approved.sum())
        if n_app == 0:
            continue
        def_rate = float(y_true[approved].mean())
        el_approved = float(expected_loss(y_prob[approved], exposure[approved], lgd=lgd).sum())
        el_rejected = float(expected_loss(y_prob[~approved], exposure[~approved], lgd=lgd).sum())
        approval_rate = n_app / len(y_true)
        # Loss avoided by rejecting risky accounts (approx)
        loss_avoided = total_el - el_approved
        rows.append(
            {
                "cutoff": float(c),
                "approval_rate": float(approval_rate),
                "n_approved": n_app,
                "default_rate_approved": def_rate,
                "el_approved": el_approved,
                "el_rejected": el_rejected,
                "portfolio_el_if_all": total_el,
                "loss_avoided_by_rejects": float(loss_avoided),
                "mean_exposure_approved": float(exposure[approved].mean()),
                "total_exposure_approved": float(exposure[approved].sum()),
            }
        )
    return pd.DataFrame(rows)


def recommend_cutoff(frontier: pd.DataFrame, max_default_rate: float = 0.08) -> dict:
    """Pick highest approval rate subject to approved default rate constraint."""
    feasible = frontier[frontier["default_rate_approved"] <= max_default_rate]
    if feasible.empty:
        # Fall back to lowest approved default rate
        best = frontier.loc[frontier["default_rate_approved"].idxmin()]
    else:
        best = feasible.loc[feasible["approval_rate"].idxmax()]
    return best.to_dict()


def capital_style_impact(
    frontier: pd.DataFrame,
    baseline_approval: float = 0.70,
) -> dict:
    """Compare EL at a baseline approval rate versus recommended policies."""
    if frontier.empty:
        return {}
    # Closest row to baseline approval
    idx = (frontier["approval_rate"] - baseline_approval).abs().idxmin()
    base = frontier.loc[idx]
    # Policy that maximizes loss avoided subject to approval >= 0.5
    cand = frontier[frontier["approval_rate"] >= 0.50]
    if cand.empty:
        cand = frontier
    best = cand.loc[cand["loss_avoided_by_rejects"].idxmax()]
    return {
        "baseline_approval_rate": float(base["approval_rate"]),
        "baseline_el_approved": float(base["el_approved"]),
        "baseline_default_rate": float(base["default_rate_approved"]),
        "alt_approval_rate": float(best["approval_rate"]),
        "alt_el_approved": float(best["el_approved"]),
        "alt_default_rate": float(best["default_rate_approved"]),
        "el_reduction": float(base["el_approved"] - best["el_approved"]),
        "el_reduction_pct": float(
            (base["el_approved"] - best["el_approved"]) / max(base["el_approved"], 1e-9)
        ),
    }

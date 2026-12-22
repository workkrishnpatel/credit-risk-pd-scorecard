"""
Weight of Evidence and Information Value utilities for PD scorecards.

Author: Krishn Patel
M.Sc. Mathematics, 2025 to 2027
Department of Mathematics, IIT Bombay
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


EPS = 1e-6


@dataclass
class BinSpec:
    """Binning specification for one feature."""

    feature: str
    kind: str  # "numeric" or "categorical"
    edges: list[float] | None = None
    categories: list[str] | None = None


def _safe_woe(good: float, bad: float, good_total: float, bad_total: float) -> float:
    dist_good = max(good / max(good_total, EPS), EPS)
    dist_bad = max(bad / max(bad_total, EPS), EPS)
    return float(np.log(dist_good / dist_bad))


def bin_numeric(series: pd.Series, n_bins: int = 5, edges: list[float] | None = None) -> tuple[pd.Series, list[float]]:
    """Quantile bin a numeric series; reuse edges when provided."""
    s = series.astype(float)
    if edges is None:
        qs = np.linspace(0, 1, n_bins + 1)
        edges = sorted(set(np.nanquantile(s.dropna(), qs).tolist()))
        if len(edges) < 3:
            lo, hi = float(s.min()), float(s.max())
            if lo == hi:
                hi = lo + 1.0
            edges = [lo, hi]
        # Ensure strictly increasing
        fixed = [edges[0]]
        for e in edges[1:]:
            if e <= fixed[-1]:
                fixed.append(fixed[-1] + 1e-6)
            else:
                fixed.append(e)
        edges = fixed
    labels = [f"B{i}" for i in range(len(edges) - 1)]
    binned = pd.cut(s, bins=edges, labels=labels, include_lowest=True, duplicates="drop")
    return binned.astype(str).fillna("Missing"), edges


def bin_categorical(series: pd.Series, categories: list[str] | None = None) -> tuple[pd.Series, list[str]]:
    """Map categorical values; unknown levels go to Other."""
    s = series.astype(str).fillna("Missing")
    if categories is None:
        categories = sorted(s.unique().tolist())
    known = set(categories)
    mapped = s.where(s.isin(known), other="Other")
    if "Other" not in categories:
        categories = categories + ["Other"]
    return mapped, categories


def compute_woe_iv(
    df: pd.DataFrame,
    feature: str,
    target: str,
    kind: str = "numeric",
    n_bins: int = 5,
    edges: list[float] | None = None,
    categories: list[str] | None = None,
) -> tuple[pd.DataFrame, BinSpec, float]:
    """Compute WOE table and IV for one feature."""
    if kind == "numeric":
        binned, edges = bin_numeric(df[feature], n_bins=n_bins, edges=edges)
        spec = BinSpec(feature=feature, kind="numeric", edges=edges)
    else:
        binned, categories = bin_categorical(df[feature], categories=categories)
        spec = BinSpec(feature=feature, kind="categorical", categories=categories)

    tmp = pd.DataFrame({"bin": binned, "y": df[target].astype(int)})
    bad_total = float(tmp["y"].sum())
    good_total = float(len(tmp) - bad_total)

    rows = []
    for b, g in tmp.groupby("bin", dropna=False):
        bad = float(g["y"].sum())
        good = float(len(g) - bad)
        woe = _safe_woe(good, bad, good_total, bad_total)
        dist_good = good / max(good_total, EPS)
        dist_bad = bad / max(bad_total, EPS)
        iv_part = (dist_good - dist_bad) * woe
        rows.append(
            {
                "feature": feature,
                "bin": str(b),
                "count": int(len(g)),
                "goods": good,
                "bads": bad,
                "bad_rate": bad / max(len(g), 1),
                "woe": woe,
                "iv_component": iv_part,
            }
        )
    table = pd.DataFrame(rows)
    iv = float(table["iv_component"].sum())
    table["iv"] = iv
    return table, spec, iv


def fit_woe_dictionary(
    train: pd.DataFrame,
    features_numeric: list[str],
    features_categorical: list[str],
    target: str = "target",
    n_bins: int = 5,
) -> tuple[pd.DataFrame, dict[str, BinSpec], dict[str, float]]:
    """Fit WOE tables on training data only."""
    tables = []
    specs: dict[str, BinSpec] = {}
    ivs: dict[str, float] = {}
    for f in features_numeric:
        tab, spec, iv = compute_woe_iv(train, f, target, kind="numeric", n_bins=n_bins)
        tables.append(tab)
        specs[f] = spec
        ivs[f] = iv
    for f in features_categorical:
        tab, spec, iv = compute_woe_iv(train, f, target, kind="categorical")
        tables.append(tab)
        specs[f] = spec
        ivs[f] = iv
    return pd.concat(tables, ignore_index=True), specs, ivs


def transform_woe(
    df: pd.DataFrame,
    woe_table: pd.DataFrame,
    specs: dict[str, BinSpec],
) -> pd.DataFrame:
    """Map raw features to WOE values using fitted bins."""
    out = pd.DataFrame(index=df.index)
    lookup = {
        (r.feature, r.bin): r.woe
        for r in woe_table.itertuples(index=False)
    }
    feature_means = woe_table.groupby("feature")["woe"].mean().to_dict()

    for feature, spec in specs.items():
        if spec.kind == "numeric":
            binned, _ = bin_numeric(df[feature], edges=spec.edges)
        else:
            binned, _ = bin_categorical(df[feature], categories=spec.categories)
        vals = []
        default = feature_means.get(feature, 0.0)
        for b in binned:
            vals.append(lookup.get((feature, str(b)), default))
        out[f"woe_{feature}"] = vals
    return out


def scorecard_points(
    woe_table: pd.DataFrame,
    coefficients: dict[str, float],
    intercept: float,
    pdo: float = 20.0,
    base_score: float = 600.0,
    base_odds: float = 50.0,
) -> pd.DataFrame:
    """Convert logistic WOE coefficients into scorecard points."""
    factor = pdo / np.log(2)
    offset = base_score - factor * np.log(base_odds)
    n_features = max(len(coefficients), 1)

    rows = []
    for r in woe_table.itertuples(index=False):
        coef = coefficients.get(f"woe_{r.feature}", 0.0)
        # Points = (WOE * coef + intercept/n) * factor + offset/n
        pts = (r.woe * coef + intercept / n_features) * factor + offset / n_features
        rows.append(
            {
                "feature": r.feature,
                "bin": r.bin,
                "woe": r.woe,
                "coefficient": coef,
                "points": float(pts),
                "iv": r.iv,
                "bad_rate": r.bad_rate,
                "count": r.count,
            }
        )
    return pd.DataFrame(rows)


def apply_scorecard(df_woe: pd.DataFrame, points_table: pd.DataFrame, specs: dict[str, BinSpec], raw_df: pd.DataFrame) -> pd.Series:
    """Sum scorecard points for each row."""
    # Rebuild bins from raw and look up points
    lookup = {(r.feature, r.bin): r.points for r in points_table.itertuples(index=False)}
    feature_avg = points_table.groupby("feature")["points"].mean().to_dict()
    total = np.zeros(len(raw_df), dtype=float)
    for feature, spec in specs.items():
        if spec.kind == "numeric":
            binned, _ = bin_numeric(raw_df[feature], edges=spec.edges)
        else:
            binned, _ = bin_categorical(raw_df[feature], categories=spec.categories)
        pts = np.array([lookup.get((feature, str(b)), feature_avg.get(feature, 0.0)) for b in binned])
        total += pts
    return pd.Series(total, index=raw_df.index, name="score")

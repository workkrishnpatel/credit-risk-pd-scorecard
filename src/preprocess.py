"""
Load, clean, and assemble modeling frames for PD scorecard work.

Author: Krishn Patel
M.Sc. Mathematics, 2025 to 2027
Department of Mathematics, IIT Bombay
"""

from __future__ import annotations

import pandas as pd

from src.config import APPLICATIONS_CSV, PERFORMANCE_CSV


def load_applications(path=None) -> pd.DataFrame:
    """Load loan applications CSV."""
    path = path or APPLICATIONS_CSV
    df = pd.read_csv(path, parse_dates=["application_date"])
    return df


def load_performance(path=None) -> pd.DataFrame:
    """Load monthly repayment performance CSV."""
    path = path or PERFORMANCE_CSV
    return pd.read_csv(path)


def clean_applications(df: pd.DataFrame) -> pd.DataFrame:
    """Light cleaning: clip extremes, cast categoricals, keep missing for later imputation."""
    out = df.copy()
    for col in ["employment_type", "loan_purpose", "region", "home_ownership"]:
        if col in out.columns:
            out[col] = out[col].astype("category")
    if "credit_utilization" in out.columns:
        out.loc[out["credit_utilization"] > 2.0, "credit_utilization"] = 2.0
    if "debt_to_income" in out.columns:
        out.loc[out["debt_to_income"] > 1.0, "debt_to_income"] = 1.0
    if "age" in out.columns:
        out["age"] = out["age"].clip(18, 80)
    return out


def aggregate_performance(perf: pd.DataFrame) -> pd.DataFrame:
    """Roll monthly performance into loan level repayment summary features."""
    g = perf.groupby("application_id", as_index=False).agg(
        max_dpd=("days_past_due", "max"),
        mean_dpd=("days_past_due", "mean"),
        months_observed=("month_on_book", "max"),
        total_due=("payment_due", "sum"),
        total_paid=("payment_made", "sum"),
        ever_default_90=("default_flag_90dpd", "max"),
        ending_balance=("outstanding_balance", "last"),
        n_late_months=("days_past_due", lambda s: int((s > 0).sum())),
    )
    g["payment_ratio"] = (g["total_paid"] / g["total_due"].replace(0, pd.NA)).astype(float)
    g["payment_ratio"] = g["payment_ratio"].fillna(0.0).clip(0, 2.0)
    return g


def income_band(income: pd.Series) -> pd.Series:
    """Bucket annual income into monitoring bands."""
    bins = [0, 35000, 60000, 100000, 175000, float("inf")]
    labels = ["Low", "Lower Mid", "Mid", "Upper Mid", "High"]
    return pd.cut(income.fillna(income.median()), bins=bins, labels=labels, right=False)


def build_modeling_frame(
    apps: pd.DataFrame | None = None, perf: pd.DataFrame | None = None
) -> pd.DataFrame:
    """Join applications with performance aggregates for modeling."""
    if apps is None:
        apps = clean_applications(load_applications())
    else:
        apps = clean_applications(apps)
    if perf is None:
        perf = load_performance()
    agg = aggregate_performance(perf)

    frame = apps.merge(agg, on="application_id", how="left")
    # Prefer application level default label; fall back to performance ever default
    if "defaulted" in frame.columns:
        frame["target"] = frame["defaulted"].astype(int)
    else:
        frame["target"] = frame["ever_default_90"].fillna(0).astype(int)

    frame["income_band"] = income_band(frame["income_annual"])
    frame["leverage_ratio"] = (
        frame["loan_amount"] / frame["income_annual"].replace(0, pd.NA)
    ).astype(float)
    frame["leverage_ratio"] = frame["leverage_ratio"].clip(0, 10)
    frame["bureau_missing"] = frame["bureau_score"].isna().astype(int)
    frame["utilization_missing"] = frame["credit_utilization"].isna().astype(int)

    # Impute numeric medians for modeling convenience (flags retained)
    num_impute = [
        "bureau_score",
        "credit_utilization",
        "employment_years",
        "income_annual",
        "num_open_trades",
        "months_on_file",
        "payment_ratio",
        "mean_dpd",
        "max_dpd",
        "leverage_ratio",
    ]
    for col in num_impute:
        if col in frame.columns:
            med = frame[col].median()
            frame[col] = frame[col].fillna(med)

    frame["months_observed"] = frame["months_observed"].fillna(0).astype(int)
    frame["n_late_months"] = frame["n_late_months"].fillna(0).astype(int)
    frame["ever_default_90"] = frame["ever_default_90"].fillna(0).astype(int)
    return frame

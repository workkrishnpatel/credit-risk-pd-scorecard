"""
Feature column definitions and train or test split helpers.

Author: Krishn Patel
M.Sc. Mathematics, 2025 to 2027
Department of Mathematics, IIT Bombay
"""

from __future__ import annotations

import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import RANDOM_STATE, TEST_SIZE

# Application time features only (no repayment leakage into PD at origination)
NUMERIC_FEATURES = [
    "age",
    "income_annual",
    "employment_years",
    "loan_amount",
    "loan_term_months",
    "bureau_score",
    "months_on_file",
    "num_open_trades",
    "num_delinq_24m",
    "credit_utilization",
    "debt_to_income",
    "inquiries_6m",
    "num_bankruptcies",
    "thin_file_flag",
    "leverage_ratio",
    "bureau_missing",
    "utilization_missing",
]

# Repayment aggregates are for EDA and outcome QA only, not origination PD inputs
PERFORMANCE_FEATURES = [
    "payment_ratio",
    "mean_dpd",
    "max_dpd",
    "n_late_months",
    "months_observed",
]

CATEGORICAL_FEATURES = [
    "employment_type",
    "loan_purpose",
    "region",
    "home_ownership",
    "income_band",
]

# Scorecard uses a focused, interpretable subset
SCORECARD_NUMERIC = [
    "bureau_score",
    "credit_utilization",
    "debt_to_income",
    "num_delinq_24m",
    "months_on_file",
    "inquiries_6m",
    "leverage_ratio",
    "income_annual",
    "age",
]

SCORECARD_CATEGORICAL = [
    "employment_type",
    "loan_purpose",
    "home_ownership",
    "thin_file_flag",
]


def split_train_test(frame: pd.DataFrame, target: str = "target"):
    """Stratified train or test split."""
    feature_cols = [c for c in NUMERIC_FEATURES + CATEGORICAL_FEATURES if c in frame.columns]
    keep = ["application_id"] + feature_cols + [target, "loan_amount", "region", "income_band"]
    keep = list(dict.fromkeys([c for c in keep if c in frame.columns]))
    data = frame[keep].copy()
    for c in CATEGORICAL_FEATURES:
        if c in data.columns:
            data[c] = data[c].astype(str)
    if "thin_file_flag" in data.columns:
        data["thin_file_flag"] = data["thin_file_flag"].astype(str)

    train_df, test_df = train_test_split(
        data,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=data[target],
    )
    return train_df.reset_index(drop=True), test_df.reset_index(drop=True)


def champion_xy(df: pd.DataFrame, target: str = "target"):
    """Return X, y for champion tree models."""
    cols = [c for c in NUMERIC_FEATURES + CATEGORICAL_FEATURES if c in df.columns]
    X = df[cols].copy()
    for c in CATEGORICAL_FEATURES:
        if c in X.columns:
            X[c] = X[c].astype(str)
    y = df[target].astype(int)
    return X, y

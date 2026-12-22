"""
PD scorecard logistic model and champion tree ensembles.

Author: Krishn Patel
M.Sc. Mathematics, 2025 to 2027
Department of Mathematics, IIT Bombay
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import OUTPUTS_DIR, RANDOM_STATE
from src.features import CATEGORICAL_FEATURES, NUMERIC_FEATURES
from src.metrics_utils import evaluate_pd

try:
    from xgboost import XGBClassifier

    HAS_XGB = True
except Exception:  # noqa: BLE001
    HAS_XGB = False


def make_champion_preprocessor(numeric_cols: list[str], categorical_cols: list[str]) -> ColumnTransformer:
    """Preprocessor for tree or linear champion models on raw features."""
    return ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    steps=[
                        ("impute", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler()),
                    ]
                ),
                numeric_cols,
            ),
            (
                "cat",
                Pipeline(
                    steps=[
                        ("impute", SimpleImputer(strategy="most_frequent")),
                        (
                            "onehot",
                            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                        ),
                    ]
                ),
                categorical_cols,
            ),
        ],
        remainder="drop",
    )


def build_scorecard_logistic() -> LogisticRegression:
    """Interpretable logistic on WOE features (already numeric)."""
    return LogisticRegression(
        max_iter=3000,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        solver="lbfgs",
    )


def build_gradient_boosting(numeric_cols: list[str], categorical_cols: list[str]) -> Pipeline:
    """Sklearn GradientBoosting champion style model."""
    return Pipeline(
        steps=[
            ("pre", make_champion_preprocessor(numeric_cols, categorical_cols)),
            (
                "clf",
                GradientBoostingClassifier(
                    n_estimators=150,
                    learning_rate=0.05,
                    max_depth=3,
                    subsample=0.85,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )


def build_hist_gradient_boosting(numeric_cols: list[str], categorical_cols: list[str]) -> Pipeline:
    """Fast histogram gradient boosting alternative."""
    return Pipeline(
        steps=[
            ("pre", make_champion_preprocessor(numeric_cols, categorical_cols)),
            (
                "clf",
                HistGradientBoostingClassifier(
                    max_depth=4,
                    learning_rate=0.06,
                    max_iter=180,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )


def build_xgboost(numeric_cols: list[str], categorical_cols: list[str]) -> Pipeline | None:
    """XGBoost champion when the package is available."""
    if not HAS_XGB:
        return None
    # Scale pos weight approx for ~12% default
    return Pipeline(
        steps=[
            ("pre", make_champion_preprocessor(numeric_cols, categorical_cols)),
            (
                "clf",
                XGBClassifier(
                    n_estimators=180,
                    max_depth=3,
                    learning_rate=0.05,
                    subsample=0.85,
                    colsample_bytree=0.85,
                    reg_lambda=1.0,
                    objective="binary:logistic",
                    eval_metric="auc",
                    random_state=RANDOM_STATE,
                    n_jobs=2,
                ),
            ),
        ]
    )


def fit_scorecard(
    X_woe_train: pd.DataFrame,
    y_train: pd.Series,
    X_woe_test: pd.DataFrame,
    y_test: pd.Series,
    calibrate: bool = True,
) -> tuple[Any, dict[str, float], np.ndarray, dict[str, float], float]:
    """Fit WOE logistic scorecard, optionally calibrate, return metrics and coefs."""
    base = build_scorecard_logistic()
    if calibrate:
        model: Any = CalibratedClassifierCV(base, method="isotonic", cv=3)
        model.fit(X_woe_train, y_train)
        # Coefficients from underlying uncalibrated fit on full train for scorecard points
        base.fit(X_woe_train, y_train)
        coefs = {c: float(v) for c, v in zip(X_woe_train.columns, base.coef_.ravel())}
        intercept = float(base.intercept_[0])
    else:
        model = base
        model.fit(X_woe_train, y_train)
        coefs = {c: float(v) for c, v in zip(X_woe_train.columns, model.coef_.ravel())}
        intercept = float(model.intercept_[0])

    proba = model.predict_proba(X_woe_test)[:, 1]
    metrics = evaluate_pd(y_test, proba)
    return model, metrics, proba, coefs, intercept


def fit_champion(
    model: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    calibrate: bool = True,
) -> tuple[Any, dict[str, float], np.ndarray]:
    """Fit champion pipeline with optional probability calibration."""
    if calibrate:
        # Calibrate on a clone fitted via CV wrapper around full pipeline
        calibrated = CalibratedClassifierCV(model, method="isotonic", cv=3)
        calibrated.fit(X_train, y_train)
        proba = calibrated.predict_proba(X_test)[:, 1]
        metrics = evaluate_pd(y_test, proba)
        return calibrated, metrics, proba
    model.fit(X_train, y_train)
    proba = model.predict_proba(X_test)[:, 1]
    metrics = evaluate_pd(y_test, proba)
    return model, metrics, proba


def save_model(model: Any, name: str) -> Path:
    """Persist a fitted model artifact."""
    path = OUTPUTS_DIR / name
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    return path

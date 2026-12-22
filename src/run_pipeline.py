#!/usr/bin/env python3
"""
End to end Credit Risk PD Scorecard pipeline.

Author: Krishn Patel
M.Sc. Mathematics, 2025 to 2027
Department of Mathematics, IIT Bombay
"""

from __future__ import annotations

import json
import runpy
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import (  # noqa: E402
    APPLICATIONS_CSV,
    CUTOFF_CSV,
    FEATURES_CSV,
    FIGURES_DIR,
    LGD,
    METRICS_PATH,
    OUTPUTS_DIR,
    PERFORMANCE_CSV,
    PROCESSED_DIR,
    SCORECARD_CSV,
    SEED,
    SEGMENT_CSV,
    TEST_CSV,
    TRAIN_CSV,
    WOE_TABLE_CSV,
)
from src.expected_loss import capital_style_impact, cutoff_frontier, recommend_cutoff  # noqa: E402
from src.fairness import disparity_summary, segment_report  # noqa: E402
from src.features import (  # noqa: E402
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    SCORECARD_CATEGORICAL,
    SCORECARD_NUMERIC,
    champion_xy,
    split_train_test,
)
from src.metrics_utils import gini_from_auc  # noqa: E402
from src.model import (  # noqa: E402
    HAS_XGB,
    build_gradient_boosting,
    build_xgboost,
    fit_champion,
    fit_scorecard,
    save_model,
)
from src.plots import (  # noqa: E402
    plot_bureau_score_distribution,
    plot_calibration,
    plot_correlation_heatmap,
    plot_cutoff_frontier,
    plot_default_rate_by_purpose,
    plot_el_by_cutoff_policy,
    plot_iv_bars,
    plot_ks,
    plot_missingness,
    plot_model_comparison,
    plot_roc_comparison,
    plot_scorecard_points,
    plot_segment_auc,
    plot_thin_file_default,
    plot_utilization_box,
)
from src.preprocess import build_modeling_frame, clean_applications, load_applications, load_performance  # noqa: E402
from src.woe import (  # noqa: E402
    apply_scorecard,
    fit_woe_dictionary,
    scorecard_points,
    transform_woe,
)


def ensure_raw_data() -> None:
    """Generate CSVs if missing."""
    if not APPLICATIONS_CSV.exists() or not PERFORMANCE_CSV.exists():
        runpy.run_path(str(ROOT / "data" / "raw" / "generate_data.py"), run_name="__main__")


def main() -> dict:
    """Run full PD scorecard pipeline and write artifacts."""
    np.random.seed(SEED)
    ensure_raw_data()
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    apps_raw = load_applications()
    perf = load_performance()
    apps = clean_applications(apps_raw)

    # EDA figures from raw applications
    plot_default_rate_by_purpose(apps)
    plot_bureau_score_distribution(apps)
    plot_utilization_box(apps)
    plot_missingness(apps_raw)
    plot_thin_file_default(apps)

    frame = build_modeling_frame(apps_raw, perf)
    frame.to_csv(FEATURES_CSV, index=False)

    plot_correlation_heatmap(
        frame,
        [
            "bureau_score",
            "credit_utilization",
            "debt_to_income",
            "num_delinq_24m",
            "leverage_ratio",
            "income_annual",
            "payment_ratio",
            "mean_dpd",
            "target",
        ],
    )

    train_df, test_df = split_train_test(frame)
    train_df.to_csv(TRAIN_CSV, index=False)
    test_df.to_csv(TEST_CSV, index=False)

    # Thin file flag as categorical for scorecard
    for d in (train_df, test_df):
        if "thin_file_flag" in d.columns:
            d["thin_file_flag"] = d["thin_file_flag"].astype(str)

    scorecard_num = [c for c in SCORECARD_NUMERIC if c in train_df.columns]
    scorecard_cat = [c for c in SCORECARD_CATEGORICAL if c in train_df.columns]

    woe_table, specs, ivs = fit_woe_dictionary(
        train_df,
        features_numeric=scorecard_num,
        features_categorical=scorecard_cat,
        target="target",
        n_bins=5,
    )
    woe_table.to_csv(WOE_TABLE_CSV, index=False)
    plot_iv_bars(ivs)

    X_woe_train = transform_woe(train_df, woe_table, specs)
    X_woe_test = transform_woe(test_df, woe_table, specs)
    y_train = train_df["target"].astype(int)
    y_test = test_df["target"].astype(int)

    scorecard_model, scorecard_metrics, scorecard_proba, coefs, intercept = fit_scorecard(
        X_woe_train, y_train, X_woe_test, y_test, calibrate=True
    )
    points = scorecard_points(woe_table, coefs, intercept)
    points.to_csv(SCORECARD_CSV, index=False)
    # Plot points for top IV feature
    top_feat = max(ivs, key=ivs.get)
    plot_scorecard_points(points, top_feat)

    scores_test = apply_scorecard(X_woe_test, points, specs, test_df)

    # Champion models
    X_tr, y_tr = champion_xy(train_df)
    X_te, y_te = champion_xy(test_df)
    num_cols = [c for c in NUMERIC_FEATURES if c in X_tr.columns]
    cat_cols = [c for c in CATEGORICAL_FEATURES if c in X_tr.columns]

    gb = build_gradient_boosting(num_cols, cat_cols)
    gb_model, gb_metrics, gb_proba = fit_champion(gb, X_tr, y_tr, X_te, y_te, calibrate=True)

    metrics_map = {
        "woe_logistic_scorecard": scorecard_metrics,
        "gradient_boosting": gb_metrics,
    }
    curves = {
        "WOE logistic": (y_test.values, scorecard_proba),
        "GradientBoosting": (y_te.values, gb_proba),
    }
    champion_name = "gradient_boosting"
    champion_proba = gb_proba
    champion_metrics = gb_metrics

    if HAS_XGB:
        xgb = build_xgboost(num_cols, cat_cols)
        if xgb is not None:
            xgb_model, xgb_metrics, xgb_proba = fit_champion(xgb, X_tr, y_tr, X_te, y_te, calibrate=True)
            metrics_map["xgboost"] = xgb_metrics
            curves["XGBoost"] = (y_te.values, xgb_proba)
            save_model(xgb_model, "pd_xgboost.joblib")
            if xgb_metrics["roc_auc"] >= champion_metrics["roc_auc"]:
                champion_name = "xgboost"
                champion_proba = xgb_proba
                champion_metrics = xgb_metrics

    plot_roc_comparison(curves)
    plot_ks(y_test, scorecard_proba, name="07_ks_scorecard.png", title="KS curve (WOE scorecard)")
    plot_ks(y_te, champion_proba, name="07b_ks_champion.png", title=f"KS curve ({champion_name})")
    plot_calibration(y_test, scorecard_proba, name="08_calibration_scorecard.png", title="Calibration (WOE scorecard)")
    plot_calibration(y_te, champion_proba, name="08b_calibration_champion.png", title=f"Calibration ({champion_name})")
    plot_model_comparison(metrics_map)

    # Cutoff / EL optimization on champion probabilities
    exposure = test_df["loan_amount"].astype(float).values
    frontier = cutoff_frontier(y_te, champion_proba, exposure, score=None, lgd=LGD)
    # Also score based frontier for scorecard
    frontier_score = cutoff_frontier(y_test, scorecard_proba, exposure, score=scores_test.values, lgd=LGD)
    frontier.to_csv(CUTOFF_CSV, index=False)
    frontier_score.to_csv(PROCESSED_DIR / "cutoff_frontier_scorecard.csv", index=False)
    plot_cutoff_frontier(frontier)

    rec = recommend_cutoff(frontier, max_default_rate=0.10)
    impact = capital_style_impact(frontier, baseline_approval=0.70)
    plot_el_by_cutoff_policy(impact)

    # Fairness style segment checks
    seg_income = segment_report(test_df, y_te, champion_proba, "income_band")
    seg_region = segment_report(test_df, y_te, champion_proba, "region")
    seg_all = pd.concat([seg_income, seg_region], ignore_index=True)
    seg_all.to_csv(SEGMENT_CSV, index=False)
    plot_segment_auc(seg_all)

    disp_income = disparity_summary(seg_income, "approval_rate")
    disp_region = disparity_summary(seg_region, "approval_rate")

    save_model(scorecard_model, "pd_scorecard_calibrated.joblib")
    save_model(gb_model, "pd_gradient_boosting.joblib")

    default_rate = float(frame["target"].mean())
    metrics = {
        "seed": SEED,
        "n_applications": int(len(frame)),
        "n_performance_rows": int(len(perf)),
        "default_rate": default_rate,
        "lgd": LGD,
        "models": metrics_map,
        "primary_interpretable_model": "woe_logistic_scorecard",
        "champion_model": champion_name,
        "gini_scorecard": gini_from_auc(scorecard_metrics["roc_auc"]),
        "gini_champion": gini_from_auc(champion_metrics["roc_auc"]),
        "top_iv_features": sorted(
            [{"feature": k, "iv": float(v)} for k, v in ivs.items()],
            key=lambda x: x["iv"],
            reverse=True,
        )[:10],
        "scorecard_intercept": intercept,
        "scorecard_coefficients": coefs,
        "recommended_cutoff": rec,
        "capital_style_impact": impact,
        "segment_monitoring": {
            "income_band_approval_gap": disp_income,
            "region_approval_gap": disp_region,
            "note": (
                "Segment checks are for model monitoring across income bands and region proxies. "
                "They are not a legal fairness determination and must be interpreted with policy context."
            ),
        },
        "test_size": float(len(test_df)),
        "train_size": float(len(train_df)),
    }

    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps({k: metrics[k] for k in ["default_rate", "champion_model", "models"]}, indent=2))
    print(f"Wrote {METRICS_PATH}")
    return metrics


if __name__ == "__main__":
    main()

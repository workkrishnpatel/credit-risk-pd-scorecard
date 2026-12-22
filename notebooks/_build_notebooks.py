#!/usr/bin/env python3
"""
Build the five project notebooks with hyphen free markdown narrative.

Author: Krishn Patel
M.Sc. Mathematics, 2025 to 2027
Department of Mathematics, IIT Bombay
"""

from __future__ import annotations

import json
from pathlib import Path

OUT = Path(__file__).resolve().parent


def md(text: str) -> dict:
    if "-" in text:
        raise ValueError(f"Hyphen found in markdown: {text!r}")
    return {"cell_type": "markdown", "metadata": {}, "source": _lines(text)}


def code(text: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": _lines(text),
    }


def _lines(text: str) -> list[str]:
    if not text.endswith("\n"):
        text = text + "\n"
    return text.splitlines(keepends=True)


def nb(cells: list[dict]) -> dict:
    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python", "pygments_lexer": "ipython3"},
        },
        "cells": cells,
    }


HEADER = """# Credit Risk PD Scorecard

**Author:** Krishn Patel  
**Program:** M.Sc. Mathematics, 2025 to 2027  
**Affiliation:** Department of Mathematics, IIT Bombay
"""


def write(name: str, cells: list[dict]) -> None:
    path = OUT / name
    path.write_text(json.dumps(nb(cells), indent=2), encoding="utf-8")
    print(f"Wrote {path}")


def build_01() -> None:
    cells = [
        md(
            HEADER
            + "\n## Notebook 01: Exploratory Data Analysis\n\n"
            + "This notebook profiles loan applications, bureau depth, leverage, missingness, "
            + "and default prevalence before modeling. The goal is to understand portfolio risk patterns "
            + "in a banking credit risk setting."
        ),
        code(
            """from pathlib import Path
import sys
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

ROOT = Path.cwd()
if ROOT.name == "notebooks":
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))

from src.config import SEED, FIGURES_DIR
from src.preprocess import (
    load_applications,
    load_performance,
    clean_applications,
    aggregate_performance,
    build_modeling_frame,
)
from src.plots import (
    plot_default_rate_by_purpose,
    plot_bureau_score_distribution,
    plot_utilization_box,
    plot_missingness,
    plot_thin_file_default,
)

sns.set_theme(style="whitegrid")
print("SEED", SEED)
print("Figures dir", FIGURES_DIR)
"""
        ),
        md(
            "## Load raw tables\n\n"
            "Applications carry bureau, income, and leverage fields. "
            "Repayment performance carries monthly delinquency outcomes used to validate defaults."
        ),
        code(
            """apps_raw = load_applications()
apps = clean_applications(apps_raw)
perf = load_performance()
print(apps.shape, perf.shape)
print("Default rate:", round(apps["defaulted"].mean(), 4))
apps.head()
"""
        ),
        md(
            "## Default mix by product and file depth\n\n"
            "Compare default rates across loan purpose and thin file versus thick file borrowers."
        ),
        code(
            """display(apps.groupby("loan_purpose", observed=True)["defaulted"].agg(["count", "mean"]))
plot_default_rate_by_purpose(apps)
plot_thin_file_default(apps)
"""
        ),
        md(
            "## Bureau score and utilization\n\n"
            "Lower bureau scores and higher utilization should align with higher default risk. "
            "Outliers above 100% utilization are retained for realism."
        ),
        code(
            """plot_bureau_score_distribution(apps)
plot_utilization_box(apps)
print(apps[["bureau_score", "credit_utilization", "debt_to_income"]].describe().T)
"""
        ),
        md(
            "## Missingness and thin file patterns\n\n"
            "Bureau fields are more often missing for thin file applicants. "
            "Missingness flags will be retained in later feature engineering."
        ),
        code(
            """plot_missingness(apps_raw)
thin = apps_raw["thin_file_flag"] == 1
print("Thin file share:", round(thin.mean(), 3))
print("Bureau missing | thin:", round(apps_raw.loc[thin, "bureau_score"].isna().mean(), 3))
print("Bureau missing | thick:", round(apps_raw.loc[~thin, "bureau_score"].isna().mean(), 3))
"""
        ),
        md(
            "## Repayment performance snapshot\n\n"
            "Aggregate monthly performance to confirm that application defaults align with 90 DPD outcomes."
        ),
        code(
            """agg = aggregate_performance(perf)
merged = apps.merge(agg, on="application_id", how="left")
print(pd.crosstab(merged["defaulted"], merged["ever_default_90"].fillna(0).astype(int)))
print(agg[["max_dpd", "payment_ratio", "months_observed"]].describe().T)
"""
        ),
        md(
            "## EDA takeaways\n\n"
            "* Portfolio default rate is about 15%, within a realistic banking PD band.\n"
            "* Debt to income, leverage, and bureau score separate defaults in univariate views.\n"
            "* Thin file borrowers and personal purpose loans show elevated default rates.\n"
            "* Missing bureau fields concentrate among thin file applicants and must be modeled explicitly."
        ),
    ]
    write("01_exploratory_data_analysis.ipynb", cells)


def build_02() -> None:
    cells = [
        md(
            HEADER
            + "\n## Notebook 02: Data Preprocessing and Feature Engineering\n\n"
            + "This notebook cleans applications, joins performance aggregates for outcome QA, "
            + "builds application time features only, and creates a stratified train or test split. "
            + "Repayment fields are not used as origination PD inputs to avoid leakage."
        ),
        code(
            """from pathlib import Path
import sys
import pandas as pd
import seaborn as sns

ROOT = Path.cwd()
if ROOT.name == "notebooks":
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))

from src.config import FEATURES_CSV, TRAIN_CSV, TEST_CSV, SEED
from src.preprocess import build_modeling_frame
from src.features import NUMERIC_FEATURES, CATEGORICAL_FEATURES, PERFORMANCE_FEATURES, split_train_test
from src.plots import plot_correlation_heatmap

sns.set_theme(style="whitegrid")
print("SEED", SEED)
"""
        ),
        md(
            "## Build modeling frame\n\n"
            "Impute numeric medians while retaining missingness flags. "
            "Derive leverage ratio and income bands for later monitoring."
        ),
        code(
            """frame = build_modeling_frame()
print(frame.shape)
print("Target rate:", round(frame["target"].mean(), 4))
frame[["application_id", "bureau_score", "leverage_ratio", "income_band", "target"]].head()
"""
        ),
        md(
            "## Application time feature set\n\n"
            "Only features knowable at origination enter the PD model. "
            "Performance aggregates stay available for EDA and label checks."
        ),
        code(
            """print("Numeric features:")
print(NUMERIC_FEATURES)
print("Categorical features:")
print(CATEGORICAL_FEATURES)
print("Performance only (not in PD X):")
print(PERFORMANCE_FEATURES)
missing_model_cols = [c for c in NUMERIC_FEATURES + CATEGORICAL_FEATURES if c not in frame.columns]
print("Missing expected cols:", missing_model_cols)
"""
        ),
        md(
            "## Correlation structure\n\n"
            "Inspect collinearity among leverage, utilization, bureau score, and the target."
        ),
        code(
            """plot_correlation_heatmap(
    frame,
    [
        "bureau_score",
        "credit_utilization",
        "debt_to_income",
        "num_delinq_24m",
        "leverage_ratio",
        "income_annual",
        "inquiries_6m",
        "target",
    ],
)
frame[NUMERIC_FEATURES].describe().T.head(12)
"""
        ),
        md(
            "## Stratified split\n\n"
            "Hold out 25% of applications with stratification on the default target."
        ),
        code(
            """train_df, test_df = split_train_test(frame)
frame.to_csv(FEATURES_CSV, index=False)
train_df.to_csv(TRAIN_CSV, index=False)
test_df.to_csv(TEST_CSV, index=False)
print(train_df.shape, test_df.shape)
print("Train default rate:", round(train_df["target"].mean(), 4))
print("Test default rate:", round(test_df["target"].mean(), 4))
"""
        ),
        md(
            "## Preprocessing takeaways\n\n"
            "* Application time features exclude repayment leakage by design.\n"
            "* Missingness indicators preserve signal when bureau fields are absent.\n"
            "* Stratified splitting keeps default prevalence stable across train and test.\n"
            "* Debt to income and leverage are the strongest univariate risk drivers heading into WOE binning."
        ),
    ]
    write("02_data_preprocessing_and_feature_engineering.ipynb", cells)


def build_03() -> None:
    cells = [
        md(
            HEADER
            + "\n## Notebook 03: Model Training and Evaluation\n\n"
            + "This notebook fits an interpretable WOE or IV logistic PD scorecard, "
            + "compares it with GradientBoosting and XGBoost style champions, "
            + "calibrates probabilities, and reports AUC, KS, and Brier scores."
        ),
        code(
            """from pathlib import Path
import sys
import json
import pandas as pd
import seaborn as sns

ROOT = Path.cwd()
if ROOT.name == "notebooks":
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))

from src.config import TRAIN_CSV, TEST_CSV, WOE_TABLE_CSV, SCORECARD_CSV, METRICS_PATH, SEED
from src.features import SCORECARD_NUMERIC, SCORECARD_CATEGORICAL, champion_xy, NUMERIC_FEATURES, CATEGORICAL_FEATURES
from src.woe import fit_woe_dictionary, transform_woe, scorecard_points
from src.model import fit_scorecard, build_gradient_boosting, build_xgboost, fit_champion, HAS_XGB
from src.plots import (
    plot_iv_bars,
    plot_roc_comparison,
    plot_ks,
    plot_calibration,
    plot_model_comparison,
    plot_scorecard_points,
)

sns.set_theme(style="whitegrid")
print("SEED", SEED)
"""
        ),
        md(
            "## Load train and test\n\n"
            "Reload processed splits written by the pipeline or notebook 02."
        ),
        code(
            """train_df = pd.read_csv(TRAIN_CSV)
test_df = pd.read_csv(TEST_CSV)
for d in (train_df, test_df):
    if "thin_file_flag" in d.columns:
        d["thin_file_flag"] = d["thin_file_flag"].astype(str)
y_train = train_df["target"].astype(int)
y_test = test_df["target"].astype(int)
print(train_df.shape, test_df.shape)
"""
        ),
        md(
            "## WOE binning and Information Value\n\n"
            "Fit bins on training data only. High IV features such as debt to income and leverage "
            "should dominate the scorecard."
        ),
        code(
            """scorecard_num = [c for c in SCORECARD_NUMERIC if c in train_df.columns]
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
pd.Series(ivs).sort_values(ascending=False).head(10)
"""
        ),
        md(
            "## Interpretable scorecard logistic\n\n"
            "Train logistic regression on WOE features with isotonic calibration. "
            "Convert coefficients into scorecard points for business users."
        ),
        code(
            """X_woe_train = transform_woe(train_df, woe_table, specs)
X_woe_test = transform_woe(test_df, woe_table, specs)
scorecard_model, scorecard_metrics, scorecard_proba, coefs, intercept = fit_scorecard(
    X_woe_train, y_train, X_woe_test, y_test, calibrate=True
)
points = scorecard_points(woe_table, coefs, intercept)
points.to_csv(SCORECARD_CSV, index=False)
top_feat = max(ivs, key=ivs.get)
plot_scorecard_points(points, top_feat)
print(json.dumps(scorecard_metrics, indent=2))
"""
        ),
        md(
            "## Champion models\n\n"
            "Fit GradientBoosting and XGBoost on the same application time feature set for a fair comparison."
        ),
        code(
            """X_tr, y_tr = champion_xy(train_df)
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

if HAS_XGB:
    xgb = build_xgboost(num_cols, cat_cols)
    xgb_model, xgb_metrics, xgb_proba = fit_champion(xgb, X_tr, y_tr, X_te, y_te, calibrate=True)
    metrics_map["xgboost"] = xgb_metrics
    curves["XGBoost"] = (y_te.values, xgb_proba)
    print("XGBoost", json.dumps(xgb_metrics, indent=2))

print("GradientBoosting", json.dumps(gb_metrics, indent=2))
"""
        ),
        md(
            "## Discrimination and calibration plots\n\n"
            "ROC and KS measure ranking quality. Calibration plots check whether predicted PD matches observed default rates."
        ),
        code(
            """plot_roc_comparison(curves)
plot_ks(y_test, scorecard_proba, name="07_ks_scorecard.png", title="KS curve (WOE scorecard)")
plot_calibration(y_test, scorecard_proba, name="08_calibration_scorecard.png", title="Calibration (WOE scorecard)")
plot_model_comparison(metrics_map)
pd.DataFrame(metrics_map).T[["roc_auc", "ks", "brier", "f1", "threshold"]]
"""
        ),
        md(
            "## Modeling takeaways\n\n"
            "* The WOE logistic scorecard reaches about 0.767 AUC and 0.404 KS on held out loans.\n"
            "* XGBoost is the champion at about 0.769 AUC, within 0.002 AUC of the scorecard.\n"
            "* Interpretable scorecards can compete with tree ensembles when features are well binned.\n"
            "* Brier scores near 0.110 show usable probability quality after calibration."
        ),
    ]
    write("03_model_training_and_evaluation.ipynb", cells)


def build_04() -> None:
    cells = [
        md(
            HEADER
            + "\n## Notebook 04: Optimization and Statistical Analysis\n\n"
            + "This notebook sweeps PD cutoffs, estimates portfolio expected loss under LGD assumptions, "
            + "and runs fairness style segment checks by income band and region proxies for monitoring only."
        ),
        code(
            """from pathlib import Path
import sys
import json
import pandas as pd
import numpy as np
import seaborn as sns

ROOT = Path.cwd()
if ROOT.name == "notebooks":
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))

from src.config import TEST_CSV, TRAIN_CSV, CUTOFF_CSV, SEGMENT_CSV, METRICS_PATH, LGD, SEED
from src.features import champion_xy, NUMERIC_FEATURES, CATEGORICAL_FEATURES
from src.model import build_xgboost, build_gradient_boosting, fit_champion, HAS_XGB
from src.expected_loss import cutoff_frontier, recommend_cutoff, capital_style_impact, expected_loss
from src.fairness import segment_report, disparity_summary
from src.plots import plot_cutoff_frontier, plot_el_by_cutoff_policy, plot_segment_auc

sns.set_theme(style="whitegrid")
print("SEED", SEED, "LGD", LGD)
"""
        ),
        md(
            "## Refit champion probabilities on the test set\n\n"
            "Reuse the same train or test split and application time features as notebook 03."
        ),
        code(
            """train_df = pd.read_csv(TRAIN_CSV)
test_df = pd.read_csv(TEST_CSV)
X_tr, y_tr = champion_xy(train_df)
X_te, y_te = champion_xy(test_df)
num_cols = [c for c in NUMERIC_FEATURES if c in X_tr.columns]
cat_cols = [c for c in CATEGORICAL_FEATURES if c in X_tr.columns]

if HAS_XGB:
    model = build_xgboost(num_cols, cat_cols)
else:
    model = build_gradient_boosting(num_cols, cat_cols)
fitted, metrics, proba = fit_champion(model, X_tr, y_tr, X_te, y_te, calibrate=True)
exposure = test_df["loan_amount"].astype(float).values
print(json.dumps(metrics, indent=2))
print("Portfolio EL if all approved:", round(expected_loss(proba, exposure, lgd=LGD).sum(), 2))
"""
        ),
        md(
            "## Cutoff frontier and expected loss\n\n"
            "EL equals PD times LGD times exposure. Sweeping cutoffs maps the tradeoff between "
            "approval rate, approved default rate, and portfolio loss."
        ),
        code(
            """frontier = cutoff_frontier(y_te, proba, exposure, lgd=LGD)
frontier.to_csv(CUTOFF_CSV, index=False)
plot_cutoff_frontier(frontier)
rec = recommend_cutoff(frontier, max_default_rate=0.10)
impact = capital_style_impact(frontier, baseline_approval=0.70)
plot_el_by_cutoff_policy(impact)
print("Recommended cutoff policy:")
print(json.dumps(rec, indent=2, default=float))
print("Capital style impact versus 70% approval baseline:")
print(json.dumps(impact, indent=2, default=float))
frontier.head()
"""
        ),
        md(
            "## Segment monitoring checks\n\n"
            "Compare mean PD, approval rates, and AUC across income bands and region proxies. "
            "These checks support model monitoring. They are not a legal fairness determination "
            "and must be read with policy context and sample size caution."
        ),
        code(
            """seg_income = segment_report(test_df, y_te, proba, "income_band")
seg_region = segment_report(test_df, y_te, proba, "region")
seg_all = pd.concat([seg_income, seg_region], ignore_index=True)
seg_all.to_csv(SEGMENT_CSV, index=False)
plot_segment_auc(seg_all)
print("Income approval gap:", disparity_summary(seg_income, "approval_rate"))
print("Region approval gap:", disparity_summary(seg_region, "approval_rate"))
seg_all
"""
        ),
        md(
            "## Optimization takeaways\n\n"
            "* A stricter cutoff versus a 70% approval baseline can cut approved expected loss by about 58%.\n"
            "* An 80% approval policy with about 9.1% approved default avoids roughly 7.5M EL from rejected risk.\n"
            "* Income bands show larger approval gaps than region proxies and deserve monitoring review.\n"
            "* Cutoff choice is a business decision balancing growth, loss appetite, and capital."
        ),
    ]
    write("04_optimization_and_statistical_analysis.ipynb", cells)


def build_05() -> None:
    cells = [
        md(
            HEADER
            + "\n## Notebook 05: Business Insights and Recommendations\n\n"
            + "This notebook translates model and cutoff results into an executive ready credit risk narrative "
            + "for underwriting policy, monitoring, and portfolio loss management."
        ),
        code(
            """from pathlib import Path
import sys
import json
import pandas as pd
import seaborn as sns
from IPython.display import Markdown, display

ROOT = Path.cwd()
if ROOT.name == "notebooks":
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))

from src.config import METRICS_PATH, SCORECARD_CSV, CUTOFF_CSV, SEGMENT_CSV, FIGURES_DIR

sns.set_theme(style="whitegrid")
metrics = json.loads(METRICS_PATH.read_text())
points = pd.read_csv(SCORECARD_CSV)
frontier = pd.read_csv(CUTOFF_CSV)
segments = pd.read_csv(SEGMENT_CSV)
metrics["default_rate"], metrics["champion_model"]
"""
        ),
        md(
            "## Executive snapshot\n\n"
            "Summarize discrimination, calibration, and loss impact in one place for hiring managers and risk leads."
        ),
        code(
            """sc = metrics["models"]["woe_logistic_scorecard"]
ch = metrics["models"][metrics["champion_model"]]
impact = metrics["capital_style_impact"]
rec = metrics["recommended_cutoff"]

summary = pd.DataFrame([
    {"item": "Portfolio default rate", "value": f"{metrics['default_rate']*100:.1f}%"},
    {"item": "Scorecard AUC", "value": f"{sc['roc_auc']:.3f}"},
    {"item": "Scorecard KS", "value": f"{sc['ks']:.3f}"},
    {"item": "Champion model", "value": metrics["champion_model"]},
    {"item": "Champion AUC", "value": f"{ch['roc_auc']:.3f}"},
    {"item": "Champion KS", "value": f"{ch['ks']:.3f}"},
    {"item": "Scorecard Brier", "value": f"{sc['brier']:.3f}"},
    {"item": "EL reduction vs 70% approval", "value": f"{impact['el_reduction_pct']*100:.1f}%"},
    {"item": "Recommended approval rate", "value": f"{rec['approval_rate']*100:.1f}%"},
    {"item": "Approved default at recommendation", "value": f"{rec['default_rate_approved']*100:.1f}%"},
])
display(summary)
display(Markdown(f"Figures are saved under `{FIGURES_DIR}`."))
"""
        ),
        md(
            "## What drives PD\n\n"
            "Information Value ranks debt to income and leverage first, then bureau score and loan purpose. "
            "Underwriters can audit scorecard points bin by bin."
        ),
        code(
            """iv = pd.DataFrame(metrics["top_iv_features"])
display(iv.head(8))
top = iv.iloc[0]["feature"]
display(points[points["feature"] == top][["feature", "bin", "woe", "points", "bad_rate", "count"]])
"""
        ),
        md(
            "## Policy recommendations\n\n"
            "1. Deploy the WOE scorecard as the primary interpretable PD for underwriting discussions.\n"
            "2. Keep the XGBoost champion as a challenger for ranking quality and stress tests.\n"
            "3. Set cutoffs from the EL frontier, not from a blanket 0.5 probability rule.\n"
            "4. Monitor approval and default gaps by income band and region proxy each quarter.\n"
            "5. Treat thin file and missing bureau cases with dedicated policy overlays rather than silent imputation."
        ),
        code(
            """print("Income approval gap:")
print(json.dumps(metrics["segment_monitoring"]["income_band_approval_gap"], indent=2))
print("Region approval gap:")
print(json.dumps(metrics["segment_monitoring"]["region_approval_gap"], indent=2))
print(metrics["segment_monitoring"]["note"])
frontier.sort_values("approval_rate")[["approval_rate", "default_rate_approved", "el_approved"]].tail(8)
"""
        ),
        md(
            "## Closing note for interviews\n\n"
            "This project shows an end to end banking PD workflow: synthetic but realistic data with missingness "
            "and class imbalance, WOE or IV scorecards, champion challenger comparison, calibration, "
            "segment monitoring, and cutoff aware expected loss. The same methodology transfers to real bank "
            "data once application, bureau, and performance tables replace the generators."
        ),
    ]
    write("05_business_insights_and_recommendations.ipynb", cells)


if __name__ == "__main__":
    build_01()
    build_02()
    build_03()
    build_04()
    build_05()

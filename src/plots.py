"""
Publication quality plotting helpers for the PD scorecard project.

Author: Krishn Patel
M.Sc. Mathematics, 2025 to 2027
Department of Mathematics, IIT Bombay
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import roc_curve

from src.config import FIGURES_DIR
from src.metrics_utils import calibration_table

sns.set_theme(style="whitegrid", context="talk")
DPI = 160


def _save(fig: plt.Figure, name: str) -> Path:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURES_DIR / name
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_default_rate_by_purpose(apps: pd.DataFrame, name: str = "01_default_by_purpose.png") -> Path:
    """Bar chart of default rate by loan purpose."""
    g = apps.groupby("loan_purpose", observed=True)["defaulted"].agg(["mean", "count"]).reset_index()
    g = g.rename(columns={"mean": "default_rate"})
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.barplot(data=g, x="loan_purpose", y="default_rate", hue="loan_purpose", legend=False, ax=ax, palette="Blues_d")
    ax.set_title("Default rate by loan purpose")
    ax.set_xlabel("Loan purpose")
    ax.set_ylabel("Default rate")
    ax.set_ylim(0, max(0.05, g["default_rate"].max() * 1.25))
    return _save(fig, name)


def plot_bureau_score_distribution(apps: pd.DataFrame, name: str = "02_bureau_by_default.png") -> Path:
    """Bureau score distributions by default status."""
    fig, ax = plt.subplots(figsize=(9, 5))
    plot_df = apps.dropna(subset=["bureau_score"]).copy()
    plot_df["status"] = plot_df["defaulted"].map({0: "Non default", 1: "Default"})
    sns.kdeplot(data=plot_df, x="bureau_score", hue="status", fill=True, common_norm=False, ax=ax)
    ax.set_title("Bureau score by default status")
    ax.set_xlabel("Bureau score")
    return _save(fig, name)


def plot_utilization_box(apps: pd.DataFrame, name: str = "03_utilization_box.png") -> Path:
    """Credit utilization boxplot by default."""
    fig, ax = plt.subplots(figsize=(8, 5))
    plot_df = apps.dropna(subset=["credit_utilization"]).copy()
    plot_df["status"] = plot_df["defaulted"].map({0: "Non default", 1: "Default"})
    sns.boxplot(data=plot_df, x="status", y="credit_utilization", ax=ax, palette="Set2")
    ax.set_title("Credit utilization by default status")
    ax.set_xlabel("")
    ax.set_ylabel("Utilization")
    return _save(fig, name)


def plot_missingness(apps: pd.DataFrame, name: str = "04_missingness.png") -> Path:
    """Missing rate bar chart for key fields."""
    cols = [
        "bureau_score",
        "credit_utilization",
        "employment_years",
        "income_annual",
        "num_open_trades",
        "months_on_file",
    ]
    rates = pd.Series({c: apps[c].isna().mean() for c in cols if c in apps.columns}).sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.barplot(x=rates.values, y=rates.index, ax=ax, palette="flare", orient="h")
    ax.set_title("Missingness rates in application fields")
    ax.set_xlabel("Share missing")
    ax.set_ylabel("")
    return _save(fig, name)


def plot_iv_bars(ivs: dict[str, float], name: str = "05_information_value.png") -> Path:
    """Information Value ranking."""
    s = pd.Series(ivs).sort_values(ascending=True)
    fig, ax = plt.subplots(figsize=(9, 6))
    colors = ["#2a9d8f" if v >= 0.1 else "#e9c46a" if v >= 0.02 else "#adb5bd" for v in s.values]
    ax.barh(s.index, s.values, color=colors)
    ax.axvline(0.02, color="gray", linestyle="--", linewidth=1, label="Weak IV")
    ax.axvline(0.1, color="gray", linestyle=":", linewidth=1, label="Medium IV")
    ax.set_title("Information Value by feature")
    ax.set_xlabel("IV")
    ax.legend(loc="lower right", fontsize=10)
    return _save(fig, name)


def plot_roc_comparison(curves: dict[str, tuple], name: str = "06_roc_curves.png") -> Path:
    """ROC curves for multiple models. curves[name] = (y_true, y_prob)."""
    fig, ax = plt.subplots(figsize=(8, 7))
    for label, (y_true, y_prob) in curves.items():
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        from sklearn.metrics import roc_auc_score

        auc = roc_auc_score(y_true, y_prob)
        ax.plot(fpr, tpr, lw=2.2, label=f"{label} (AUC={auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_title("ROC comparison")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.legend(loc="lower right", fontsize=10)
    return _save(fig, name)


def plot_ks(y_true, y_prob, name: str = "07_ks_curve.png", title: str = "KS curve") -> Path:
    """KS separation plot."""
    from sklearn.metrics import roc_curve

    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    ks_vals = tpr - fpr
    idx = int(np.argmax(ks_vals))
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(thresholds, tpr, label="TPR (defaults)", lw=2)
    ax.plot(thresholds, fpr, label="FPR (non defaults)", lw=2)
    ax.vlines(thresholds[idx], fpr[idx], tpr[idx], colors="#e76f51", lw=2, label=f"KS={ks_vals[idx]:.3f}")
    ax.set_title(title)
    ax.set_xlabel("Probability threshold")
    ax.set_ylabel("Rate")
    ax.set_xlim(0, 1)
    ax.legend(fontsize=10)
    return _save(fig, name)


def plot_calibration(y_true, y_prob, name: str = "08_calibration.png", title: str = "Calibration") -> Path:
    """Reliability diagram."""
    tab = calibration_table(y_true, y_prob, n_bins=10)
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Perfect")
    ax.plot(tab["mean_predicted"], tab["frac_positive"], "o-", lw=2, color="#264653", label="Model")
    ax.set_title(title)
    ax.set_xlabel("Mean predicted PD")
    ax.set_ylabel("Observed default rate")
    ax.legend()
    return _save(fig, name)


def plot_model_comparison(metrics_map: dict[str, dict], name: str = "09_model_comparison.png") -> Path:
    """Grouped bars for AUC, KS, Brier across models."""
    rows = []
    for model_name, m in metrics_map.items():
        rows.append({"model": model_name, "metric": "ROC AUC", "value": m["roc_auc"]})
        rows.append({"model": model_name, "metric": "KS", "value": m["ks"]})
        rows.append({"model": model_name, "metric": "1 - Brier", "value": 1.0 - m["brier"]})
    df = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.barplot(data=df, x="metric", y="value", hue="model", ax=ax, palette="deep")
    ax.set_title("Model comparison (higher is better)")
    ax.set_xlabel("")
    ax.set_ylabel("Score")
    ax.legend(title="Model", fontsize=9)
    return _save(fig, name)


def plot_scorecard_points(points: pd.DataFrame, feature: str, name: str | None = None) -> Path:
    """Points by bin for one scorecard feature."""
    name = name or f"10_scorecard_{feature}.png"
    sub = points[points["feature"] == feature].sort_values("points")
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.barplot(data=sub, x="bin", y="points", ax=ax, color="#457b9d")
    ax.set_title(f"Scorecard points: {feature}")
    ax.set_xlabel("Bin")
    ax.set_ylabel("Points")
    plt.xticks(rotation=30, ha="right")
    return _save(fig, name)


def plot_cutoff_frontier(frontier: pd.DataFrame, name: str = "11_cutoff_frontier.png") -> Path:
    """Approval rate versus portfolio EL and approved default rate."""
    fig, ax1 = plt.subplots(figsize=(9, 5))
    ax1.plot(frontier["approval_rate"], frontier["el_approved"] / 1e6, "o-", color="#264653", label="EL approved (M)")
    ax1.set_xlabel("Approval rate")
    ax1.set_ylabel("Expected loss approved (millions)", color="#264653")
    ax2 = ax1.twinx()
    ax2.plot(
        frontier["approval_rate"],
        frontier["default_rate_approved"],
        "s--",
        color="#e76f51",
        label="Default rate approved",
    )
    ax2.set_ylabel("Default rate among approved", color="#e76f51")
    ax1.set_title("Cutoff frontier: approval versus loss")
    fig.tight_layout()
    return _save(fig, name)


def plot_segment_auc(report: pd.DataFrame, name: str = "12_segment_auc.png") -> Path:
    """Segment AUC monitoring chart."""
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.barplot(data=report, x="segment", y="roc_auc", hue="segment_type", ax=ax, palette="muted")
    ax.set_title("Discrimination by segment (monitoring)")
    ax.set_xlabel("Segment")
    ax.set_ylabel("ROC AUC")
    ax.set_ylim(0.5, 1.0)
    plt.xticks(rotation=25, ha="right")
    return _save(fig, name)


def plot_correlation_heatmap(frame: pd.DataFrame, cols: list[str], name: str = "13_correlation.png") -> Path:
    """Numeric feature correlation heatmap."""
    use = [c for c in cols if c in frame.columns]
    corr = frame[use].corr()
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(corr, ax=ax, cmap="vlag", center=0, annot=False, square=True)
    ax.set_title("Feature correlation heatmap")
    return _save(fig, name)


def plot_thin_file_default(apps: pd.DataFrame, name: str = "14_thin_file.png") -> Path:
    """Default rate for thin file versus thick file borrowers."""
    g = apps.groupby("thin_file_flag")["defaulted"].mean().reset_index()
    g["file_type"] = g["thin_file_flag"].map({0: "Thick file", 1: "Thin file"})
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.barplot(data=g, x="file_type", y="defaulted", ax=ax, palette="coolwarm")
    ax.set_title("Default rate by bureau file depth")
    ax.set_xlabel("")
    ax.set_ylabel("Default rate")
    return _save(fig, name)


def plot_el_by_cutoff_policy(impact: dict, name: str = "15_el_policy.png") -> Path:
    """Bar comparison of baseline versus alternative cutoff EL."""
    if not impact:
        fig, ax = plt.subplots()
        ax.text(0.5, 0.5, "No impact data", ha="center")
        return _save(fig, name)
    labels = ["Baseline policy", "Alt cutoff policy"]
    vals = [impact["baseline_el_approved"] / 1e6, impact["alt_el_approved"] / 1e6]
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.barplot(x=labels, y=vals, ax=ax, palette=["#8d99ae", "#2a9d8f"])
    ax.set_title("Portfolio expected loss under cutoff policies")
    ax.set_ylabel("EL approved (millions)")
    return _save(fig, name)

#!/usr/bin/env python3
"""
Credit Risk PD Scorecard — synthetic banking data generator.

Author: Krishn Patel
M.Sc. Mathematics, 2025 to 2027
Department of Mathematics, IIT Bombay

Creates two CSVs under data/raw/:
  1. loan_applications.csv — application, bureau, income, leverage features
  2. repayment_performance.csv — monthly repayment outcomes and default labels

Includes missingness, thin file borrowers, outliers, and class imbalance
(about 8 to 15 percent default). Fixed seed ensures reproducibility.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
N_APPLICATIONS = 8000
MAX_MOB = 24


def _rng(seed: int = SEED) -> np.random.Generator:
    return np.random.default_rng(seed)


def generate_applications(rng: np.random.Generator, n: int = N_APPLICATIONS) -> pd.DataFrame:
    """Build loan application table with bureau and leverage features."""
    regions = np.array(["North", "South", "East", "West", "Central"])
    purposes = np.array(["Home", "Auto", "Personal", "Education", "Business"])
    home_own = np.array(["Own", "Mortgage", "Rent", "Other"])
    employment = np.array(["Salaried", "Self Employed", "Contract", "Unemployed"])

    region = rng.choice(regions, size=n, p=[0.22, 0.24, 0.18, 0.20, 0.16])
    purpose = rng.choice(purposes, size=n, p=[0.28, 0.22, 0.30, 0.12, 0.08])
    ownership = rng.choice(home_own, size=n, p=[0.25, 0.35, 0.32, 0.08])
    emp_type = rng.choice(employment, size=n, p=[0.55, 0.22, 0.15, 0.08])

    age = rng.integers(21, 68, size=n)
    income = rng.lognormal(mean=10.9, sigma=0.55, size=n).clip(12000, 450000).round(0)
    # Income outliers
    outlier_idx = rng.choice(n, size=int(0.012 * n), replace=False)
    income[outlier_idx] = rng.uniform(480000, 950000, size=len(outlier_idx)).round(0)

    emp_years = np.clip(rng.normal(6.5, 4.5, size=n), 0, 40).round(1)
    emp_years = np.where(emp_type == "Unemployed", 0.0, emp_years)

    # Thin file: short bureau history
    thin_file = rng.binomial(1, 0.14, size=n)
    months_on_file = np.where(
        thin_file == 1,
        rng.integers(1, 12, size=n),
        rng.integers(12, 240, size=n),
    )

    bureau_score = np.where(
        thin_file == 1,
        rng.normal(620, 55, size=n),
        rng.normal(690, 70, size=n),
    )
    bureau_score = np.clip(bureau_score, 300, 850).round(0)

    num_open_trades = np.where(
        thin_file == 1,
        rng.integers(0, 3, size=n),
        rng.poisson(4.5, size=n).clip(0, 25),
    )
    num_delinq_24m = rng.poisson(0.35, size=n).clip(0, 10)
    num_delinq_24m = np.where(thin_file == 1, (num_delinq_24m * 0.4).astype(int), num_delinq_24m)

    utilization = np.clip(rng.beta(2.0, 3.5, size=n) + 0.05 * num_delinq_24m, 0.0, 1.35)
    # Utilization outliers above 100%
    util_out = rng.choice(n, size=int(0.02 * n), replace=False)
    utilization[util_out] = rng.uniform(1.05, 1.45, size=len(util_out))

    loan_amount = (income * rng.uniform(0.15, 2.8, size=n)).clip(5000, 500000).round(0)
    loan_term = rng.choice([12, 24, 36, 48, 60], size=n, p=[0.08, 0.18, 0.35, 0.25, 0.14])
    debt_to_income = np.clip(
        (loan_amount / np.maximum(loan_term / 12.0, 1.0) + utilization * income * 0.15) / income,
        0.02,
        0.95,
    ).round(4)

    inquiries_6m = rng.poisson(1.2, size=n).clip(0, 12)
    num_bankruptcies = rng.binomial(1, 0.03, size=n)

    # Risk tilts for categorical drivers (monitoring demos use region carefully)
    region_tilt = {
        "North": 0.00,
        "South": 0.12,
        "East": 0.06,
        "West": -0.08,
        "Central": 0.09,
    }
    purpose_tilt = {
        "Home": -0.35,
        "Auto": -0.15,
        "Personal": 0.40,
        "Education": 0.08,
        "Business": 0.28,
    }
    own_tilt = {"Own": -0.30, "Mortgage": -0.12, "Rent": 0.22, "Other": 0.15}
    emp_tilt = {
        "Salaried": -0.20,
        "Self Employed": 0.25,
        "Contract": 0.18,
        "Unemployed": 0.75,
    }

    score_risk = (720 - bureau_score) / 180.0
    util_risk = 1.15 * utilization
    dti_risk = 1.80 * debt_to_income
    delinq_risk = 0.35 * num_delinq_24m
    thin_risk = 0.45 * thin_file
    inquiry_risk = 0.12 * inquiries_6m
    income_risk = np.where(income < 35000, 0.35, np.where(income > 150000, -0.25, 0.0))
    age_risk = np.where(age < 25, 0.28, np.where(age > 60, 0.18, 0.0))
    bankrupt_risk = 0.85 * num_bankruptcies
    leverage = loan_amount / np.maximum(income, 1.0)
    leverage_risk = 0.55 * np.clip(leverage, 0, 6)

    logit = (
        -5.15
        + score_risk
        + util_risk
        + dti_risk
        + delinq_risk
        + thin_risk
        + inquiry_risk
        + income_risk
        + age_risk
        + bankrupt_risk
        + leverage_risk
        + np.array([region_tilt[r] for r in region])
        + np.array([purpose_tilt[p] for p in purpose])
        + np.array([own_tilt[o] for o in ownership])
        + np.array([emp_tilt[e] for e in emp_type])
        + rng.normal(0, 0.30, size=n)
    )
    pd_true = 1.0 / (1.0 + np.exp(-logit))
    # Target default share roughly 8 to 15%
    defaulted = (rng.random(n) < pd_true).astype(int)

    app_start = np.datetime64("2021-01-01")
    offsets = rng.integers(0, 1200, size=n)
    app_dates = app_start + offsets.astype("timedelta64[D]")

    app_ids = [f"LN{i:06d}" for i in range(1, n + 1)]

    df = pd.DataFrame(
        {
            "application_id": app_ids,
            "application_date": pd.to_datetime(app_dates),
            "age": age,
            "income_annual": income,
            "employment_years": emp_years,
            "employment_type": emp_type,
            "loan_amount": loan_amount,
            "loan_term_months": loan_term,
            "loan_purpose": purpose,
            "region": region,
            "home_ownership": ownership,
            "bureau_score": bureau_score,
            "months_on_file": months_on_file,
            "thin_file_flag": thin_file,
            "num_open_trades": num_open_trades,
            "num_delinq_24m": num_delinq_24m,
            "credit_utilization": np.round(utilization, 4),
            "debt_to_income": debt_to_income,
            "inquiries_6m": inquiries_6m,
            "num_bankruptcies": num_bankruptcies,
            "true_pd": np.round(pd_true, 6),
            "defaulted": defaulted,
        }
    )

    # Inject missingness (MCAR style on selected fields)
    for col, rate in [
        ("bureau_score", 0.06),
        ("credit_utilization", 0.05),
        ("employment_years", 0.04),
        ("income_annual", 0.03),
        ("num_open_trades", 0.04),
        ("months_on_file", 0.03),
    ]:
        mask = rng.random(n) < rate
        # Thin file borrowers more often missing bureau fields
        if col in ("bureau_score", "credit_utilization", "months_on_file"):
            mask = mask | ((thin_file == 1) & (rng.random(n) < 0.18))
        df.loc[mask, col] = np.nan

    return df


def generate_performance(
    rng: np.random.Generator, apps: pd.DataFrame, max_mob: int = MAX_MOB
) -> pd.DataFrame:
    """Build monthly repayment performance rows linked to applications."""
    rows: list[dict] = []
    for _, row in apps.iterrows():
        aid = row["application_id"]
        term = int(row["loan_term_months"])
        amount = float(row["loan_amount"])
        defaulted = int(row["defaulted"])
        true_pd = float(row["true_pd"])
        mob_horizon = min(term, max_mob)

        # Default month (if any) concentrated mid to late book
        if defaulted == 1:
            default_mob = int(rng.integers(max(3, mob_horizon // 4), mob_horizon + 1))
        else:
            default_mob = None

        monthly_payment = amount / max(term, 1)
        balance = amount

        for mob in range(1, mob_horizon + 1):
            is_default_month = default_mob is not None and mob >= default_mob
            if is_default_month:
                # Escalating delinquency after default trigger
                months_late = mob - default_mob + 1
                dpd = min(30 * months_late, 180)
                paid = monthly_payment * float(rng.uniform(0.0, 0.35))
                default_flag = 1 if dpd >= 90 else 0
            else:
                # Occasional mild delinquency without terminal default
                late_draw = rng.random()
                if late_draw < 0.04 + 0.08 * true_pd:
                    dpd = int(rng.choice([15, 30, 45, 60]))
                    paid = monthly_payment * float(rng.uniform(0.4, 0.9))
                else:
                    dpd = 0
                    paid = monthly_payment * float(rng.uniform(0.95, 1.05))
                default_flag = 0

            due = monthly_payment
            balance = max(0.0, balance - paid)
            rows.append(
                {
                    "application_id": aid,
                    "month_on_book": mob,
                    "payment_due": round(due, 2),
                    "payment_made": round(paid, 2),
                    "days_past_due": int(dpd),
                    "outstanding_balance": round(balance, 2),
                    "default_flag_90dpd": int(default_flag),
                }
            )
            if default_flag == 1 and dpd >= 90:
                # Stop booking after confirmed default
                break

    return pd.DataFrame(rows)


def main(seed: int = SEED, n: int = N_APPLICATIONS) -> None:
    """Generate and write synthetic CSVs."""
    out_dir = Path(__file__).resolve().parent
    rng = _rng(seed)

    apps = generate_applications(rng, n=n)
    # Align labeled default with performance rollup consistency:
    # keep application defaulted as ground truth for modeling
    perf = generate_performance(rng, apps)

    apps_path = out_dir / "loan_applications.csv"
    perf_path = out_dir / "repayment_performance.csv"
    apps.to_csv(apps_path, index=False)
    perf.to_csv(perf_path, index=False)

    rate = float(apps["defaulted"].mean())
    print(f"Wrote {apps_path} rows={len(apps)} default_rate={rate:.4f}")
    print(f"Wrote {perf_path} rows={len(perf)}")
    assert 0.08 <= rate <= 0.15, f"Default rate {rate:.4f} outside 8 to 15 percent target"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate synthetic credit risk CSVs")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--n", type=int, default=N_APPLICATIONS)
    args = parser.parse_args()
    main(seed=args.seed, n=args.n)

# Credit Risk PD Scorecard

**Author:** Krishn Patel  
**Program:** M.Sc. Mathematics, 2025 to 2027  
**Affiliation:** Department of Mathematics, IIT Bombay

## Overview

This portfolio project builds an interpretable probability of default scorecard for banking credit risk. It generates realistic synthetic loan applications and monthly repayment outcomes, engineers application time features without repayment leakage, fits a WOE/IV logistic scorecard, compares it with GradientBoosting and XGBoost champions, calibrates probabilities, evaluates AUC/KS/Brier, runs fairness style segment checks, and quantifies portfolio expected loss under cutoff changes.

## Business questions

1. Which bureau, leverage, and income drivers separate defaults at origination?
2. Can an interpretable WOE/IV logistic scorecard match tree ensemble discrimination?
3. How well calibrated are predicted PDs after isotonic adjustment?
4. What approval cutoff balances growth against expected loss under a fixed LGD?
5. Do income bands or region proxies show approval or performance gaps that need monitoring?

## Data

Synthetic data live under `data/raw/` and are created by `data/raw/generate_data.py` with a fixed seed of 42.

* `loan_applications.csv`: application profiles, bureau fields, income, leverage, thin file flags, missingness, default labels
* `repayment_performance.csv`: monthly payment due or made, days past due, outstanding balance, 90 DPD flags

Processed feature tables, WOE tables, scorecard points, cutoff frontiers, and train or test splits are written to `data/processed/`.

Portfolio facts from the seeded run:

* 8,000 applications and about 176,000 monthly performance rows
* Default rate about 14.9% (inside an 8 to 15% target band)
* Thin file borrowers, utilization outliers, and structured missingness included on purpose

## Repository layout

```
credit_risk_pd_scorecard/
  data/raw/
  data/processed/
  notebooks/
  src/
  outputs/figures/
  requirements.txt
  LICENSE
  README.md
```

## Notebooks

1. `01_exploratory_data_analysis.ipynb`: default mix, bureau and utilization views, missingness, thin file risk
2. `02_data_preprocessing_and_feature_engineering.ipynb`: cleaning, leakage safe features, stratified split
3. `03_model_training_and_evaluation.ipynb`: WOE/IV scorecard versus GradientBoosting/XGBoost, calibration, AUC/KS/Brier
4. `04_optimization_and_statistical_analysis.ipynb`: cutoff frontier, expected loss, capital style impact, segment checks
5. `05_business_insights_and_recommendations.ipynb`: executive summary and underwriting policy recommendations

## Setup

```bash
cd credit_risk_pd_scorecard
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Reproduce results

```bash
python3 data/raw/generate_data.py
python3 -m src.run_pipeline
```

The pipeline writes:

* `outputs/metrics.json`
* calibrated model artifacts under `outputs/`
* figures under `outputs/figures/`
* processed tables under `data/processed/`

Open the notebooks in order after the pipeline has run, or execute each notebook top to bottom from the project root so `src` imports resolve.

## Method summary

* Outcome: binary default at the application level, cross checked against ever 90 DPD in performance
* Features: application time bureau, income, leverage, and missingness flags only
* Interpretable model: WOE binning, Information Value ranking, class balanced logistic regression, scorecard points
* Champions: GradientBoosting and XGBoost with isotonic calibration
* Metrics: ROC AUC, KS, Brier, precision or recall at an F1 aware operating threshold
* Portfolio layer: EL = PD * LGD * EAD with LGD = 0.45, cutoff sweep for approval versus loss
* Monitoring: income band and region proxy segment reports framed as monitoring, not legal fairness rulings

## Key results (seed 42)

* WOE logistic scorecard: AUC 0.767, KS 0.404, Brier 0.111
* XGBoost champion: AUC 0.769, KS 0.414, Brier 0.110
* Scorecard stays within 0.002 AUC of the champion while remaining fully interpretable
* Top IV drivers: debt to income, leverage ratio, bureau score, loan purpose, credit utilization
* Versus a 70% approval baseline, an alternate cutoff cuts approved expected loss by about 58.4%
* An 80% approval policy with about 9.1% approved default avoids roughly 7.5M EL from rejected accounts

## Data realism and interview talking points

Synthetic banking data is appropriate here because real loan tapes, bureau extracts, and default labels are confidential, regulated, and often impossible to publish in a portfolio. The generator still encodes the structure interviewers care about: class imbalance near teens percent default, thin file borrowers, missing bureau fields, utilization outliers, correlated leverage, and a repayment panel that supports 90 DPD logic.

The methodology transfers to real bank data with minimal redesign. Replace the two CSVs with warehouse extracts for applications, bureau attributes, and monthly performance. Keep the same leakage rule (origination features only), the same WOE/IV scorecard versus challenger workflow, the same calibration and KS reporting, and the same cutoff aware expected loss layer. What changes in production is governance: policy overlays, reject inference, through the door sampling, and model risk documentation, not the core math.

Interview angles you can defend:

* Why scorecards still matter when XGBoost wins by a hair: auditability, challenge committees, and point based underwriting
* Why repayment features were excluded from origination PD: preventing label leakage from post booking delinquency
* Why Brier and calibration plots sit next to AUC: pricing, EL, and capital need probabilities, not only ranks
* Why income and region gaps are framed as monitoring: detect drift and disparate impact risk without claiming a legal verdict from synthetic proxies

## Resume Pointers (LaTeX Ready)

* Built a WOE/IV logistic PD scorecard on 8,000 loans (14.9% default), reaching test AUC 0.767 and KS 0.404.
* Matched XGBoost champion (AUC 0.769, KS 0.414) with an interpretable scorecard within 0.002 AUC on test set.
* Calibrated PD probabilities (Brier 0.110) and monitored approval gaps across income bands and region proxies.
* Optimized PD cutoffs to cut expected loss 58.4% versus a 70% approval baseline on held out portfolio loans.
* Showed that rejecting high PD loans avoided about 7.5M EL at 80% approval with 9.1% approved default rate.

## License

MIT License. Copyright (c) 2026 Krishn Patel.

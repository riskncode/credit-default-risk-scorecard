# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [1.1.0] - 2026-12-30

### Added
- **PyTorch Transformer** (`deep.py`, `sequences.py`) on 48 months of repayment history, with a fair LightGBM baseline on
  aggregates of the same history. Holdout AUC: Transformer 0.775, LightGBM with history 0.786, LightGBM without 0.776.
- 5 tests for the sequences and the network. `torch` is an optional dependency.

## [1.0.0] - 2026-12-16

First public version.

### Added
- **Data-quality register** (`data_quality.py`): 36 checks on keys, referential integrity, value domains,
  date logic, sentinels and outliers, plus cleaning rules that log how many rows each one changes.
- **Bureau feature engineering** (`features.py`): two-stage aggregation of `bureau_balance` and `bureau`
  (exposure, utilisation, overdue amounts, enquiry recency, worst DPD, months since last delinquency).
- **PySpark bureau pipeline** (`spark_features.py`) for Spark / Databricks, identical to pandas on every column.
- **WoE / IV coarse classing** (`woe.py`) with monotonic trends and a separate missing bin.
- **Logistic-regression scorecard** (`scorecard.py`): IV and correlation selection, sign and significance
  checks, VIF, PDO points scaling (600 at 50:1, PDO 20).
- **Challengers** (`models.py`): regularised LightGBM with TreeSHAP importance, a neural network with
  log-loss early stopping, and a no-bureau LightGBM ablation.
- **Validation** (`metrics.py`): Gini with bootstrap CI, KS, PSI / CSI, Hosmer–Lemeshow, binomial
  calibration tests by decile, gains and lift tables, thin-file segment performance.
- **Population-shift check** of bureau characteristics against the Kaggle test applicants
  (from `sample_submission.csv`).
- **Model report** (Markdown, HTML, PDF), walkthrough notebook, Power BI / Tableau-ready scored holdout.
- **Tests**: 25 unit and integration tests; CI on Python 3.10 to 3.12 with a PySpark parity job.

### Results on the Kaggle data (holdout)
- Scorecard Gini 0.480, KS 0.360; LightGBM Gini 0.553, KS 0.415; neural network Gini 0.504.

### Known limitations
- No calendar dates in the data, so no out-of-time validation.
- `previous_application`, `POS_CASH_balance`, `installments_payments` and `credit_card_balance` are not used yet.

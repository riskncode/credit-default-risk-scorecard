# Credit Default Risk: Bureau-Enriched Scorecard with ML Challengers

An end-to-end retail credit-risk modelling project on the public **Home Credit Default Risk** data
(307,511 loan applications, 1.7M credit-bureau trade lines, 27.3M monthly bureau payment records).
It is built the way a bank's risk-analytics team builds and validates an application PD model:
data-quality review → bureau feature engineering → WoE/IV coarse classing → logistic-regression
scorecard → gradient-boosting and neural-network challengers → discrimination, calibration and
stability testing → a written model report.

> **Data.** The Kaggle data is not redistributed here. Download `application_train.csv`, `bureau.csv`,
> `bureau_balance.csv` (and optionally `application_test.csv`) from
> [the competition page](https://www.kaggle.com/competitions/home-credit-default-risk/data) into `data/raw/`.
> `sample_submission.csv` in the same folder enables the bureau population-shift check.
> `scripts/make_standin_data.py` builds a small synthetic stand-in with the same schema for tests only.

## Results (holdout, 92,254 applications)

| Model | Gini | 95% CI | KS | AUC | Brier | Top-decile default capture |
|---|---|---|---|---|---|---|
| **Logistic scorecard** (16 WoE characteristics, champion) | **0.480** | 0.471–0.491 | 0.360 | 0.740 | 0.0690 | 31.3% (lift 3.1×) |
| **LightGBM** (161 features, challenger) | **0.553** | 0.541–0.564 | 0.415 | 0.776 | 0.0666 | 35.8% (lift 3.6×) |
| Neural network (64-32, on WoE inputs) | 0.504 | 0.493–0.514 | 0.378 | 0.752 | 0.0683 | |
| LightGBM without bureau data (ablation) | 0.538 | 0.526–0.549 | 0.402 | 0.769 | 0.0672 | |

* **Calibration:** scorecard mean PD 8.07% vs observed 8.07%, Hosmer–Lemeshow p = 0.47; all ten PD deciles sit on the diagonal.
* **Rank ordering:** default rate falls monotonically across all ten deciles for both scorecard and LightGBM.
* **Overfitting control:** scorecard development vs holdout Gini 0.481 vs 0.480. LightGBM was regularised after a
  first configuration showed 0.74 vs 0.55 (now 0.66 vs 0.55; see report Section 6).
* **Bureau data:** +0.015 Gini for LightGBM overall; 5 of the 16 scorecard characteristics come from the bureau.
  Thin-file applicants (14% with no bureau record) have a higher default rate (9.8% vs 7.8%) and are harder
  to rank (scorecard Gini 0.39 vs 0.49).
* **Population shift:** with no `application_test.csv`, the Kaggle `sample_submission.csv` IDs (48,744 test
  applicants) are used to compare bureau characteristics between populations. The 5 bureau scorecard characteristics
  are stable (CSI ≤ 0.017). Five `bureau_balance` payment-history features shift RED (CSI 0.4–1.6) because monthly
  history covers 87% of test applicants vs 30% of training applicants. That is a data-feed difference the scorecard
  avoids but LightGBM is exposed to.
* **Data quality:** 36 automated checks (17 PASS, 10 WARN, 9 INFO), e.g. the `DAYS_EMPLOYED = 365243` placeholder on 18% of
  rows, a 117M income outlier, 8,418 negative bureau debt balances, 11% orphan `bureau_balance` rows.

Full write-up: [`reports/model_report.pdf`](reports/model_report.pdf) (also `.html` and `.md`).

## PyTorch extension: Transformer on monthly repayment history

`src/credit_risk/deep.py` reads the last 48 months of each applicant's repayment behaviour (bureau, POS/cash loan and card tables,
15 channels) with a small masked Transformer encoder (116K parameters, one token per quarter) and fuses it with the 161 application
and bureau features. Same 92,254-row holdout as above; epochs were chosen on a validation split of the development sample.

| Model | AUC | Gini | KS | Top-decile default capture |
|---|---|---|---|---|
| PyTorch MLP, no monthly history (3 seeds) | 0.762 | 0.523 | 0.388 | 34.5% |
| **PyTorch Transformer on monthly history** (3 seeds) | **0.775** | 0.550 | 0.414 | 36.1% |
| LightGBM, no monthly history | 0.776 | 0.553 | 0.415 | 35.8% |
| **LightGBM + 76 aggregates of the same history** | **0.786** | 0.572 | 0.431 | 37.5% |
| Equal-weight blend of the last model and the Transformer | 0.785 | 0.569 | 0.431 | 37.0% |

* The repayment history is worth +0.013 AUC to the network (95% CI 0.011 to 0.016) and +0.009 to LightGBM (0.007 to 0.012).
* LightGBM with simple aggregates still beats the Transformer by 0.011 AUC (0.009 to 0.013), and blending the two does not help.
  LightGBM remains the recommended challenger.
* Network rows average the logits of 3 seeds. Single Transformer runs score 0.773 to 0.774. Hyperparameters were set once and not
  tuned on the holdout. Intervals are paired bootstraps over holdout applicants and do not include training randomness.
* `installments_payments` was not available, so payment timing within a month is not modelled.

```bash
pip install "torch>=2.2"          # also needs POS_CASH_balance.csv and credit_card_balance.csv in data/raw
export PYTHONPATH=src
python scripts/prepare_deep_data.py data/raw outputs/deep_cache        # about 30 s
python scripts/train_deep.py outputs/deep_cache transformer --seed 42  # also: static, lgbm, lgbm_seq; about 5 min on 2 cores
python scripts/compare_deep.py outputs/deep_cache outputs/tables
```

## What is in the box

| Path | Contents |
|---|---|
| `src/credit_risk/data_quality.py` | DQ register (keys, referential integrity, domains, date logic, sentinels, outliers, missingness) and cleaning rules with change counts |
| `src/credit_risk/features.py` | Application ratios; two-stage bureau aggregation (month → bureau loan → applicant): exposure, utilisation, overdue, enquiry recency, worst DPD, months since last delinquency |
| `src/credit_risk/spark_features.py` | The same bureau pipeline in **PySpark** for Spark / Databricks; verified identical to pandas on every column |
| `src/credit_risk/woe.py` | WoE binning: quantile fine classing, min-bin-size merging, **monotonic** trend enforcement, separate missing bin, IV |
| `src/credit_risk/scorecard.py` | IV + correlation selection, logistic regression with Wald p-values and VIF, sign checks, PDO points scaling (600 @ 50:1, PDO 20) |
| `src/credit_risk/models.py` | LightGBM challenger (early stopping, TreeSHAP), neural network with log-loss early stopping |
| `src/credit_risk/metrics.py` | Gini (bootstrap CI), KS, PSI/CSI, Hosmer–Lemeshow, calibration with binomial tests, gains/lift tables |
| `src/credit_risk/pipeline.py` | End-to-end run; writes `outputs/tables/*.csv`, `outputs/figures/*.png`, `reports/` |
| `outputs/tables/dashboard_holdout_scored.csv` | Scored holdout with score bands and segments, ready for a Power BI / Tableau dashboard (generated locally; git-ignored because it is row-level Kaggle data) |
| `notebooks/credit_risk_walkthrough.ipynb` | Step-by-step walkthrough, executed on the full data |
| `tests/` | 30 unit tests: bureau aggregation by hand, WoE/IV formula and monotonicity, PSI known values, PDO scaling, points-sum-to-score, Spark parity, end-to-end smoke test |

## Run it

```bash
pip install -r requirements.txt
bash scripts/run_all.sh data/raw          # tests, full pipeline (~3 min on 4 cores), notebook
# or just the model:
PYTHONPATH=src python -m credit_risk.pipeline --data-dir data/raw --out-dir outputs
# Spark parity check (needs pyspark + Java):
python scripts/spark_parity_check.py data/raw
```

## Repository conventions

MIT licence. CI (`.github/workflows/ci.yml`) runs ruff, the test suite and a pipeline smoke run on Python 3.10 to 3.12,
plus a PySpark parity job. See `CONTRIBUTING.md` for the ground rules, `CHANGELOG.md` for versions and
`SECURITY.md` for the data policy (the Kaggle data and row-level scores are never committed).

## Limitations

None of the Home Credit tables has calendar dates (all are days or months relative to the application), so no
out-of-time test is possible and the holdout is random. The test-population check covers bureau characteristics only;
supplying `application_test.csv` extends it to the full score.
TARGET is "payment difficulties", not a Basel 90+ DPD default. No reject inference. The other Home Credit tables
(previous applications, instalments) are not used yet; POS/cash and card balances are used only in the PyTorch extension.

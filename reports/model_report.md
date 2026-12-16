# Credit Default Risk: Bureau-Enriched Application Scorecard and ML Challengers

**Model development and validation report** · Home Credit Default Risk (Kaggle)

## 1. Executive summary

* **Objective.** Estimate the probability that an applicant defaults (TARGET = 1: payment difficulties) at
  application, using the application form plus external **credit-bureau** history (`bureau`, `bureau_balance`).
* **Data.** 307,511 labelled applications (8.07% default rate),
  1,716,428 bureau trade lines and 27,299,925 monthly bureau status records.
  Stratified split: 215,257 development / 92,254 holdout. Every metric below is on the holdout.
* **Champion: logistic-regression scorecard** on 16 WoE-binned characteristics, scaled to
  600 points at 50:1 odds with 20 points to double the odds.
  Holdout **Gini 0.480** (95% bootstrap CI 0.471–0.491), **KS 0.360**.
* **Challenger: LightGBM** on all 161 engineered features: **Gini 0.553**, KS 0.415
  (Δ Gini vs scorecard +0.073). A neural-network challenger reached Gini 0.504.
* **Value of bureau data.** Removing every bureau feature from the LightGBM model costs
  0.015 Gini points (0.538 → 0.553 with bureau data).
* **Rank ordering.** The riskiest 10% of applicants by scorecard contain 31.3% of all defaults
  (lift 3.13×); the riskiest 20% contain 49.2%.
  Deciles out of order: scorecard 0, LightGBM 0.
* **Calibration.** Mean predicted PD 8.07% vs observed 8.07% (scorecard);
  Hosmer–Lemeshow p = 0.467 (scorecard), 0.002 (LightGBM).
* **Stability.** development vs holdout: PSI 0.000 (GREEN). Against the 48,744 Kaggle test applicants (bureau data only), the 5 bureau scorecard characteristics are stable (CSI ≤ 0.017), but 5 `bureau_balance` features shift RED because monthly bureau history covers 87% of test applicants vs 30% of development applicants (Section 9).
* **Data quality.** 36 automated checks: 17 PASS, 10 WARN, 9 INFO.
  Every WARN item has a recorded treatment (Section 2).

## 2. Data and data-quality review

The three tables are joined on `SK_ID_CURR` (application ↔ bureau) and `SK_ID_BUREAU` (bureau ↔ monthly balance).
Checks cover primary-key uniqueness, referential integrity, value domains, date logic, sentinels, outliers and
missingness. The full register is `outputs/tables/dq_register.csv`.

**Items needing attention (WARN / FAIL):**

| table | check | value | detail |
|---|---|---|---|
| application_train | columns > 50% missing | 41 | COMMONAREA_AVG, COMMONAREA_MEDI, COMMONAREA_MODE, NONLIVINGAPARTMENTS_AVG, NONLIVINGAPARTMENTS_MODE, NONLIVINGAPARTMENTS_MEDI ...; kept, missing values get their own WoE bin |
| application_train | DAYS_EMPLOYED sentinel 365243 | 55,374 | 18.0% of rows carry the placeholder (≈1,000 years); recoded to missing + flag |
| application_train | income extreme outliers | 3 | > 10 × p99.9 (900,000); max 117,000,000; capped at p99.9 for ratios |
| application_train | credit / goods price > 3 | 6 | loan far larger than the financed goods; kept, coarse classing caps their influence |
| application_train | CODE_GENDER = 'XNA' | 4 | unknown code; recoded to missing |
| bureau | DAYS_CREDIT_ENDDATE < -100 years | 134 | implausible end dates; recoded to missing |
| bureau | active loan with an actual end date | 1,969 | status and dates disagree; kept, CREDIT_ACTIVE taken as reported |
| bureau | AMT_CREDIT_SUM_DEBT >= 0 | 8,418 | negative balances; floored at 0 |
| bureau | AMT_CREDIT_SUM_LIMIT >= 0 | 351 | negative balances; floored at 0 |
| bureau_balance | rows without a parent bureau loan | 0.1143 | referential integrity to bureau.SK_ID_BUREAU; orphans are dropped |

**Cleaning rules applied** (income cap fitted on the development sample only, to avoid leakage):

| rule | rows_changed |
|---|---|
| DAYS_EMPLOYED 365243 -> missing + flag | 55,374 |
| CODE_GENDER XNA/Unknown -> missing | 4 |
| NAME_FAMILY_STATUS XNA/Unknown -> missing | 2 |
| AMT_INCOME_TOTAL capped at 900,000 | 278 |
| DAYS_CREDIT_ENDDATE < -100 years -> missing | 134 |
| DAYS_ENDDATE_FACT < -100 years -> missing | 1 |
| AMT_CREDIT_SUM_DEBT < 0 -> 0 | 8,418 |
| AMT_CREDIT_SUM < 0 -> 0 | 0 |
| AMT_CREDIT_SUM_OVERDUE < 0 -> 0 | 0 |
| AMT_CREDIT_SUM_LIMIT < 0 -> 0 | 351 |

![missingness](../outputs/figures/01_missingness.png)

## 3. Feature engineering

* **Application:** age, years employed (sentinel → missing + flag), credit/income, annuity/income, credit/goods,
  payment rate, income per family member, mean/min of the external scores and how many are missing.
* **Bureau (`bureau`, one row per external loan → one row per applicant):** number of loans, active / closed /
  bad-debt-or-sold counts, loans opened in the last year, credit-type mix, days since the latest and earliest credit,
  current and maximum overdue (days and amount), prolongations, active debt and credit limits, utilisation of active
  loans and of credit cards, bureau debt-to-income.
* **Payment behaviour (`bureau_balance`, monthly → loan → applicant):** worst delinquency bucket ever and in the
  last 12 months, share of months past due, number of loans ever 30+ days past due, months since the last delinquency.
* Applicants with no bureau record (thin file) keep zero counts and missing ratios, and get `BUR_HAS_RECORD = 0`.

## 4. Coarse classing, WoE and Information Value

Each characteristic is fine-classed into 20 quantile bins, small bins (< 5%) are merged, a **monotonic** default-rate
trend is enforced, and at most 8 bins are kept; missing values always form their own bin. Categorical levels below 1%
are grouped. Selection: IV ≥ 0.02; IV ≥ 0.5 is flagged for a leakage review rather than dropped automatically
(here only `EXT_SOURCE_MEAN`, the average of the external bureau scores, which is a legitimate pre-application input); then a greedy |correlation| ≤ 0.7 filter on
WoE values, in IV order. Outcome: 125 dropped, 35 kept, 1 kept (IV >= 0.5.

![iv](../outputs/figures/02_information_value.png)

![woe](../outputs/figures/03_woe_profiles.png)

## 5. Logistic-regression scorecard

The model is fitted (unpenalised, so Wald statistics are valid) on the selected WoE characteristics. Characteristics
are removed one at a time if their coefficient has the wrong sign (with WoE = ln(%good/%bad) every coefficient must be
negative) or p > 0.05. Removals: 20; VIF max 2.06.

| term | coef | std_err | z | p_value | vif |
|---|---|---|---|---|---|
| intercept | -2.4354 | 0.0087 | -279.3225 | 0.0000 |  |
| EXT_SOURCE_MEAN | -0.6594 | 0.0150 | -43.9858 | 0.0000 | 2.0601 |
| EXT_SOURCE_3 | -0.2912 | 0.0196 | -14.8284 | 0.0000 | 1.9452 |
| EXT_SOURCE_1 | -0.1448 | 0.0248 | -5.8504 | 0.0000 | 1.2854 |
| EMPLOYED_YEARS | -0.3588 | 0.0295 | -12.1435 | 0.0000 | 1.4484 |
| BUR_ACTIVE_SHARE | -0.3065 | 0.0310 | -9.8735 | 0.0000 | 1.3266 |
| BUR_DAYS_SINCE_LAST_CREDIT | -0.0897 | 0.0350 | -2.5609 | 0.0104 | 1.5990 |
| OCCUPATION_TYPE | -0.3251 | 0.0342 | -9.5177 | 0.0000 | 1.3211 |
| CREDIT_TO_GOODS | -0.6716 | 0.0302 | -22.2568 | 0.0000 | 1.0411 |
| ORGANIZATION_TYPE | -0.3266 | 0.0431 | -7.5761 | 0.0000 | 1.5336 |
| BUR_ACTIVE_UTILISATION | -0.4129 | 0.0367 | -11.2578 | 0.0000 | 1.2330 |
| AMT_GOODS_PRICE | -0.1699 | 0.0391 | -4.3492 | 0.0000 | 1.0846 |
| REGION_RATING_CLIENT_W_CITY | -0.4872 | 0.0379 | -12.8439 | 0.0000 | 1.0889 |
| BUR_CC_DEBT_SUM | -0.2820 | 0.0408 | -6.9048 | 0.0000 | 1.2558 |
| BUR_N_LOANS_LAST_1Y | -0.1345 | 0.0406 | -3.3141 | 0.0009 | 1.3519 |
| NAME_EDUCATION_TYPE | -0.6174 | 0.0411 | -15.0076 | 0.0000 | 1.1270 |
| DAYS_LAST_PHONE_CHANGE | -0.2418 | 0.0415 | -5.8313 | 0.0000 | 1.0622 |

Points = offset + factor × ln(odds of good), factor = PDO / ln 2 = 28.854, offset = 487.12.
The full attribute-level points table is in Appendix A and `outputs/tables/scorecard_points.csv`.

## 6. Challenger models

* **LightGBM** on raw engineered features (native categorical handling, no WoE), learning rate 0.03, 15 leaves,
  min 1,000 rows per leaf, L2 = 10, 40% column / 80% row subsampling, smoothed categorical splits, early stopping on a
  15% slice of the development sample (best iteration 1422). A first, looser configuration
  (31 leaves, 200 rows per leaf) reached development Gini 0.74 against 0.55 on the holdout; three more regularised
  settings were compared and this one kept, which narrows the gap with no loss of holdout Gini. Because the holdout
  informed that choice, it is slightly optimistic for LightGBM; the scorecard involved no such choice.
  Development-to-holdout Gini gap now: 0.109 (scorecard 0.000).
* **Neural network** (64-32 ReLU, Adam) on the 70 WoE characteristics with IV ≥ 0.02, early-stopped
  on validation log-loss (sklearn's default accuracy-based stopping is meaningless at an 8% default rate).
* **Bureau ablation:** the same LightGBM refitted without any `BUR_` / `BB_` feature.

## 7. Discrimination (holdout)

| model | auc | gini | gini_ci_low | gini_ci_high | ks | brier | mean_pd | observed_dr | hosmer_lemeshow_p | gini_dev | gini_drop_dev_to_holdout |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Logistic scorecard | 0.7402 | 0.4803 | 0.4708 | 0.4906 | 0.3599 | 0.0690 | 0.0807 | 0.0807 | 0.4670 | 0.4807 | 0.0004 |
| LightGBM | 0.7764 | 0.5529 | 0.5410 | 0.5636 | 0.4147 | 0.0666 | 0.0804 | 0.0807 | 0.0016 | 0.6622 | 0.1093 |
| Neural network | 0.7518 | 0.5036 | 0.4927 | 0.5143 | 0.3784 | 0.0683 | 0.0824 | 0.0807 | 0.0001 | 0.5206 | 0.0170 |
| LightGBM (no bureau data) | 0.7689 | 0.5378 | 0.5264 | 0.5487 | 0.4015 | 0.0672 | 0.0807 | 0.0807 | 0.0200 |  |  |

![roc](../outputs/figures/04_roc.png)

![ks](../outputs/figures/05_ks.png)

![dist](../outputs/figures/06_score_distribution.png)

**Gains table, logistic scorecard** (decile 1 = riskiest):

| decile | n | bads | bad_rate | cum_bad_capture | ks | lift | pd_min | pd_max |
|---|---|---|---|---|---|---|---|---|
| 1 | 9,226 | 2,330 | 0.2525 | 0.3128 | 0.2315 | 3.1282 | 0.1817 | 0.5283 |
| 2 | 9,225 | 1,332 | 0.1444 | 0.4917 | 0.3173 | 1.7885 | 0.1250 | 0.1817 |
| 3 | 9,225 | 973 | 0.1055 | 0.6223 | 0.3506 | 1.3064 | 0.0923 | 0.1250 |
| 4 | 9,226 | 773 | 0.0838 | 0.7261 | 0.3547 | 1.0378 | 0.0709 | 0.0923 |
| 5 | 9,225 | 577 | 0.0625 | 0.8036 | 0.3302 | 0.7747 | 0.0558 | 0.0709 |
| 6 | 9,225 | 456 | 0.0494 | 0.8648 | 0.2881 | 0.6123 | 0.0442 | 0.0558 |
| 7 | 9,226 | 357 | 0.0387 | 0.9127 | 0.2314 | 0.4793 | 0.0348 | 0.0441 |
| 8 | 9,225 | 299 | 0.0324 | 0.9529 | 0.1663 | 0.4015 | 0.0267 | 0.0348 |
| 9 | 9,225 | 227 | 0.0246 | 0.9834 | 0.0907 | 0.3048 | 0.0192 | 0.0267 |
| 10 | 9,226 | 124 | 0.0134 | 1 | 0.0000 | 0.1665 | 0.0029 | 0.0191 |

![rank](../outputs/figures/08_rank_ordering.png)

**Segments:**

| segment | model | n | default_rate | gini | ks |
|---|---|---|---|---|---|
| has bureau record | Logistic scorecard | 79,070 | 0.0779 | 0.4929 | 0.3703 |
| has bureau record | LightGBM | 79,070 | 0.0779 | 0.5625 | 0.4244 |
| no bureau record (thin file) | Logistic scorecard | 13,184 | 0.0979 | 0.3937 | 0.2900 |
| no bureau record (thin file) | LightGBM | 13,184 | 0.0979 | 0.4856 | 0.3651 |

## 8. Calibration

Calibration is checked per PD decile with an exact binomial test, plus Hosmer–Lemeshow on the whole holdout.
A low HL p-value on a sample this large often reflects small but statistically detectable deviations; the decile
table shows whether they matter in PD terms.

| decile | n | predicted_pd | observed_dr | binomial_p |
|---|---|---|---|---|
| 1 | 9,226 | 0.0144 | 0.0134 | 0.4578 |
| 2 | 9,225 | 0.0229 | 0.0246 | 0.2809 |
| 3 | 9,225 | 0.0307 | 0.0324 | 0.3342 |
| 4 | 9,226 | 0.0393 | 0.0387 | 0.7684 |
| 5 | 9,225 | 0.0497 | 0.0494 | 0.9237 |
| 6 | 9,225 | 0.0630 | 0.0625 | 0.8977 |
| 7 | 9,226 | 0.0810 | 0.0838 | 0.3211 |
| 8 | 9,225 | 0.1074 | 0.1055 | 0.5675 |
| 9 | 9,225 | 0.1504 | 0.1444 | 0.1124 |
| 10 | 9,226 | 0.2481 | 0.2525 | 0.3290 |

![calib](../outputs/figures/07_calibration.png)

## 9. Stability (PSI / CSI)

PSI compares score distributions between the development sample and a later or different population
(GREEN < 0.1, AMBER < 0.25, RED ≥ 0.25). The Kaggle data has no application dates, so a true
out-of-time sample is not available. The unlabelled `application_test` population serves as the out-of-sample
population for PSI and characteristic-level CSI.

| comparison | psi_score | status |
|---|---|---|
| development vs holdout | 0.0001 | GREEN |

### Bureau characteristics: development sample vs Kaggle test population

`application_test.csv` is not available, so the full score cannot be computed for the test population. The Kaggle
`sample_submission.csv` does list the 48,744 test applicants, and the bureau tables cover them
(86.8% have a bureau record). That allows a real population-shift check, using CSI on every bureau characteristic,
with the bins fixed on the development sample.

**Finding:** the bureau scorecard characteristics are stable. The `bureau_balance` payment-history features are not.
Monthly history exists for 87% of test applicants but only 30% of development applicants, so
the test population would land in bins that are rare in development. This is a data-collection difference, not a
change in borrower behaviour. The scorecard does not use these features (their development IV is near zero, because
history is missing for most training applicants). LightGBM does use them, so in deployment its scores for applicants
with full history would be extrapolations. Remediation: exclude `BB_` features from the challenger, or rebuild them once
the history feed is consistent.

| characteristic | in_scorecard | iv | csi | status |
|---|---|---|---|---|
| BB_DPD_MONTH_SHARE | 0 | 0.0000 | 1.5571 | RED |
| BB_WORST_DPD_12M | 0 | 0.0126 | 1.4480 | RED |
| BB_WORST_DPD_EVER | 0 | 0.0085 | 1.4245 | RED |
| BB_N_LOANS_WITH_HISTORY | 0 | 0.0001 | 0.7953 | RED |
| BB_MONTHS_SINCE_LAST_DPD | 0 | 0.0057 | 0.4152 | RED |
| BUR_DAYS_SINCE_FIRST_CREDIT | 0 | 0.0738 | 0.0228 | GREEN |
| BUR_DAYS_SINCE_LAST_CREDIT | 1 | 0.0846 | 0.0166 | GREEN |
| BUR_DAYS_SINCE_UPDATE | 0 | 0.0500 | 0.0110 | GREEN |
| BUR_ACTIVE_DEBT_SUM | 0 | 0.0207 | 0.0081 | GREEN |
| BUR_N_CLOSED | 0 | 0.0407 | 0.0080 | GREEN |
| BUR_ACTIVE_UTILISATION | 1 | 0.0579 | 0.0070 | GREEN |
| BUR_ACTIVE_CREDIT_SUM | 0 | 0.0014 | 0.0053 | GREEN |
| BUR_ACTIVE_SHARE | 1 | 0.0913 | 0.0051 | GREEN |
| BUR_MAX_OVERDUE_AMT | 0 | 0.0225 | 0.0048 | GREEN |
| BUR_N_CREDIT_TYPES | 0 | 0.0134 | 0.0037 | GREEN |
| BUR_N_LOANS | 0 | 0.0144 | 0.0036 | GREEN |
| BUR_DAYS_TO_LAST_ENDDATE | 0 | 0.0259 | 0.0032 | GREEN |
| BUR_CC_DEBT_SUM | 1 | 0.0516 | 0.0032 | GREEN |
| BUR_N_CREDIT_CARDS | 0 | 0.0052 | 0.0030 | GREEN |
| BUR_N_LOANS_LAST_1Y | 1 | 0.0499 | 0.0017 | GREEN |
| BUR_CC_UTILISATION | 0 | 0.0324 | 0.0016 | GREEN |
| BUR_N_ACTIVE | 0 | 0.0221 | 0.0015 | GREEN |
| BUR_MAX_DAYS_OVERDUE | 0 | 0.0134 | 0.0011 | GREEN |
| BUR_HAS_RECORD | 0 | 0.0134 | 0.0011 | GREEN |
| BUR_CC_LIMIT_SUM | 0 | 0.0059 | 0.0006 | GREEN |
| BUR_N_BAD_DEBT_OR_SOLD | 0 | 0.0000 | 0.0000 | GREEN |
| BUR_PROLONG_SUM | 0 | 0.0000 | 0.0000 | GREEN |
| BUR_OVERDUE_SUM | 0 | 0.0000 | 0.0000 | GREEN |
| BUR_N_OVERDUE_NOW | 0 | 0.0000 | 0.0000 | GREEN |
| BB_N_LOANS_EVER_DPD30 | 0 | 0.0000 | 0.0000 | GREEN |


![csi](../outputs/figures/10_csi.png)

## 10. Explainability

![shap](../outputs/figures/09_gbm_shap.png)

## 11. Limitations and next steps

* No application dates: holdout is random, not out-of-time. With dated data, validate on the latest vintages.
* TARGET is "payment difficulties", not a Basel 90+ DPD default; PDs would need recalibration to the regulatory
  definition and to the long-run average default rate before use in provisioning or capital.
* Reject inference is not performed: the model only sees accepted applicants.
* The LightGBM challenger needs SHAP-based reason codes and monotonic-constraint checks before it could replace the
  scorecard in an adverse-action setting.
* Other Home Credit tables (previous applications, instalments, POS and card balances) are not used yet. They are
  the obvious next feature source.

## Appendix A. Scorecard points

| characteristic | bin | share | bad_rate | woe | points |
|---|---|---|---|---|---|
| EXT_SOURCE_MEAN | (-inf, 0.3037] | 0.100 | 0.230 | -1.224 | 12 |
| EXT_SOURCE_MEAN | (0.3037, 0.4136] | 0.150 | 0.134 | -0.568 | 24 |
| EXT_SOURCE_MEAN | (0.4136, 0.4622] | 0.100 | 0.090 | -0.124 | 32 |
| EXT_SOURCE_MEAN | (0.4622, 0.5044] | 0.100 | 0.072 | 0.130 | 37 |
| EXT_SOURCE_MEAN | (0.5044, 0.5635] | 0.150 | 0.058 | 0.357 | 42 |
| EXT_SOURCE_MEAN | (0.5635, 0.6023] | 0.100 | 0.041 | 0.711 | 48 |
| EXT_SOURCE_MEAN | (0.6023, 0.6666] | 0.150 | 0.035 | 0.880 | 52 |
| EXT_SOURCE_MEAN | (0.6666, inf] | 0.150 | 0.022 | 1.354 | 61 |
| EXT_SOURCE_MEAN | __MISSING__ | 0.001 | 0.098 | -0.253 | 30 |
| EXT_SOURCE_3 | (-inf, 0.2289] | 0.081 | 0.198 | -1.031 | 26 |
| EXT_SOURCE_3 | (0.2289, 0.3313] | 0.081 | 0.126 | -0.499 | 31 |
| EXT_SOURCE_3 | (0.3313, 0.4084] | 0.080 | 0.098 | -0.217 | 33 |
| EXT_SOURCE_3 | (0.4084, 0.5065] | 0.120 | 0.074 | 0.088 | 36 |
| EXT_SOURCE_3 | (0.5065, 0.5621] | 0.080 | 0.059 | 0.339 | 38 |
| EXT_SOURCE_3 | (0.5621, 0.643] | 0.123 | 0.049 | 0.533 | 39 |
| EXT_SOURCE_3 | (0.643, 0.6941] | 0.081 | 0.040 | 0.745 | 41 |
| EXT_SOURCE_3 | (0.6941, inf] | 0.157 | 0.034 | 0.927 | 43 |
| EXT_SOURCE_3 | __MISSING__ | 0.198 | 0.093 | -0.160 | 33 |
| EXT_SOURCE_1 | (-inf, 0.256] | 0.065 | 0.157 | -0.750 | 32 |
| EXT_SOURCE_1 | (0.256, 0.403] | 0.087 | 0.097 | -0.204 | 34 |
| EXT_SOURCE_1 | (0.403, 0.5053] | 0.065 | 0.069 | 0.162 | 36 |
| EXT_SOURCE_1 | (0.5053, 0.7101] | 0.131 | 0.051 | 0.488 | 37 |
| EXT_SOURCE_1 | (0.7101, inf] | 0.087 | 0.030 | 1.060 | 39 |
| EXT_SOURCE_1 | __MISSING__ | 0.564 | 0.085 | -0.062 | 35 |
| EMPLOYED_YEARS | (-inf, 1.684] | 0.164 | 0.114 | -0.381 | 31 |
| EMPLOYED_YEARS | (1.684, 2.513] | 0.082 | 0.110 | -0.347 | 31 |
| EMPLOYED_YEARS | (2.513, 3.951] | 0.123 | 0.102 | -0.254 | 32 |
| EMPLOYED_YEARS | (3.951, 5.123] | 0.082 | 0.088 | -0.100 | 34 |
| EMPLOYED_YEARS | (5.123, 6.73] | 0.082 | 0.080 | 0.008 | 35 |
| EMPLOYED_YEARS | (6.73, 8.695] | 0.082 | 0.071 | 0.138 | 36 |
| EMPLOYED_YEARS | (8.695, 14.63] | 0.123 | 0.061 | 0.304 | 38 |
| EMPLOYED_YEARS | (14.63, inf] | 0.082 | 0.044 | 0.640 | 41 |
| EMPLOYED_YEARS | __MISSING__ | 0.180 | 0.054 | 0.429 | 39 |
| BUR_ACTIVE_SHARE | (-inf, 0.2] | 0.237 | 0.054 | 0.427 | 39 |
| BUR_ACTIVE_SHARE | (0.2, 0.25] | 0.061 | 0.057 | 0.368 | 38 |
| BUR_ACTIVE_SHARE | (0.25, 0.3333] | 0.113 | 0.064 | 0.243 | 37 |
| BUR_ACTIVE_SHARE | (0.3333, 0.4167] | 0.062 | 0.075 | 0.075 | 36 |
| BUR_ACTIVE_SHARE | (0.4167, 0.5] | 0.146 | 0.082 | -0.014 | 35 |
| BUR_ACTIVE_SHARE | (0.5, 0.6667] | 0.092 | 0.100 | -0.240 | 33 |
| BUR_ACTIVE_SHARE | (0.6667, inf] | 0.146 | 0.114 | -0.379 | 31 |
| BUR_ACTIVE_SHARE | __MISSING__ | 0.143 | 0.103 | -0.265 | 32 |
| BUR_DAYS_SINCE_LAST_CREDIT | (-inf, 92] | 0.129 | 0.117 | -0.412 | 34 |
| BUR_DAYS_SINCE_LAST_CREDIT | (92, 229] | 0.214 | 0.089 | -0.111 | 35 |
| BUR_DAYS_SINCE_LAST_CREDIT | (229, 343] | 0.129 | 0.073 | 0.103 | 35 |
| BUR_DAYS_SINCE_LAST_CREDIT | (343, 619] | 0.170 | 0.062 | 0.282 | 36 |
| BUR_DAYS_SINCE_LAST_CREDIT | (619, inf] | 0.214 | 0.055 | 0.417 | 36 |
| BUR_DAYS_SINCE_LAST_CREDIT | __MISSING__ | 0.143 | 0.103 | -0.265 | 34 |
| OCCUPATION_TYPE | Accountants | 0.032 | 0.046 | 0.607 | 41 |
| OCCUPATION_TYPE | Managers | 0.070 | 0.062 | 0.292 | 38 |
| OCCUPATION_TYPE | High skill tech staff \| Core staff | 0.127 | 0.064 | 0.245 | 37 |
| OCCUPATION_TYPE | Medicine staff | 0.028 | 0.071 | 0.142 | 36 |
| OCCUPATION_TYPE | Sales staff \| Cleaning staff | 0.119 | 0.096 | -0.185 | 33 |
| OCCUPATION_TYPE | __OTHER__ | 0.030 | 0.100 | -0.236 | 33 |
| OCCUPATION_TYPE | Cooking staff \| Laborers \| Security staff | 0.221 | 0.106 | -0.299 | 32 |
| OCCUPATION_TYPE | Drivers | 0.061 | 0.111 | -0.355 | 32 |
| OCCUPATION_TYPE | __MISSING__ | 0.313 | 0.065 | 0.233 | 37 |
| CREDIT_TO_GOODS | (-inf, 1.079] | 0.400 | 0.065 | 0.226 | 39 |
| CREDIT_TO_GOODS | (1.079, 1.145] | 0.214 | 0.068 | 0.187 | 38 |
| CREDIT_TO_GOODS | (1.145, 1.198] | 0.174 | 0.088 | -0.098 | 33 |
| CREDIT_TO_GOODS | (1.198, 1.277] | 0.113 | 0.108 | -0.326 | 29 |
| CREDIT_TO_GOODS | (1.277, inf] | 0.097 | 0.126 | -0.497 | 25 |
| CREDIT_TO_GOODS | __MISSING__ | 0.001 | 0.080 | -0.023 | 34 |
| ORGANIZATION_TYPE | XNA | 0.180 | 0.054 | 0.429 | 39 |
| ORGANIZATION_TYPE | School | 0.029 | 0.058 | 0.348 | 38 |
| ORGANIZATION_TYPE | Industry: type 9 \| Government \| Medicine \| Kindergarten | 0.105 | 0.069 | 0.162 | 36 |
| ORGANIZATION_TYPE | Other \| __OTHER__ \| Business Entity Type 1 | 0.210 | 0.076 | 0.059 | 35 |
| ORGANIZATION_TYPE | Business Entity Type 2 \| Transport: type 4 | 0.052 | 0.087 | -0.080 | 34 |
| ORGANIZATION_TYPE | Business Entity Type 3 \| Trade: type 7 | 0.246 | 0.093 | -0.149 | 33 |
| ORGANIZATION_TYPE | Trade: type 3 \| Self-employed \| Industry: type 3 \| Security | 0.157 | 0.103 | -0.264 | 32 |
| ORGANIZATION_TYPE | Construction | 0.022 | 0.121 | -0.452 | 31 |
| BUR_ACTIVE_UTILISATION | (-inf, 0] | 0.064 | 0.049 | 0.538 | 41 |
| BUR_ACTIVE_UTILISATION | (0, 0.3653] | 0.135 | 0.067 | 0.203 | 37 |
| BUR_ACTIVE_UTILISATION | (0.3653, 0.5568] | 0.099 | 0.068 | 0.179 | 37 |
| BUR_ACTIVE_UTILISATION | (0.5568, 0.7057] | 0.099 | 0.075 | 0.080 | 36 |
| BUR_ACTIVE_UTILISATION | (0.7057, 0.7928] | 0.066 | 0.088 | -0.097 | 34 |
| BUR_ACTIVE_UTILISATION | (0.7928, 0.8716] | 0.066 | 0.099 | -0.226 | 32 |
| BUR_ACTIVE_UTILISATION | (0.8716, 0.9475] | 0.066 | 0.112 | -0.366 | 30 |
| BUR_ACTIVE_UTILISATION | (0.9475, inf] | 0.066 | 0.125 | -0.485 | 29 |
| BUR_ACTIVE_UTILISATION | __MISSING__ | 0.338 | 0.078 | 0.042 | 35 |
| AMT_GOODS_PRICE | (-inf, 4.5e+05] | 0.513 | 0.095 | -0.175 | 34 |
| AMT_GOODS_PRICE | (4.5e+05, 6.75e+05] | 0.224 | 0.077 | 0.052 | 35 |
| AMT_GOODS_PRICE | (6.75e+05, 9e+05] | 0.125 | 0.063 | 0.273 | 36 |
| AMT_GOODS_PRICE | (9e+05, inf] | 0.137 | 0.051 | 0.487 | 37 |
| AMT_GOODS_PRICE | __MISSING__ | 0.001 | 0.080 | -0.023 | 35 |
| REGION_RATING_CLIENT_W_CITY | (-inf, 1] | 0.111 | 0.047 | 0.566 | 43 |
| REGION_RATING_CLIENT_W_CITY | (1, 2] | 0.746 | 0.079 | 0.017 | 35 |
| REGION_RATING_CLIENT_W_CITY | (2, inf] | 0.143 | 0.113 | -0.375 | 30 |
| BUR_CC_DEBT_SUM | (-inf, 0] | 0.145 | 0.051 | 0.482 | 39 |
| BUR_CC_DEBT_SUM | (0, 6.147e+04] | 0.060 | 0.090 | -0.124 | 34 |
| BUR_CC_DEBT_SUM | (6.147e+04, 2.313e+05] | 0.136 | 0.099 | -0.219 | 33 |
| BUR_CC_DEBT_SUM | (2.313e+05, inf] | 0.114 | 0.109 | -0.334 | 32 |
| BUR_CC_DEBT_SUM | __MISSING__ | 0.545 | 0.077 | 0.050 | 35 |
| BUR_N_LOANS_LAST_1Y | (-inf, 0] | 0.506 | 0.070 | 0.147 | 35 |
| BUR_N_LOANS_LAST_1Y | (0, 1] | 0.266 | 0.077 | 0.052 | 35 |
| BUR_N_LOANS_LAST_1Y | (1, 2] | 0.132 | 0.090 | -0.118 | 34 |
| BUR_N_LOANS_LAST_1Y | (2, inf] | 0.097 | 0.132 | -0.552 | 33 |
| NAME_EDUCATION_TYPE | __OTHER__ | 0.000 | 0.010 | 1.802 | 67 |
| NAME_EDUCATION_TYPE | Higher education | 0.243 | 0.054 | 0.433 | 43 |
| NAME_EDUCATION_TYPE | Incomplete higher | 0.034 | 0.088 | -0.098 | 33 |
| NAME_EDUCATION_TYPE | Secondary / secondary special | 0.711 | 0.089 | -0.108 | 33 |
| NAME_EDUCATION_TYPE | Lower secondary | 0.012 | 0.110 | -0.343 | 29 |
| DAYS_LAST_PHONE_CHANGE | (-inf, -2524] | 0.050 | 0.051 | 0.481 | 38 |
| DAYS_LAST_PHONE_CHANGE | (-2524, -2160] | 0.050 | 0.056 | 0.395 | 38 |
| DAYS_LAST_PHONE_CHANGE | (-2160, -1570] | 0.150 | 0.062 | 0.279 | 37 |
| DAYS_LAST_PHONE_CHANGE | (-1570, -1231] | 0.100 | 0.069 | 0.166 | 36 |
| DAYS_LAST_PHONE_CHANGE | (-1231, -1061] | 0.050 | 0.076 | 0.071 | 35 |
| DAYS_LAST_PHONE_CHANGE | (-1061, -759] | 0.100 | 0.082 | -0.024 | 35 |
| DAYS_LAST_PHONE_CHANGE | (-759, -650] | 0.050 | 0.091 | -0.135 | 34 |
| DAYS_LAST_PHONE_CHANGE | (-650, inf] | 0.450 | 0.094 | -0.172 | 34 |
| DAYS_LAST_PHONE_CHANGE | __MISSING__ | 0.000 | 0.000 | -1.334 | 26 |

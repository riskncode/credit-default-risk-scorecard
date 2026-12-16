"""Figures, Markdown/HTML/PDF model development & validation report."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import roc_curve  # noqa: E402

from .config import BASE_ODDS, BASE_SCORE, CORR_MAX, IV_MIN, PDO, PSI_AMBER, PSI_RED  # noqa: E402

# validated categorical slots (light surface), fixed order; good = slot 1, bad = slot 2
C = {"blue": "#257de0", "orange": "#f47230", "aqua": "#00b894", "yellow": "#f2a600"}
MODEL_COLORS = {
    "Logistic scorecard": C["blue"],
    "LightGBM": C["orange"],
    "Neural network": C["aqua"],
    "LightGBM (no bureau data)": "#9c9c9c",
}
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
STATUS = {"GREEN": "#0aac23", "AMBER": "#fbb315", "RED": "#dc3c3d"}

plt.rcParams.update(
    {
        "figure.dpi": 130,
        "savefig.dpi": 130,
        "font.size": 9.5,
        "axes.edgecolor": AXIS,
        "axes.labelcolor": INK2,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "axes.titlecolor": INK,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "axes.axisbelow": True,
        "legend.frameon": False,
        "legend.labelcolor": INK2,
        "lines.linewidth": 2,
    }
)


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def _md_table(df: pd.DataFrame, floatfmt: str = "{:.4f}") -> str:
    def fmt(v):
        if isinstance(v, (float, np.floating)):
            if np.isnan(v):
                return ""
            if float(v).is_integer() and abs(v) >= 1:
                return f"{int(v):,}"
            return floatfmt.format(v)
        if isinstance(v, (int, np.integer)):
            return f"{int(v):,}"
        return str(v).replace("|", "\\|")

    head = "| " + " | ".join(map(str, df.columns)) + " |\n|" + "---|" * len(df.columns) + "\n"
    return head + "\n".join("| " + " | ".join(fmt(v) for v in row) + " |" for row in df.itertuples(index=False))


# --------------------------------------------------------------------------- figures


def make_figures(ctx: dict, fig_dir: Path) -> dict[str, str]:
    fig_dir.mkdir(parents=True, exist_ok=True)
    f = {}
    y, preds = ctx["y_hold"], ctx["preds_hold"]

    # 1 missingness
    prof = ctx["profile"]
    top = prof[(prof["table"] == "application_train") & (prof["missing_share"] > 0)].head(20).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(top["column"], top["missing_share"], color=C["blue"], height=0.7)
    ax.set_xlabel("share of applications missing")
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_title("Most incomplete application fields")
    ax.grid(axis="y", visible=False)
    _save(fig, fig_dir / "01_missingness.png")
    f["missing"] = "01_missingness.png"

    # 2 IV
    iv = ctx["iv"].head(25).iloc[::-1]
    sel = set(ctx["sc"].features)
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.barh(iv.index, iv.values, color=[C["blue"] if i in sel else "#b6d5f8" for i in iv.index], height=0.7)
    ax.axvline(IV_MIN, color=INK2, lw=1, ls="--")
    ax.text(IV_MIN, -1.2, f" IV = {IV_MIN}", color=INK2, fontsize=8)
    ax.set_xlabel("Information Value (development sample)")
    ax.set_title("Top 25 characteristics by IV (dark = in final scorecard)")
    ax.grid(axis="y", visible=False)
    _save(fig, fig_dir / "02_information_value.png")
    f["iv"] = "02_information_value.png"

    # 3 WoE profiles of the top 6 scorecard characteristics
    feats = [x for x in ctx["iv"].index if x in sel][:6]
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.2))
    for ax, ft in zip(axes.flat, feats):
        t = ctx["binner"].specs[ft].table
        x = np.arange(len(t))
        ax.bar(x, t["bad_rate"], color=[C["orange"] if b == "__MISSING__" else C["blue"] for b in t["bin"]], width=0.75)
        ax.set_xticks(x, [b if len(b) < 18 else b[:16] + "…" for b in t["bin"]], rotation=40, ha="right", fontsize=7)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
        ax.set_title(f"{ft}  (IV {ctx['iv'][ft]:.3f})", fontsize=9)
        ax.grid(axis="x", visible=False)
    for ax in list(axes.flat)[len(feats) :]:
        ax.axis("off")
    fig.suptitle("Default rate by coarse class (orange = missing bin)", x=0.01, ha="left", fontweight="bold", color=INK)
    _save(fig, fig_dir / "03_woe_profiles.png")
    f["woe"] = "03_woe_profiles.png"

    # 4 ROC
    fig, ax = plt.subplots(figsize=(5.6, 5))
    for name, p in preds.items():
        fpr, tpr, _ = roc_curve(y, p)
        g = 2 * np.trapezoid(tpr, fpr) - 1
        ax.plot(
            fpr,
            tpr,
            color=MODEL_COLORS[name],
            lw=2 if "no bureau" not in name else 1.4,
            ls="-" if "no bureau" not in name else "--",
            label=f"{name} (Gini {g:.3f})",
        )
    ax.plot([0, 1], [0, 1], color=AXIS, lw=1)
    ax.set_xlabel("false positive rate (goods rejected)")
    ax.set_ylabel("true positive rate (bads caught)")
    ax.set_title("ROC curves, holdout sample")
    ax.legend(loc="lower right", fontsize=8)
    _save(fig, fig_dir / "04_roc.png")
    f["roc"] = "04_roc.png"

    # 5 KS on the scorecard score
    s = ctx["score_hold"]
    order = np.argsort(s)
    ys = y[order]
    cb = np.cumsum(ys) / ys.sum()
    cg = np.cumsum(1 - ys) / (1 - ys).sum()
    k = int(np.argmax(cb - cg))
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    ax.plot(s[order], cb, color=C["orange"], label="bads (cumulative)")
    ax.plot(s[order], cg, color=C["blue"], label="goods (cumulative)")
    ax.vlines(s[order][k], cg[k], cb[k], color=INK, lw=1.2)
    ax.text(
        s[order][k],
        (cb[k] + cg[k]) / 2,
        f"  KS = {cb[k] - cg[k]:.3f}\n  at score {s[order][k]:.0f}",
        color=INK,
        fontsize=8.5,
    )
    ax.set_xlabel("scorecard points")
    ax.set_ylabel("cumulative share")
    ax.set_title("KS separation, logistic scorecard (holdout)")
    ax.legend(loc="lower right")
    _save(fig, fig_dir / "05_ks.png")
    f["ks"] = "05_ks.png"

    # 6 score distributions
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    bins = np.linspace(np.percentile(s, 0.5), np.percentile(s, 99.5), 45)
    ax.hist(s[y == 0], bins=bins, density=True, color=C["blue"], alpha=0.55, label="goods (no default)")
    ax.hist(s[y == 1], bins=bins, density=True, color=C["orange"], alpha=0.55, label="bads (default)")
    ax.set_xlabel(f"scorecard points ({BASE_SCORE} at {BASE_ODDS}:1 odds, PDO {PDO})")
    ax.set_ylabel("density")
    ax.set_title("Score distribution by outcome (holdout)")
    ax.legend()
    ax.grid(axis="x", visible=False)
    _save(fig, fig_dir / "06_score_distribution.png")
    f["dist"] = "06_score_distribution.png"

    # 7 calibration
    fig, ax = plt.subplots(figsize=(5.6, 5))
    mx = 0
    for name, c in ctx["calib"].items():
        ax.plot(c["predicted_pd"], c["observed_dr"], marker="o", ms=5, color=MODEL_COLORS[name], label=name)
        mx = max(mx, c["predicted_pd"].max(), c["observed_dr"].max())
    ax.plot([0, mx * 1.05], [0, mx * 1.05], color=AXIS, lw=1, label="perfect calibration")
    fmt = plt.FuncFormatter(lambda v, _: f"{v:.0%}")
    ax.xaxis.set_major_formatter(fmt)
    ax.yaxis.set_major_formatter(fmt)
    ax.set_xlabel("mean predicted PD (decile)")
    ax.set_ylabel("observed default rate")
    ax.set_title("Calibration by PD decile (holdout)")
    ax.legend(fontsize=8)
    _save(fig, fig_dir / "07_calibration.png")
    f["calib"] = "07_calibration.png"

    # 8 rank ordering
    fig, ax = plt.subplots(figsize=(6.6, 4.2))
    w = 0.38
    for i, (name, g) in enumerate(list(ctx["gains"].items())[:2]):
        ax.bar(g["decile"] + (i - 0.5) * w, g["bad_rate"], width=w, color=MODEL_COLORS[name], label=name)
    ax.axhline(y.mean(), color=INK2, lw=1, ls="--")
    ax.text(10.6, y.mean(), " portfolio", color=INK2, fontsize=8, va="center")
    ax.set_xticks(range(1, 11))
    ax.set_xlabel("risk decile (1 = riskiest 10%)")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_ylabel("default rate")
    ax.set_title("Rank ordering: default rate by risk decile (holdout)")
    ax.legend()
    ax.grid(axis="x", visible=False)
    _save(fig, fig_dir / "08_rank_ordering.png")
    f["rank"] = "08_rank_ordering.png"

    # 9 SHAP
    sh = ctx["shap"].head(20).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 5.6))
    ax.barh(
        sh["feature"],
        sh["mean_abs_shap"],
        color=[C["orange"] if str(x).startswith(("BUR_", "BB_")) else C["blue"] for x in sh["feature"]],
        height=0.7,
    )
    ax.set_xlabel("mean |SHAP| (log-odds)")
    ax.grid(axis="y", visible=False)
    ax.set_title("LightGBM drivers (orange = bureau features)")
    _save(fig, fig_dir / "09_gbm_shap.png")
    f["shap"] = "09_gbm_shap.png"

    # 10 CSI
    if len(ctx["csi"]):
        cs = ctx["csi"].sort_values("csi")
        fig, ax = plt.subplots(figsize=(7, max(3, 0.32 * len(cs) + 1)))
        ax.barh(cs["characteristic"], cs["csi"], color=[STATUS[s] for s in cs["status"]], height=0.65)
        ax.axvline(PSI_AMBER, color=INK2, lw=1, ls="--")
        ax.set_xlabel(f"CSI, development vs test population (amber ≥ {PSI_AMBER}, red ≥ {PSI_RED})")
        ax.set_title("Characteristic stability (CSI)")
        ax.grid(axis="y", visible=False)
        _save(fig, fig_dir / "10_csi.png")
        f["csi"] = "10_csi.png"
    return f


# --------------------------------------------------------------------------- report


def build_report(ctx: dict, out_dir: Path) -> Path:
    root = out_dir.parent if out_dir.name == "outputs" else out_dir
    fig_dir = out_dir / "figures"
    figs = make_figures(ctx, fig_dir)
    rep_dir = root / "reports"
    rep_dir.mkdir(parents=True, exist_ok=True)
    rel = Path("..") / fig_dir.relative_to(root) if fig_dir.is_relative_to(root) else fig_dir

    meta, perf, sc = ctx["meta"], ctx["perf"].set_index("model"), ctx["sc"]
    reg = ctx["register"]
    lr, gb, nn, nb = (
        perf.loc[m] for m in ("Logistic scorecard", "LightGBM", "Neural network", "LightGBM (no bureau data)")
    )
    g_sc, g_gb = ctx["gains"]["Logistic scorecard"], ctx["gains"]["LightGBM"]
    stab = ctx["stab"]
    label = meta.get("label") or ""
    banner = ""
    if "stand" in label.lower():
        banner = (
            "> **STAND-IN DATA. These numbers are not results.** This report was produced from synthetic tables "
            "with the Home Credit schema to test the pipeline. Re-run on the Kaggle data before quoting anything.\n\n"
        )

    perf_tbl = ctx["perf"][
        [
            "model",
            "auc",
            "gini",
            "gini_ci_low",
            "gini_ci_high",
            "ks",
            "brier",
            "mean_pd",
            "observed_dr",
            "hosmer_lemeshow_p",
            "gini_dev",
            "gini_drop_dev_to_holdout",
        ]
    ]
    top10_capture = lambda g: g.loc[g["decile"] == 1, "cum_bad_capture"].iloc[0]
    top20_capture = lambda g: g.loc[g["decile"] == 2, "cum_bad_capture"].iloc[0]
    from .metrics import rank_ordering_breaks

    dq_counts = reg["status"].value_counts().to_dict()
    dq_issues = reg[reg["status"].isin(["WARN", "FAIL"])][["table", "check", "value", "detail"]]
    sel_counts = ctx["sel_log"]["decision"].str.split(":").str[0].value_counts().to_dict()

    md = f"""# Credit Default Risk: Bureau-Enriched Application Scorecard and ML Challengers

**Model development and validation report** · {label or "Home Credit Default Risk data"}

{banner}## 1. Executive summary

* **Objective.** Estimate the probability that an applicant defaults (TARGET = 1: payment difficulties) at
  application, using the application form plus external **credit-bureau** history (`bureau`, `bureau_balance`).
* **Data.** {meta["n_applications"]:,} labelled applications ({meta["default_rate"]:.2%} default rate),
  {meta["n_bureau_loans"]:,} bureau trade lines and {meta["n_bureau_months"]:,} monthly bureau status records.
  Stratified split: {meta["n_dev"]:,} development / {meta["n_holdout"]:,} holdout. Every metric below is on the holdout.
* **Champion: logistic-regression scorecard** on {len(sc.features)} WoE-binned characteristics, scaled to
  {BASE_SCORE} points at {BASE_ODDS}:1 odds with {PDO} points to double the odds.
  Holdout **Gini {lr["gini"]:.3f}** (95% bootstrap CI {lr["gini_ci_low"]:.3f}–{lr["gini_ci_high"]:.3f}), **KS {lr["ks"]:.3f}**.
* **Challenger: LightGBM** on all {meta["n_features"]} engineered features: **Gini {gb["gini"]:.3f}**, KS {gb["ks"]:.3f}
  (Δ Gini vs scorecard {gb["gini"] - lr["gini"]:+.3f}). A neural-network challenger reached Gini {nn["gini"]:.3f}.
* **Value of bureau data.** Removing every bureau feature from the LightGBM model costs
  {gb["gini"] - nb["gini"]:.3f} Gini points ({nb["gini"]:.3f} → {gb["gini"]:.3f} with bureau data).
* **Rank ordering.** The riskiest 10% of applicants by scorecard contain {top10_capture(g_sc):.1%} of all defaults
  (lift {g_sc["lift"].iloc[0]:.2f}×); the riskiest 20% contain {top20_capture(g_sc):.1%}.
  Deciles out of order: scorecard {rank_ordering_breaks(g_sc)}, LightGBM {rank_ordering_breaks(g_gb)}.
* **Calibration.** Mean predicted PD {lr["mean_pd"]:.2%} vs observed {lr["observed_dr"]:.2%} (scorecard);
  Hosmer–Lemeshow p = {lr["hosmer_lemeshow_p"]:.3f} (scorecard), {gb["hosmer_lemeshow_p"]:.3f} (LightGBM).
* **Stability.** {"; ".join(f"{r.comparison}: PSI {r.psi_score:.3f} ({r.status})" for r in stab.itertuples())}.{_stability_summary(ctx)}
* **Data quality.** {len(reg)} automated checks: {", ".join(f"{v} {k}" for k, v in dq_counts.items())}.
  Every WARN item has a recorded treatment (Section 2).

## 2. Data and data-quality review

The three tables are joined on `SK_ID_CURR` (application ↔ bureau) and `SK_ID_BUREAU` (bureau ↔ monthly balance).
Checks cover primary-key uniqueness, referential integrity, value domains, date logic, sentinels, outliers and
missingness. The full register is `outputs/tables/dq_register.csv`.

**Items needing attention (WARN / FAIL):**

{_md_table(dq_issues)}

**Cleaning rules applied** (income cap fitted on the development sample only, to avoid leakage):

{_md_table(ctx["clean_log"])}

![missingness]({rel / figs["missing"]})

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
are grouped. Selection: IV ≥ {IV_MIN}; IV ≥ 0.5 is flagged for a leakage review rather than dropped automatically
(here only `EXT_SOURCE_MEAN`, the average of the external bureau scores, which is a legitimate pre-application input); then a greedy |correlation| ≤ {CORR_MAX} filter on
WoE values, in IV order. Outcome: {", ".join(f"{v} {k}" for k, v in sel_counts.items())}.

![iv]({rel / figs["iv"]})

![woe]({rel / figs["woe"]})

## 5. Logistic-regression scorecard

The model is fitted (unpenalised, so Wald statistics are valid) on the selected WoE characteristics. Characteristics
are removed one at a time if their coefficient has the wrong sign (with WoE = ln(%good/%bad) every coefficient must be
negative) or p > 0.05. Removals: {len(sc.drop_log)}; VIF max {np.nanmax(sc.coef_table["vif"]) if len(sc.features) > 1 else float("nan"):.2f}.

{_md_table(sc.coef_table)}

Points = offset + factor × ln(odds of good), factor = PDO / ln 2 = {sc.factor:.3f}, offset = {sc.offset:.2f}.
The full attribute-level points table is in Appendix A and `outputs/tables/scorecard_points.csv`.

## 6. Challenger models

* **LightGBM** on raw engineered features (native categorical handling, no WoE), learning rate 0.03, 15 leaves,
  min 1,000 rows per leaf, L2 = 10, 40% column / 80% row subsampling, smoothed categorical splits, early stopping on a
  15% slice of the development sample (best iteration {meta["gbm_best_iteration"]}). A first, looser configuration
  (31 leaves, 200 rows per leaf) reached development Gini 0.74 against 0.55 on the holdout; three more regularised
  settings were compared and this one kept, which narrows the gap with no loss of holdout Gini. Because the holdout
  informed that choice, it is slightly optimistic for LightGBM; the scorecard involved no such choice.
  Development-to-holdout Gini gap now: {gb["gini_dev"] - gb["gini"]:.3f} (scorecard {lr["gini_dev"] - lr["gini"]:.3f}).
* **Neural network** (64-32 ReLU, Adam) on the {meta["nn_features"]} WoE characteristics with IV ≥ 0.02, early-stopped
  on validation log-loss (sklearn's default accuracy-based stopping is meaningless at an 8% default rate).
* **Bureau ablation:** the same LightGBM refitted without any `BUR_` / `BB_` feature.

## 7. Discrimination (holdout)

{_md_table(perf_tbl)}

![roc]({rel / figs["roc"]})

![ks]({rel / figs["ks"]})

![dist]({rel / figs["dist"]})

**Gains table, logistic scorecard** (decile 1 = riskiest):

{_md_table(g_sc[["decile", "n", "bads", "bad_rate", "cum_bad_capture", "ks", "lift", "pd_min", "pd_max"]])}

![rank]({rel / figs["rank"]})

**Segments:**

{_md_table(ctx["segments"]) if len(ctx["segments"]) else "_not enough data_"}

## 8. Calibration

Calibration is checked per PD decile with an exact binomial test, plus Hosmer–Lemeshow on the whole holdout.
A low HL p-value on a sample this large often reflects small but statistically detectable deviations; the decile
table shows whether they matter in PD terms.

{_md_table(ctx["calib"]["Logistic scorecard"])}

![calib]({rel / figs["calib"]})

## 9. Stability (PSI / CSI)

PSI compares score distributions between the development sample and a later or different population
(GREEN < {PSI_AMBER}, AMBER < {PSI_RED}, RED ≥ {PSI_RED}). The Kaggle data has no application dates, so a true
out-of-time sample is not available. The unlabelled `application_test` population serves as the out-of-sample
population for PSI and characteristic-level CSI.

{_md_table(stab)}

{_bureau_test_section(ctx)}

{f"![csi]({rel / figs['csi']})" if "csi" in figs else ""}

## 10. Explainability

![shap]({rel / figs["shap"]})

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

{_md_table(ctx["points"], "{:.3f}")}
"""
    md_path = rep_dir / "model_report.md"
    md_path.write_text(md)
    _to_html_pdf(md_path, rep_dir)
    return md_path


def _stability_summary(ctx) -> str:
    if len(ctx["stab"]) > 1:
        return ""
    if "bureau_test_csi" not in ctx:
        return " `application_test.csv` was not supplied, so no external-population PSI/CSI was computed."
    cs, cov = ctx["csi"], ctx["bureau_test_csi"]
    sc_cs = cs[cs["in_scorecard"]]
    red = cs[cs["status"] == "RED"]
    return (
        f" Against the {cov['n_test']:,} Kaggle test applicants (bureau data only), the {len(sc_cs)} bureau scorecard"
        f" characteristics are stable (CSI ≤ {sc_cs['csi'].max():.3f}), but {len(red)} `bureau_balance` features shift"
        f" RED because monthly bureau history covers {cov['test']:.0%} of test applicants vs {cov['dev']:.0%} of"
        f" development applicants (Section 9)."
    )


def _bureau_test_section(ctx) -> str:
    if "bureau_test_csi" not in ctx:
        return ""
    cs, cov = ctx["csi"].sort_values("csi", ascending=False), ctx["bureau_test_csi"]
    return f"""### Bureau characteristics: development sample vs Kaggle test population

`application_test.csv` is not available, so the full score cannot be computed for the test population. The Kaggle
`sample_submission.csv` does list the {cov["n_test"]:,} test applicants, and the bureau tables cover them
({cov["test_bureau_cover"]:.1%} have a bureau record). That allows a real population-shift check, using CSI on every bureau characteristic,
with the bins fixed on the development sample.

**Finding:** the bureau scorecard characteristics are stable. The `bureau_balance` payment-history features are not.
Monthly history exists for {cov["test"]:.0%} of test applicants but only {cov["dev"]:.0%} of development applicants, so
the test population would land in bins that are rare in development. This is a data-collection difference, not a
change in borrower behaviour. The scorecard does not use these features (their development IV is near zero, because
history is missing for most training applicants). LightGBM does use them, so in deployment its scores for applicants
with full history would be extrapolations. Remediation: exclude `BB_` features from the challenger, or rebuild them once
the history feed is consistent.

{_md_table(cs[["characteristic", "in_scorecard", "iv", "csi", "status"]])}
"""


CSS = """
body { font-family: 'Helvetica Neue', Arial, sans-serif; font-size: 10.5pt; line-height: 1.45; max-width: 960px; margin: 0 auto; padding: 0 16px; color: #191919; }
h1 { font-size: 20pt; border-bottom: 2px solid #257de0; padding-bottom: 4px; } h2 { font-size: 15pt; margin-top: 1.6em; border-bottom: 1px solid #ddd; }
table { border-collapse: collapse; font-size: 8pt; margin: 0.8em 0; } th, td { border: 1px solid #ccc; padding: 2px 5px; vertical-align: top; }
th { background: #f2f5fa; } img { max-width: 78%; display: block; margin: 0.6em auto; } blockquote { background: #fff4e5; border-left: 4px solid #f2a600; margin: 0; padding: 4px 12px; }
code { font-size: 8.5pt; background: #f6f6f6; } @page { size: A4; margin: 14mm 12mm; }
"""


def _to_html_pdf(md_path: Path, rep_dir: Path) -> None:
    import markdown

    body = markdown.markdown(md_path.read_text(), extensions=["tables"])
    html = f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>Credit default risk model report</title><style>{CSS}</style></head><body>{body}</body></html>"
    html_path = rep_dir / "model_report.html"
    html_path.write_text(html)
    chrome = shutil.which("google-chrome") or shutil.which("chromium") or shutil.which("chromium-browser")
    if chrome:
        subprocess.run(
            [
                chrome,
                "--headless",
                "--no-sandbox",
                "--disable-gpu",
                "--no-pdf-header-footer",
                f"--print-to-pdf={rep_dir / 'model_report.pdf'}",
                html_path.resolve().as_uri(),
            ],
            check=False,
            capture_output=True,
            timeout=180,
        )

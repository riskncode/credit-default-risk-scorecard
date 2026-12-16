"""Data-quality checks and cleaning rules for the application and bureau tables.

Every check returns a row with a severity (INFO / WARN / FAIL) so the result reads like a
data-quality register a model reviewer would sign off. Cleaning rules are applied only after
the checks have been logged, and each rule records how many values it changed.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import BUREAU_ID, DAYS_EMPLOYED_SENTINEL, ID, TARGET

BB_STATUS_DOMAIN = {"C", "X", "0", "1", "2", "3", "4", "5"}
CREDIT_ACTIVE_DOMAIN = {"Active", "Closed", "Sold", "Bad debt"}


def _row(table, check, value, status, detail, threshold=""):
    return {"table": table, "check": check, "value": value, "threshold": threshold, "status": status, "detail": detail}


def missing_profile(df: pd.DataFrame, table: str) -> pd.DataFrame:
    miss = df.isna().mean().rename("missing_share").to_frame()
    miss["table"] = table
    miss["n_unique"] = df.nunique(dropna=True)
    miss["dtype"] = df.dtypes.astype(str)
    return miss.reset_index(names="column").sort_values("missing_share", ascending=False)


def check_application(app: pd.DataFrame, table: str = "application_train") -> list[dict]:
    rows = [_row(table, "row count", len(app), "INFO", f"{app.shape[1]} columns")]
    dup = int(app[ID].duplicated().sum())
    rows.append(_row(table, "primary key unique", dup, "PASS" if dup == 0 else "FAIL", f"{dup} duplicated {ID}", "0"))
    if TARGET in app:
        bad_vals = int((~app[TARGET].isin([0, 1])).sum())
        rows.append(
            _row(
                table, "target domain {0,1}", bad_vals, "PASS" if bad_vals == 0 else "FAIL", "values outside {0,1}", "0"
            )
        )
        rate = float(app[TARGET].mean())
        rows.append(
            _row(
                table,
                "default rate",
                round(rate, 4),
                "INFO",
                f"{int(app[TARGET].sum())} defaults; class imbalance ~1:{(1 - rate) / rate:.0f}",
            )
        )
    miss = app.isna().mean()
    rows.append(
        _row(
            table,
            "columns > 50% missing",
            int((miss > 0.5).sum()),
            "WARN" if (miss > 0.5).any() else "PASS",
            ", ".join(miss[miss > 0.5].sort_values(ascending=False).index[:6])
            + (" ..." if (miss > 0.5).sum() > 6 else "")
            + "; kept, missing values get their own WoE bin",
            "0",
        )
    )
    const = [c for c in app.columns if app[c].nunique(dropna=False) <= 1]
    rows.append(_row(table, "constant columns", len(const), "WARN" if const else "PASS", ", ".join(const[:6]), "0"))
    if "DAYS_EMPLOYED" in app:
        n = int((app["DAYS_EMPLOYED"] == DAYS_EMPLOYED_SENTINEL).sum())
        rows.append(
            _row(
                table,
                "DAYS_EMPLOYED sentinel 365243",
                n,
                "WARN" if n else "PASS",
                f"{n / len(app):.1%} of rows carry the placeholder (≈1,000 years); recoded to missing + flag",
            )
        )
        pos = int(((app["DAYS_EMPLOYED"] > 0) & (app["DAYS_EMPLOYED"] != DAYS_EMPLOYED_SENTINEL)).sum())
        rows.append(
            _row(
                table,
                "DAYS_EMPLOYED positive (non-sentinel)",
                pos,
                "PASS" if pos == 0 else "FAIL",
                "days are counted backwards from application, so must be <= 0",
                "0",
            )
        )
    if "DAYS_BIRTH" in app:
        age = -app["DAYS_BIRTH"] / 365.25
        n = int(((age < 18) | (age > 80)).sum())
        rows.append(
            _row(
                table,
                "applicant age in [18, 80]",
                n,
                "PASS" if n == 0 else "FAIL",
                f"age range {age.min():.1f}-{age.max():.1f} years",
                "0",
            )
        )
    for col in ("AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY", "AMT_GOODS_PRICE"):
        if col in app:
            neg = int((app[col] <= 0).sum())
            rows.append(_row(table, f"{col} > 0", neg, "PASS" if neg == 0 else "FAIL", "non-positive amounts", "0"))
    if "AMT_INCOME_TOTAL" in app:
        q = app["AMT_INCOME_TOTAL"].quantile(0.999)
        n = int((app["AMT_INCOME_TOTAL"] > 10 * q).sum())
        rows.append(
            _row(
                table,
                "income extreme outliers",
                n,
                "WARN" if n else "PASS",
                f"> 10 × p99.9 ({q:,.0f}); max {app['AMT_INCOME_TOTAL'].max():,.0f}; capped at p99.9 for ratios",
                "0",
            )
        )
    if {"AMT_CREDIT", "AMT_GOODS_PRICE"} <= set(app.columns):
        r = app["AMT_CREDIT"] / app["AMT_GOODS_PRICE"]
        n = int((r > 3).sum())
        rows.append(
            _row(
                table,
                "credit / goods price > 3",
                n,
                "WARN" if n else "PASS",
                "loan far larger than the financed goods; kept, coarse classing caps their influence",
                "0",
            )
        )
    if "CODE_GENDER" in app:
        n = int((app["CODE_GENDER"] == "XNA").sum())
        rows.append(
            _row(table, "CODE_GENDER = 'XNA'", n, "WARN" if n else "PASS", "unknown code; recoded to missing", "0")
        )
    if "ORGANIZATION_TYPE" in app:
        n = int((app["ORGANIZATION_TYPE"] == "XNA").sum())
        rows.append(
            _row(
                table,
                "ORGANIZATION_TYPE = 'XNA'",
                n,
                "INFO" if n else "PASS",
                "coincides with pensioners/unemployed; kept as its own category",
            )
        )
    return rows


def check_bureau(bureau: pd.DataFrame, app_ids: set) -> list[dict]:
    t = "bureau"
    rows = [_row(t, "row count", len(bureau), "INFO", f"{bureau[ID].nunique()} distinct applicants")]
    dup = int(bureau[BUREAU_ID].duplicated().sum())
    rows.append(_row(t, "primary key unique", dup, "PASS" if dup == 0 else "FAIL", f"duplicated {BUREAU_ID}", "0"))
    cover = len(app_ids & set(bureau[ID].unique())) / max(len(app_ids), 1)
    rows.append(
        _row(
            t,
            "applicant coverage",
            round(cover, 4),
            "INFO",
            f"{1 - cover:.1%} of applicants have no bureau record (thin-file segment)",
        )
    )
    orphan = float((~bureau[ID].isin(app_ids)).mean())
    rows.append(
        _row(
            t,
            "rows not linked to a modelled application",
            round(orphan, 4),
            "INFO",
            "expected: the bureau file also covers the unlabelled test applicants",
        )
    )
    bad_dom = sorted(set(bureau["CREDIT_ACTIVE"].dropna().unique()) - CREDIT_ACTIVE_DOMAIN)
    rows.append(
        _row(t, "CREDIT_ACTIVE domain", len(bad_dom), "PASS" if not bad_dom else "FAIL", ", ".join(bad_dom), "0")
    )
    fut = int((bureau["DAYS_CREDIT"] > 0).sum())
    rows.append(
        _row(
            t,
            "DAYS_CREDIT in the future",
            fut,
            "PASS" if fut == 0 else "FAIL",
            "credit opened after the application date",
            "0",
        )
    )
    if "DAYS_CREDIT_ENDDATE" in bureau:
        n = int((bureau["DAYS_CREDIT_ENDDATE"] < -36500).sum())
        rows.append(
            _row(
                t,
                "DAYS_CREDIT_ENDDATE < -100 years",
                n,
                "WARN" if n else "PASS",
                "implausible end dates; recoded to missing",
                "0",
            )
        )
    if "DAYS_ENDDATE_FACT" in bureau:
        n = int(((bureau["CREDIT_ACTIVE"] == "Active") & bureau["DAYS_ENDDATE_FACT"].notna()).sum())
        rows.append(
            _row(
                t,
                "active loan with an actual end date",
                n,
                "WARN" if n else "PASS",
                "status and dates disagree; kept, CREDIT_ACTIVE taken as reported",
                "0",
            )
        )
    for col in ("AMT_CREDIT_SUM_DEBT", "AMT_CREDIT_SUM", "AMT_CREDIT_SUM_OVERDUE", "AMT_CREDIT_SUM_LIMIT"):
        if col in bureau:
            n = int((bureau[col] < 0).sum())
            rows.append(_row(t, f"{col} >= 0", n, "WARN" if n else "PASS", "negative balances; floored at 0", "0"))
    if "CREDIT_CURRENCY" in bureau:
        share = float((bureau["CREDIT_CURRENCY"] != "currency 1").mean())
        rows.append(
            _row(
                t,
                "non-base currency share",
                round(share, 4),
                "INFO",
                "amounts are not FX-converted; impact is small at this share",
            )
        )
    return rows


def check_bureau_balance(bb: pd.DataFrame, bureau_ids: set) -> list[dict]:
    t = "bureau_balance"
    rows = [_row(t, "row count", len(bb), "INFO", f"{bb[BUREAU_ID].nunique()} distinct bureau loans")]
    dup = int(bb.duplicated([BUREAU_ID, "MONTHS_BALANCE"]).sum())
    rows.append(_row(t, "(loan, month) unique", dup, "PASS" if dup == 0 else "FAIL", "duplicated monthly records", "0"))
    bad = sorted(set(bb["STATUS"].astype(str).unique()) - BB_STATUS_DOMAIN)
    rows.append(_row(t, "STATUS domain", len(bad), "PASS" if not bad else "FAIL", ", ".join(bad), "0"))
    pos = int((bb["MONTHS_BALANCE"] > 0).sum())
    rows.append(_row(t, "MONTHS_BALANCE <= 0", pos, "PASS" if pos == 0 else "FAIL", "months after application", "0"))
    orphan = float((~bb[BUREAU_ID].isin(bureau_ids)).mean())
    rows.append(
        _row(
            t,
            "rows without a parent bureau loan",
            round(orphan, 4),
            "WARN" if orphan > 0 else "PASS",
            "referential integrity to bureau.SK_ID_BUREAU; orphans are dropped",
            "0",
        )
    )
    cover = len(bureau_ids & set(bb[BUREAU_ID].unique())) / max(len(bureau_ids), 1)
    rows.append(
        _row(
            t,
            "bureau loans with monthly history",
            round(cover, 4),
            "INFO",
            "loans without history get missing payment-behaviour features",
        )
    )
    return rows


def run_checks(tables: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (register of checks, column-level missing profile)."""
    app = tables["application_train"]
    rows = check_application(app)
    if "application_test" in tables:
        rows += check_application(tables["application_test"], "application_test")
    app_ids = set(app[ID])
    rows += check_bureau(tables["bureau"], app_ids)
    rows += check_bureau_balance(tables["bureau_balance"], set(tables["bureau"][BUREAU_ID]))
    register = pd.DataFrame(rows)
    profile = pd.concat(
        [missing_profile(app, "application_train"), missing_profile(tables["bureau"], "bureau")], ignore_index=True
    )
    return register, profile


# ---------------------------------------------------------------- cleaning rules


def clean_application(app: pd.DataFrame, income_cap: float | None = None) -> tuple[pd.DataFrame, list[dict], float]:
    """Apply the cleaning rules. ``income_cap`` should come from the development sample only."""
    app = app.copy()
    log = []
    if "DAYS_EMPLOYED" in app:
        mask = app["DAYS_EMPLOYED"] == DAYS_EMPLOYED_SENTINEL
        app["FLAG_EMPLOYED_SENTINEL"] = mask.astype("int8")
        app.loc[mask, "DAYS_EMPLOYED"] = np.nan
        log.append({"rule": "DAYS_EMPLOYED 365243 -> missing + flag", "rows_changed": int(mask.sum())})
    for col in ("CODE_GENDER", "NAME_FAMILY_STATUS"):
        if col in app:
            mask = app[col].isin(["XNA", "Unknown"])
            app.loc[mask, col] = np.nan
            log.append({"rule": f"{col} XNA/Unknown -> missing", "rows_changed": int(mask.sum())})
    if "AMT_INCOME_TOTAL" in app:
        if income_cap is None:
            income_cap = float(app["AMT_INCOME_TOTAL"].quantile(0.999))
        mask = app["AMT_INCOME_TOTAL"] > income_cap
        app["AMT_INCOME_TOTAL"] = app["AMT_INCOME_TOTAL"].clip(upper=income_cap)
        log.append({"rule": f"AMT_INCOME_TOTAL capped at {income_cap:,.0f}", "rows_changed": int(mask.sum())})
    return app, log, income_cap


def clean_bureau(bureau: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    bureau = bureau.copy()
    log = []
    for col in ("DAYS_CREDIT_ENDDATE", "DAYS_ENDDATE_FACT"):
        if col in bureau:
            mask = bureau[col] < -36500
            bureau.loc[mask, col] = np.nan
            log.append({"rule": f"{col} < -100 years -> missing", "rows_changed": int(mask.sum())})
    for col in ("AMT_CREDIT_SUM_DEBT", "AMT_CREDIT_SUM", "AMT_CREDIT_SUM_OVERDUE", "AMT_CREDIT_SUM_LIMIT"):
        if col in bureau:
            mask = bureau[col] < 0
            bureau.loc[mask, col] = 0
            log.append({"rule": f"{col} < 0 -> 0", "rows_changed": int(mask.sum())})
    return bureau, log

"""Feature engineering: application ratios and bureau / bureau_balance aggregates.

Bureau data is aggregated in two stages, exactly as a credit-bureau feature store would:
1. ``bureau_balance`` (one row per bureau loan per month) -> one row per bureau loan
   (worst delinquency, share of months past due, recency of the last delinquency);
2. ``bureau`` (+ step 1) -> one row per applicant (counts, exposure, utilisation,
   overdue amounts, enquiry recency, payment behaviour).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import BUREAU_ID, ID

# STATUS: C = closed, X = unknown, 0 = current, 1 = 1-30 DPD, 2 = 31-60, 3 = 61-90, 4 = 91-120, 5 = 120+ / written off
DPD_MAP = {"C": 0, "X": np.nan, "0": 0, "1": 1, "2": 2, "3": 3, "4": 4, "5": 5}


def _safe_div(a, b):
    a = np.asarray(a, dtype="float64")
    b = np.asarray(b, dtype="float64")
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where((b == 0) | np.isnan(b), np.nan, a / b)
    return out


def application_features(app: pd.DataFrame) -> pd.DataFrame:
    df = app.copy()
    df["AGE_YEARS"] = -df["DAYS_BIRTH"] / 365.25
    df["EMPLOYED_YEARS"] = -df["DAYS_EMPLOYED"] / 365.25
    df["EMPLOYED_TO_AGE"] = _safe_div(df["EMPLOYED_YEARS"], df["AGE_YEARS"])
    df["CREDIT_TO_INCOME"] = _safe_div(df["AMT_CREDIT"], df["AMT_INCOME_TOTAL"])
    df["ANNUITY_TO_INCOME"] = _safe_div(df["AMT_ANNUITY"], df["AMT_INCOME_TOTAL"])
    df["CREDIT_TO_GOODS"] = _safe_div(df["AMT_CREDIT"], df["AMT_GOODS_PRICE"])
    df["PAYMENT_RATE"] = _safe_div(df["AMT_ANNUITY"], df["AMT_CREDIT"])
    if "CNT_FAM_MEMBERS" in df:
        df["INCOME_PER_PERSON"] = _safe_div(df["AMT_INCOME_TOTAL"], df["CNT_FAM_MEMBERS"])
    ext = [c for c in ("EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3") if c in df]
    if ext:
        df["EXT_SOURCE_MEAN"] = df[ext].mean(axis=1)
        df["EXT_SOURCE_MIN"] = df[ext].min(axis=1)
        df["EXT_SOURCE_N_MISSING"] = df[ext].isna().sum(axis=1)
    return df.drop(columns=["DAYS_BIRTH", "DAYS_EMPLOYED"])


def bureau_balance_per_loan(bb: pd.DataFrame) -> pd.DataFrame:
    """One row per SK_ID_BUREAU."""
    s = bb["STATUS"].astype(str).map(DPD_MAP)
    df = pd.DataFrame({BUREAU_ID: bb[BUREAU_ID].values, "M": bb["MONTHS_BALANCE"].values, "DPD": s.values})
    df["IS_DPD"] = (df["DPD"] >= 1).astype("int8")
    df["IS_DPD30"] = (df["DPD"] >= 2).astype("int8")
    df["RECENT"] = df["M"] >= -12
    g = df.groupby(BUREAU_ID, sort=False)
    out = pd.DataFrame(
        {
            "BB_MONTHS": g.size(),
            "BB_WORST_DPD": g["DPD"].max(),
            "BB_DPD_MONTHS": g["IS_DPD"].sum(),
            "BB_DPD30_MONTHS": g["IS_DPD30"].sum(),
        }
    )
    rec = df[df["RECENT"]].groupby(BUREAU_ID, sort=False)["DPD"].max().rename("BB_WORST_DPD_12M")
    last = df[df["IS_DPD"] == 1].groupby(BUREAU_ID, sort=False)["M"].max().rename("BB_LAST_DPD_MONTH")
    return out.join(rec).join(last).reset_index()


def bureau_features(bureau: pd.DataFrame, bb_loan: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per SK_ID_CURR; prefix BUR_ (bureau) and BB_ (monthly payment behaviour)."""
    b = bureau.copy()
    active = b["CREDIT_ACTIVE"] == "Active"
    b["_active"] = active.astype("int8")
    b["_closed"] = (b["CREDIT_ACTIVE"] == "Closed").astype("int8")
    b["_bad"] = b["CREDIT_ACTIVE"].isin(["Bad debt", "Sold"]).astype("int8")
    b["_recent_1y"] = (b["DAYS_CREDIT"] >= -365).astype("int8")
    b["_cc"] = (b["CREDIT_TYPE"] == "Credit card").astype("int8")
    b["_overdue_now"] = (b["CREDIT_DAY_OVERDUE"].fillna(0) > 0).astype("int8")
    b["_act_debt"] = b["AMT_CREDIT_SUM_DEBT"].where(active)
    b["_act_credit"] = b["AMT_CREDIT_SUM"].where(active)
    b["_act_limit"] = b["AMT_CREDIT_SUM_LIMIT"].where(active & (b["CREDIT_TYPE"] == "Credit card"))
    b["_act_cc_debt"] = b["AMT_CREDIT_SUM_DEBT"].where(active & (b["CREDIT_TYPE"] == "Credit card"))
    b["_end_future"] = b["DAYS_CREDIT_ENDDATE"].where(active)

    g = b.groupby(ID, sort=False)
    f = pd.DataFrame(
        {
            "BUR_N_LOANS": g.size(),
            "BUR_N_ACTIVE": g["_active"].sum(),
            "BUR_N_CLOSED": g["_closed"].sum(),
            "BUR_N_BAD_DEBT_OR_SOLD": g["_bad"].sum(),
            "BUR_N_LOANS_LAST_1Y": g["_recent_1y"].sum(),
            "BUR_N_CREDIT_TYPES": g["CREDIT_TYPE"].nunique(),
            "BUR_N_CREDIT_CARDS": g["_cc"].sum(),
            "BUR_N_OVERDUE_NOW": g["_overdue_now"].sum(),
            "BUR_DAYS_SINCE_LAST_CREDIT": -g["DAYS_CREDIT"].max(),
            "BUR_DAYS_SINCE_FIRST_CREDIT": -g["DAYS_CREDIT"].min(),
            "BUR_MAX_DAYS_OVERDUE": g["CREDIT_DAY_OVERDUE"].max(),
            "BUR_MAX_OVERDUE_AMT": g["AMT_CREDIT_MAX_OVERDUE"].max(),
            "BUR_OVERDUE_SUM": g["AMT_CREDIT_SUM_OVERDUE"].sum(),
            "BUR_PROLONG_SUM": g["CNT_CREDIT_PROLONG"].sum(),
            "BUR_ACTIVE_DEBT_SUM": g["_act_debt"].sum(min_count=1),
            "BUR_ACTIVE_CREDIT_SUM": g["_act_credit"].sum(min_count=1),
            "BUR_CC_LIMIT_SUM": g["_act_limit"].sum(min_count=1),
            "BUR_CC_DEBT_SUM": g["_act_cc_debt"].sum(min_count=1),
            "BUR_DAYS_TO_LAST_ENDDATE": g["_end_future"].max(),
            "BUR_DAYS_SINCE_UPDATE": -g["DAYS_CREDIT_UPDATE"].max(),
        }
    )
    f["BUR_ACTIVE_SHARE"] = _safe_div(f["BUR_N_ACTIVE"], f["BUR_N_LOANS"])
    f["BUR_ACTIVE_UTILISATION"] = _safe_div(f["BUR_ACTIVE_DEBT_SUM"], f["BUR_ACTIVE_CREDIT_SUM"])
    f["BUR_CC_UTILISATION"] = _safe_div(f["BUR_CC_DEBT_SUM"], f["BUR_CC_LIMIT_SUM"] + f["BUR_CC_DEBT_SUM"].fillna(0))

    if bb_loan is not None and len(bb_loan):
        m = b[[ID, BUREAU_ID]].merge(bb_loan, on=BUREAU_ID, how="inner")
        m["_ever30"] = (m["BB_DPD30_MONTHS"] > 0).astype("int8")
        gb = m.groupby(ID, sort=False)
        bbf = pd.DataFrame(
            {
                "BB_N_LOANS_WITH_HISTORY": gb.size(),
                "BB_WORST_DPD_EVER": gb["BB_WORST_DPD"].max(),
                "BB_WORST_DPD_12M": gb["BB_WORST_DPD_12M"].max(),
                "BB_DPD_MONTH_SHARE": gb["BB_DPD_MONTHS"].sum() / gb["BB_MONTHS"].sum(),
                "BB_N_LOANS_EVER_DPD30": gb["_ever30"].sum(),
                "BB_MONTHS_SINCE_LAST_DPD": -gb["BB_LAST_DPD_MONTH"].max(),
            }
        )
        f = f.join(bbf)
    return f.reset_index()


def build_model_table(app: pd.DataFrame, bureau: pd.DataFrame, bb: pd.DataFrame) -> pd.DataFrame:
    """Application features + bureau features, one row per applicant."""
    bb = bb[bb[BUREAU_ID].isin(set(bureau[BUREAU_ID]))]
    feats = bureau_features(bureau, bureau_balance_per_loan(bb))
    df = application_features(app).merge(feats, on=ID, how="left")
    df["BUR_HAS_RECORD"] = df["BUR_N_LOANS"].notna().astype("int8")
    count_cols = [c for c in feats.columns if c.startswith(("BUR_N_", "BB_N_"))] + [
        "BUR_OVERDUE_SUM",
        "BUR_PROLONG_SUM",
    ]
    df[count_cols] = df[count_cols].fillna(0)
    df["BUR_DEBT_TO_INCOME"] = _safe_div(df["BUR_ACTIVE_DEBT_SUM"].fillna(0), df["AMT_INCOME_TOTAL"])
    return df


def split_columns(df: pd.DataFrame, exclude: tuple[str, ...]) -> tuple[list[str], list[str]]:
    cols = [c for c in df.columns if c not in exclude]
    cat = [c for c in cols if not pd.api.types.is_numeric_dtype(df[c]) or pd.api.types.is_bool_dtype(df[c])]
    num = [c for c in cols if c not in cat]
    return num, cat

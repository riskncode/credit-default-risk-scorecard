"""Monthly repayment histories as fixed-size tensors: (applicant, month, channel).

Three behaviour tables (bureau_balance, POS_CASH_balance, credit_card_balance) become one row per applicant and month,
laid out on a common calendar of the last ``N_MONTHS`` months before the application. The last time step is the
most recent month. Months with no record in any table are masked.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .config import BUREAU_ID, ID
from .features import DPD_MAP

N_MONTHS = 48
CHANNELS = [
    "BB_SEEN", "BB_OPEN_LOANS", "BB_WORST_DPD", "BB_LATE_LOANS",
    "POS_SEEN", "POS_CONTRACTS", "POS_INSTALMENTS_LEFT", "POS_DPD", "POS_DPD_DEF",
    "CC_SEEN", "CC_BALANCE", "CC_UTILISATION", "CC_DRAWINGS", "CC_PAYMENT", "CC_DPD",
]  # fmt: skip
POS_COLS = [ID, "MONTHS_BALANCE", "CNT_INSTALMENT_FUTURE", "SK_DPD", "SK_DPD_DEF"]
CC_COLS = [
    ID, "MONTHS_BALANCE", "AMT_BALANCE", "AMT_CREDIT_LIMIT_ACTUAL", "AMT_DRAWINGS_CURRENT",
    "AMT_PAYMENT_TOTAL_CURRENT", "SK_DPD",
]  # fmt: skip


def _slog(x):
    """Signed log: balances can be negative after an overpayment."""
    x = np.nan_to_num(np.asarray(x, dtype="float64"))
    return np.sign(x) * np.log1p(np.abs(x))


def _recent(df: pd.DataFrame, ids: pd.Index, n_months: int) -> pd.DataFrame:
    df = df[df["MONTHS_BALANCE"].between(-n_months, 0) & df[ID].isin(ids)]
    # bureau_balance starts at month 0 and the other tables at -1: both are the latest known month
    return df.assign(T=n_months + df["MONTHS_BALANCE"].clip(upper=-1).astype("int64"))


def build_sequences(
    ids, bureau: pd.DataFrame, bureau_balance: pd.DataFrame, pos: pd.DataFrame, cards: pd.DataFrame, n_months=N_MONTHS
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(X, mask)``: float32 (len(ids), n_months, n_channels) and bool (len(ids), n_months), in ids order."""
    ids = pd.Index(ids)
    X = np.zeros((len(ids), n_months, len(CHANNELS)), dtype="float32")
    ch = {c: i for i, c in enumerate(CHANNELS)}

    def put(g: pd.DataFrame, **cols):
        r, t = ids.get_indexer(g.index.get_level_values(0)), g.index.get_level_values(1).to_numpy()
        for name, v in cols.items():
            X[r, t, ch[name]] = np.asarray(v, dtype="float32")

    owner = bureau.set_index(BUREAU_ID)[ID]
    bb = bureau_balance[bureau_balance["MONTHS_BALANCE"] >= -n_months]
    bb = bb.assign(**{ID: bb[BUREAU_ID].map(owner)}).dropna(subset=[ID])
    bb = _recent(bb, ids, n_months)
    status = bb["STATUS"].astype(str)
    dpd = status.map(DPD_MAP).fillna(0)
    g = (
        pd.DataFrame({ID: bb[ID].astype("int64"), "T": bb["T"], "open": status != "C", "dpd": dpd, "late": dpd >= 1})
        .groupby([ID, "T"])
        .agg(open=("open", "sum"), dpd=("dpd", "max"), late=("late", "sum"))
    )
    put(g, BB_SEEN=np.ones(len(g)), BB_OPEN_LOANS=np.log1p(g["open"]), BB_WORST_DPD=g["dpd"], BB_LATE_LOANS=g["late"])

    p = _recent(pos, ids, n_months)
    g = p.groupby([ID, "T"]).agg(
        n=("SK_DPD", "size"), left=("CNT_INSTALMENT_FUTURE", "sum"), dpd=("SK_DPD", "max"), d2=("SK_DPD_DEF", "max")
    )
    put(
        g, POS_SEEN=np.ones(len(g)), POS_CONTRACTS=np.log1p(g["n"]), POS_INSTALMENTS_LEFT=np.log1p(g["left"]),
        POS_DPD=np.log1p(g["dpd"]), POS_DPD_DEF=np.log1p(g["d2"]),
    )  # fmt: skip

    c = _recent(cards, ids, n_months)
    g = c.groupby([ID, "T"]).agg(
        bal=("AMT_BALANCE", "sum"), lim=("AMT_CREDIT_LIMIT_ACTUAL", "sum"), draw=("AMT_DRAWINGS_CURRENT", "sum"),
        pay=("AMT_PAYMENT_TOTAL_CURRENT", "sum"), dpd=("SK_DPD", "max"),
    )  # fmt: skip
    util = np.where(g["lim"] > 0, g["bal"] / g["lim"].where(g["lim"] > 0, 1), 0).clip(0, 2)
    put(
        g, CC_SEEN=np.ones(len(g)), CC_BALANCE=_slog(g["bal"]) / 10, CC_UTILISATION=util,
        CC_DRAWINGS=_slog(g["draw"]) / 10, CC_PAYMENT=_slog(g["pay"]) / 10, CC_DPD=np.log1p(g["dpd"]),
    )  # fmt: skip
    mask = X[:, :, [ch["BB_SEEN"], ch["POS_SEEN"], ch["CC_SEEN"]]].any(axis=2)
    return X, mask


def sequence_aggregates(X: np.ndarray, mask: np.ndarray) -> pd.DataFrame:
    """Hand-made summaries of the same tensor, so a tree model can compete on the same information."""
    out = {}
    n = mask.sum(1)
    out["SEQ_MONTHS"] = n
    for i, c in enumerate(CHANNELS):
        x = X[:, :, i]
        out[f"SEQ_{c}_MEAN"] = x.sum(1) / np.maximum(n, 1)
        out[f"SEQ_{c}_MAX"] = x.max(1)
        out[f"SEQ_{c}_LAST3"] = x[:, -3:].mean(1)
        out[f"SEQ_{c}_LAST12"] = x[:, -12:].mean(1)
        out[f"SEQ_{c}_TREND"] = x[:, -6:].mean(1) - x[:, -12:-6].mean(1)
    df = pd.DataFrame(out).astype("float32")
    df.loc[n == 0] = np.nan
    return df


def load_behaviour_tables(data_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    pos = pd.read_csv(data_dir / "POS_CASH_balance.csv", usecols=POS_COLS)
    cards = pd.read_csv(data_dir / "credit_card_balance.csv", usecols=CC_COLS)
    return pos, cards

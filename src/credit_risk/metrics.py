"""Credit-risk model performance and stability metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score, roc_curve


def gini(y, p) -> float:
    return 2 * roc_auc_score(y, p) - 1


def ks(y, p) -> float:
    """Kolmogorov-Smirnov: max distance between the cumulative score distributions of goods and bads."""
    fpr, tpr, _ = roc_curve(y, p)
    return float(np.max(tpr - fpr))


def bootstrap_gini(y, p, n_boot: int = 200, seed: int = 0) -> tuple[float, float]:
    y, p = np.asarray(y), np.asarray(p)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() != y[i].max():
            vals.append(gini(y[i], p[i]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def psi(expected, actual, bins: int = 10, eps: float = 1e-4) -> float:
    """Population Stability Index with bins set on the quantiles of ``expected``."""
    expected = np.asarray(expected, dtype="float64")
    actual = np.asarray(actual, dtype="float64")
    edges = np.unique(np.quantile(expected[~np.isnan(expected)], np.linspace(0, 1, bins + 1)[1:-1]))
    e = np.bincount(np.searchsorted(edges, expected, side="right"), minlength=len(edges) + 1) / len(expected)
    a = np.bincount(np.searchsorted(edges, actual, side="right"), minlength=len(edges) + 1) / len(actual)
    return psi_from_shares(e, a, eps)


def psi_from_shares(e, a, eps: float = 1e-4) -> float:
    e = np.clip(np.asarray(e, dtype="float64"), eps, None)
    a = np.clip(np.asarray(a, dtype="float64"), eps, None)
    return float(np.sum((a - e) * np.log(a / e)))


def psi_categorical(expected_idx, actual_idx) -> float:
    """PSI (CSI when applied to a characteristic) on already-binned values."""
    n = int(max(np.max(expected_idx), np.max(actual_idx))) + 1
    e = np.bincount(expected_idx, minlength=n) / len(expected_idx)
    a = np.bincount(actual_idx, minlength=n) / len(actual_idx)
    return psi_from_shares(e, a)


def traffic_light(value: float, amber: float, red: float) -> str:
    return "GREEN" if value < amber else ("AMBER" if value < red else "RED")


def hosmer_lemeshow(y, p, groups: int = 10) -> tuple[float, float]:
    df = pd.DataFrame({"y": y, "p": p})
    df["g"] = pd.qcut(df["p"].rank(method="first"), groups, labels=False)
    a = df.groupby("g").agg(obs=("y", "sum"), exp=("p", "sum"), n=("y", "size"))
    pbar = a["exp"] / a["n"]
    chi2 = float((((a["obs"] - a["exp"]) ** 2) / (a["n"] * pbar * (1 - pbar))).sum())
    return chi2, float(1 - stats.chi2.cdf(chi2, groups - 2))


def calibration_table(y, p, groups: int = 10) -> pd.DataFrame:
    df = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p)})
    df["decile"] = pd.qcut(df["p"].rank(method="first"), groups, labels=False) + 1
    t = df.groupby("decile").agg(n=("y", "size"), predicted_pd=("p", "mean"), observed_dr=("y", "mean"))
    # binomial test per bucket: is the observed default count consistent with the mean PD?
    t["binomial_p"] = [
        stats.binomtest(int(round(r.observed_dr * r.n)), int(r.n), min(max(r.predicted_pd, 1e-9), 1 - 1e-9)).pvalue
        for r in t.itertuples()
    ]
    return t.reset_index()


def gains_table(y, score, groups: int = 10, higher_is_riskier: bool = True) -> pd.DataFrame:
    """Decile table sorted riskiest first: bad rate, cumulative bad capture, lift and KS by decile."""
    df = pd.DataFrame({"y": np.asarray(y), "s": np.asarray(score, dtype="float64")})
    r = df["s"].rank(method="first", ascending=not higher_is_riskier)
    df["decile"] = pd.qcut(r, groups, labels=False) + 1  # 1 = riskiest
    t = df.groupby("decile").agg(n=("y", "size"), bads=("y", "sum"), pd_min=("s", "min"), pd_max=("s", "max"))
    t["goods"] = t["n"] - t["bads"]
    t["bad_rate"] = t["bads"] / t["n"]
    t["cum_bad_capture"] = t["bads"].cumsum() / t["bads"].sum()
    t["cum_good_share"] = t["goods"].cumsum() / t["goods"].sum()
    t["ks"] = t["cum_bad_capture"] - t["cum_good_share"]
    t["lift"] = t["bad_rate"] / df["y"].mean()
    return t.reset_index()


def rank_ordering_breaks(gt: pd.DataFrame) -> int:
    """Number of deciles where the bad rate rises when moving to a safer decile."""
    return int((np.diff(gt["bad_rate"].to_numpy()) > 0).sum())


def summary(y, p, name: str) -> dict:
    lo, hi = bootstrap_gini(y, p)
    hl, hl_p = hosmer_lemeshow(y, p)
    return {
        "model": name,
        "auc": roc_auc_score(y, p),
        "gini": gini(y, p),
        "gini_ci_low": lo,
        "gini_ci_high": hi,
        "ks": ks(y, p),
        "brier": brier_score_loss(y, p),
        "log_loss": log_loss(y, np.clip(p, 1e-9, 1 - 1e-9)),
        "mean_pd": float(np.mean(p)),
        "observed_dr": float(np.mean(y)),
        "hosmer_lemeshow_chi2": hl,
        "hosmer_lemeshow_p": hl_p,
    }

"""Weight-of-Evidence binning and Information Value.

Convention (standard in retail credit scoring):
    WoE_i = ln( %good_i / %bad_i ),  IV = sum_i (%good_i - %bad_i) * WoE_i
so a positive WoE means lower risk than average. Missing values always get their own bin.

Numeric characteristics are coarse-classed in four steps:
1. fine classing into up to ``n_fine`` quantile bins;
2. merging bins smaller than ``min_bin_share`` into the neighbour with the closest bad rate;
3. enforcing a monotonic bad-rate trend (pool-adjacent-violators style merging), so every
   scorecard characteristic has an explainable direction;
4. merging the most similar adjacent pair until at most ``max_bins`` remain.
Categorical characteristics group rare levels into ``__OTHER__`` and merge the levels with
the most similar bad rates down to ``max_bins``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

MISSING = "__MISSING__"
OTHER = "__OTHER__"


@dataclass
class BinSpec:
    name: str
    kind: str  # "numeric" or "categorical"
    edges: np.ndarray | None = None  # numeric: inner edges, bins are (-inf,e1], (e1,e2], ...
    groups: dict | None = None  # categorical: level -> group label
    woe: dict = field(default_factory=dict)  # bin label -> WoE
    table: pd.DataFrame | None = None
    iv: float = 0.0
    trend: str = ""


def _stats(bin_idx: np.ndarray, y: np.ndarray, n_bins: int):
    bad = np.bincount(bin_idx, weights=y, minlength=n_bins)
    tot = np.bincount(bin_idx, minlength=n_bins).astype(float)
    return tot, bad


def _woe(good, bad, G, B, smooth=0.5):
    return np.log(((good + smooth) / (G + smooth)) / ((bad + smooth) / (B + smooth)))


class WoEBinner:
    def __init__(
        self,
        max_bins: int = 8,
        n_fine: int = 20,
        min_bin_share: float = 0.05,
        rare_share: float = 0.01,
        monotonic: bool = True,
        smoothing: float = 0.5,
    ):
        self.max_bins = max_bins
        self.n_fine = n_fine
        self.min_bin_share = min_bin_share
        self.rare_share = rare_share
        self.monotonic = monotonic
        self.smoothing = smoothing
        self.specs: dict[str, BinSpec] = {}

    # ------------------------------------------------------------ numeric
    def _fit_numeric(self, x: pd.Series, y: np.ndarray) -> BinSpec:
        xv = x.to_numpy(dtype="float64")
        ok = ~np.isnan(xv)
        xs, ys = xv[ok], y[ok]
        spec = BinSpec(x.name, "numeric")
        if len(xs) == 0:
            spec.edges = np.array([])
        else:
            qs = np.unique(np.quantile(xs, np.linspace(0, 1, self.n_fine + 1)[1:-1]))
            edges = list(qs)
            n_min = self.min_bin_share * len(y)

            def counts(e):
                idx = np.searchsorted(np.asarray(e), xs, side="left")
                return _stats(idx, ys, len(e) + 1)

            # 2. small bins
            while edges:
                tot, bad = counts(edges)
                small = np.where(tot < n_min)[0]
                if len(small) == 0:
                    break
                i = small[np.argmin(tot[small])]
                rate = bad / np.maximum(tot, 1)
                if i == 0:
                    j = 0
                elif i == len(tot) - 1:
                    j = i - 1
                else:
                    j = i - 1 if abs(rate[i] - rate[i - 1]) <= abs(rate[i] - rate[i + 1]) else i
                del edges[j]
            # 3. monotonic trend
            if self.monotonic and edges:
                tot, bad = counts(edges)
                rate = bad / np.maximum(tot, 1)
                increasing = (
                    np.corrcoef(np.arange(len(rate)), rate)[0, 1] >= 0 if len(rate) > 2 else rate[-1] >= rate[0]
                )
                spec.trend = "increasing" if increasing else "decreasing"
                while edges:
                    tot, bad = counts(edges)
                    rate = bad / np.maximum(tot, 1)
                    d = np.diff(rate) if increasing else -np.diff(rate)
                    viol = np.where(d < 0)[0]
                    if len(viol) == 0:
                        break
                    del edges[viol[0]]
            # 4. cap number of bins
            while len(edges) + 1 > self.max_bins:
                tot, bad = counts(edges)
                rate = bad / np.maximum(tot, 1)
                del edges[int(np.argmin(np.abs(np.diff(rate))))]
            spec.edges = np.asarray(edges, dtype="float64")
        labels = self._numeric_labels(spec.edges)
        idx = self._numeric_index(xv, spec.edges)
        self._finish(spec, idx, y, labels + [MISSING])
        return spec

    @staticmethod
    def _numeric_index(xv, edges):
        idx = np.searchsorted(edges, xv, side="left")
        idx[np.isnan(xv)] = len(edges) + 1
        return idx

    @staticmethod
    def _numeric_labels(edges):
        if len(edges) == 0:
            return ["(-inf, inf)"]
        b = [-np.inf, *edges, np.inf]
        return [f"({b[i]:.4g}, {b[i + 1]:.4g}]" for i in range(len(b) - 1)]

    # ------------------------------------------------------------ categorical
    def _fit_categorical(self, x: pd.Series, y: np.ndarray) -> BinSpec:
        s = x.astype("object").where(x.notna(), MISSING)
        share = s.value_counts(normalize=True)
        rare = set(share[share < self.rare_share].index) - {MISSING}
        s = s.where(~s.isin(rare), OTHER)
        df = pd.DataFrame({"g": s.values, "y": y})
        agg = df[df["g"] != MISSING].groupby("g")["y"].agg(["sum", "count"])
        groups = [[lvl] for lvl in agg.assign(r=agg["sum"] / agg["count"]).sort_values("r").index]
        while len(groups) > self.max_bins:
            rates = [agg.loc[g, "sum"].sum() / agg.loc[g, "count"].sum() for g in groups]
            k = int(np.argmin(np.abs(np.diff(rates))))
            groups[k : k + 2] = [groups[k] + groups[k + 1]]
        mapping = {lvl: " | ".join(map(str, g)) for g in groups for lvl in g}
        for lvl in rare:
            mapping[lvl] = mapping.get(OTHER, OTHER)
        mapping[MISSING] = MISSING
        spec = BinSpec(x.name, "categorical", groups=mapping)
        labels = list(dict.fromkeys(" | ".join(map(str, g)) for g in groups)) + [MISSING]
        spec._rare = rare  # attached for transform
        idx = self._categorical_index(x, spec, labels)
        self._finish(spec, idx, y, labels)
        return spec

    @staticmethod
    def _categorical_index(x, spec, labels):
        lab_idx = {lab: i for i, lab in enumerate(labels)}
        s = x.astype("object").where(x.notna(), MISSING)
        other_label = spec.groups.get(OTHER, MISSING)
        mapped = s.map(spec.groups).fillna(other_label)  # unseen levels -> OTHER (or missing if no OTHER bin)
        return mapped.map(lab_idx).to_numpy(dtype="int64")

    # ------------------------------------------------------------ shared
    def _finish(self, spec, idx, y, labels):
        tot, bad = _stats(idx, y, len(labels))
        good = tot - bad
        G, B = good.sum(), bad.sum()
        woe = _woe(good, bad, G, B, self.smoothing)
        dg, db = good / G, bad / B
        iv_i = (dg - db) * woe
        keep = tot > 0
        spec.table = pd.DataFrame(
            {
                "characteristic": spec.name,
                "bin": labels,
                "count": tot.astype(int),
                "share": tot / tot.sum(),
                "bads": bad.astype(int),
                "bad_rate": np.where(tot > 0, bad / np.maximum(tot, 1), np.nan),
                "woe": woe,
                "iv_contribution": iv_i,
            }
        )[keep].reset_index(drop=True)
        spec.woe = {lab: (float(w) if k else 0.0) for lab, w, k in zip(labels, woe, keep)}
        spec._labels = labels
        spec.iv = float(iv_i[keep].sum())

    def fit(self, X: pd.DataFrame, y, columns: list[str] | None = None) -> WoEBinner:
        y = np.asarray(y, dtype="float64")
        for col in columns or list(X.columns):
            x = X[col]
            if not pd.api.types.is_numeric_dtype(x) or pd.api.types.is_bool_dtype(x):
                self.specs[col] = self._fit_categorical(x, y)
            else:
                self.specs[col] = self._fit_numeric(x, y)
        return self

    def bin_index(self, X: pd.DataFrame, col: str) -> np.ndarray:
        spec = self.specs[col]
        if spec.kind == "numeric":
            return self._numeric_index(X[col].to_numpy(dtype="float64"), spec.edges)
        return self._categorical_index(X[col], spec, spec._labels)

    def transform(self, X: pd.DataFrame, columns: list[str] | None = None) -> pd.DataFrame:
        out = {}
        for col in columns or list(self.specs):
            spec = self.specs[col]
            w = np.array([spec.woe.get(lab, 0.0) for lab in spec._labels])
            out[col] = w[self.bin_index(X, col)]
        return pd.DataFrame(out, index=X.index)

    @property
    def iv(self) -> pd.Series:
        return pd.Series({c: s.iv for c, s in self.specs.items()}).sort_values(ascending=False)

    def bin_tables(self, columns: list[str] | None = None) -> pd.DataFrame:
        return pd.concat([self.specs[c].table for c in (columns or self.specs)], ignore_index=True)


def iv_strength(iv: float) -> str:
    """Siddiqi's rule of thumb."""
    if iv < 0.02:
        return "unpredictive"
    if iv < 0.1:
        return "weak"
    if iv < 0.3:
        return "medium"
    if iv < 0.5:
        return "strong"
    return "suspicious (check leakage)"

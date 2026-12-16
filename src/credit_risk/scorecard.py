"""Logistic-regression scorecard on WoE-transformed characteristics.

Feature selection follows the usual scorecard workflow: IV filter -> correlation filter ->
fit -> drop characteristics whose coefficient sign contradicts the WoE direction or that are
insignificant -> refit. The fitted model is scaled to points (PDO scaling) so every
attribute of every characteristic has an additive, explainable score contribution.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression

from .config import BASE_ODDS, BASE_SCORE, CORR_MAX, IV_MIN, IV_SUSPICIOUS, PDO
from .woe import WoEBinner, iv_strength


def select_by_iv_and_corr(
    iv: pd.Series,
    woe_X: pd.DataFrame,
    iv_min: float = IV_MIN,
    iv_max: float = IV_SUSPICIOUS,
    corr_max: float = CORR_MAX,
) -> tuple[list[str], pd.DataFrame]:
    log = []
    corr = woe_X.corr().abs()
    selected: list[str] = []
    for feat, v in iv.sort_values(ascending=False).items():
        if v < iv_min:
            log.append((feat, v, "dropped: IV below threshold"))
        elif selected and corr.loc[feat, selected].max() > corr_max:
            other = corr.loc[feat, selected].idxmax()
            log.append((feat, v, f"dropped: |corr| {corr.loc[feat, other]:.2f} with {other}"))
        else:
            selected.append(feat)
            # IV above iv_max is a leakage warning, not an automatic exclusion: the analyst reviews it.
            log.append((feat, v, f"kept (IV >= {iv_max:.1f}: reviewed for leakage)" if v >= iv_max else "kept"))
    out = pd.DataFrame(log, columns=["characteristic", "iv", "decision"])
    out["strength"] = out["iv"].map(iv_strength)
    return selected, out


def _unpenalised_lr() -> LogisticRegression:
    """Effectively unpenalised fit (so Wald standard errors are meaningful), across sklearn versions."""
    import inspect

    if "alpha" in inspect.signature(LogisticRegression).parameters:  # sklearn >= 1.10
        return LogisticRegression(alpha=1e-8, max_iter=2000, solver="lbfgs")
    return LogisticRegression(C=1e8, max_iter=2000, solver="lbfgs")


def vif(X: pd.DataFrame) -> pd.Series:
    Xc = X - X.mean()
    inv = np.linalg.pinv(np.corrcoef(Xc.T.to_numpy()))
    return pd.Series(np.diag(inv), index=X.columns, name="vif")


class Scorecard:
    def __init__(
        self,
        base_score: float = BASE_SCORE,
        base_odds: float = BASE_ODDS,
        pdo: float = PDO,
        max_features: int = 20,
        p_max: float = 0.05,
    ):
        self.factor = pdo / np.log(2)
        self.offset = base_score - self.factor * np.log(base_odds)
        self.max_features = max_features
        self.p_max = p_max
        self.features: list[str] = []
        self.drop_log: list[tuple[str, str]] = []

    def _fit_lr(self, X, y):
        lr = _unpenalised_lr()
        lr.fit(X, y)
        p = lr.predict_proba(X)[:, 1]
        Xd = np.column_stack([np.ones(len(X)), X.to_numpy()])
        H = Xd.T @ (Xd * (p * (1 - p))[:, None])
        se = np.sqrt(np.diag(np.linalg.pinv(H)))
        coef = np.r_[lr.intercept_, lr.coef_[0]]
        return lr, coef, se

    def fit(self, woe_X: pd.DataFrame, y) -> Scorecard:
        feats = list(woe_X.columns)[: self.max_features]
        for f in list(woe_X.columns)[self.max_features :]:
            self.drop_log.append((f, f"beyond the top {self.max_features} characteristics by IV"))
        y = np.asarray(y)
        while True:
            lr, coef, se = self._fit_lr(woe_X[feats], y)
            z = coef / se
            pv = 2 * (1 - stats.norm.cdf(np.abs(z)))
            # with WoE = ln(good/bad) every coefficient for P(bad) must be negative
            wrong = [(f, c) for f, c in zip(feats, coef[1:]) if c >= 0]
            if wrong:
                f = max(wrong, key=lambda t: t[1])[0]
                self.drop_log.append((f, "coefficient sign contradicts WoE direction"))
                feats.remove(f)
                continue
            insig = [(f, p) for f, p in zip(feats, pv[1:]) if p > self.p_max]
            if insig:
                f = max(insig, key=lambda t: t[1])[0]
                self.drop_log.append((f, f"not significant (p > {self.p_max})"))
                feats.remove(f)
                continue
            break
        self.features, self.model = feats, lr
        self.coef_table = pd.DataFrame(
            {"term": ["intercept", *feats], "coef": coef, "std_err": se, "z": z, "p_value": pv}
        )
        self.coef_table["vif"] = (
            [np.nan, *vif(woe_X[feats]).to_numpy()] if len(feats) > 1 else [np.nan] * (len(feats) + 1)
        )
        return self

    def predict_pd(self, woe_X: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba(woe_X[self.features])[:, 1]

    def score(self, woe_X: pd.DataFrame) -> np.ndarray:
        """Score = offset + factor * ln(odds of good). Higher score = lower risk."""
        logit_bad = self.model.decision_function(woe_X[self.features])
        return self.offset - self.factor * logit_bad

    def points_table(self, binner: WoEBinner) -> pd.DataFrame:
        n = len(self.features)
        b0 = self.model.intercept_[0]
        rows = []
        for f, b in zip(self.features, self.model.coef_[0]):
            t = binner.specs[f].table
            for r in t.itertuples():
                pts = -(b * r.woe + b0 / n) * self.factor + self.offset / n
                rows.append(
                    {
                        "characteristic": f,
                        "bin": r.bin,
                        "share": r.share,
                        "bad_rate": r.bad_rate,
                        "woe": r.woe,
                        "points": round(pts),
                    }
                )
        return pd.DataFrame(rows)

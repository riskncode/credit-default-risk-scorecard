import numpy as np
import pandas as pd
import pytest

from credit_risk.scorecard import Scorecard, select_by_iv_and_corr
from credit_risk.woe import WoEBinner


@pytest.fixture
def fitted():
    rng = np.random.default_rng(5)
    n = 30000
    X = pd.DataFrame({"a": rng.normal(size=n), "b": rng.normal(size=n), "noise": rng.normal(size=n)})
    X["a_copy"] = X["a"] + rng.normal(0, 0.05, n)
    y = (rng.random(n) < 1 / (1 + np.exp(-(-2.5 + 0.6 * X["a"] - 0.4 * X["b"])))).astype(int)
    binner = WoEBinner().fit(X, y)
    woe = binner.transform(X)
    sel, log = select_by_iv_and_corr(binner.iv, woe)
    sc = Scorecard().fit(woe[sel], y)
    return binner, woe, sel, log, sc, y


def test_selection_drops_noise_and_duplicates(fitted):
    _, _, sel, log, _, _ = fitted
    assert "noise" not in sel
    assert len({"a", "a_copy"} & set(sel)) == 1
    assert log.set_index("characteristic").loc["noise", "decision"].startswith("dropped: IV")


def test_coefficients_negative(fitted):
    *_, sc, _ = fitted
    assert (sc.coef_table["coef"].iloc[1:] < 0).all()


def test_pdo_scaling(fitted):
    *_, sc, _ = fitted
    # 20 points double the odds of good
    assert sc.offset + sc.factor * np.log(100) - (sc.offset + sc.factor * np.log(50)) == pytest.approx(20)
    assert sc.offset + sc.factor * np.log(50) == pytest.approx(600)


def test_points_sum_to_score(fitted):
    binner, woe, _, _, sc, _ = fitted
    pts = sc.points_table(binner)
    X_row = woe.iloc[:200]
    total = np.zeros(len(X_row))
    for f in sc.features:
        lookup = dict(zip(np.round(binner.specs[f].table["woe"], 10), pts[pts["characteristic"] == f]["points"]))
        total += [lookup[round(v, 10)] for v in X_row[f]]
    assert np.max(np.abs(total - sc.score(X_row))) <= len(sc.features) * 0.5 + 1e-6  # rounding of points only


def test_score_and_pd_consistent(fitted):
    _, woe, _, _, sc, _ = fitted
    s, p = sc.score(woe), sc.predict_pd(woe)
    odds_good = (1 - p) / p
    assert np.allclose(s, sc.offset + sc.factor * np.log(odds_good))

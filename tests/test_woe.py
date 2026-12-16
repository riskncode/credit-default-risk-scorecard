import numpy as np
import pandas as pd
import pytest

from credit_risk.woe import MISSING, WoEBinner, iv_strength


@pytest.fixture
def data():
    rng = np.random.default_rng(0)
    n = 20000
    x = rng.normal(size=n)
    y = (rng.random(n) < 1 / (1 + np.exp(-(-2.5 + 1.2 * x)))).astype(int)
    x_miss = np.where(rng.random(n) < 0.1, np.nan, x)
    cat = np.where(x > 0.5, "high", np.where(x > -0.5, "mid", "low"))
    cat[:50] = "rare_level"
    return pd.DataFrame({"x": x_miss, "c": cat, "noise": rng.normal(size=n)}), y


def test_numeric_bins_are_monotonic(data):
    X, y = data
    b = WoEBinner().fit(X, y)
    t = b.specs["x"].table
    rates = t.loc[t["bin"] != MISSING, "bad_rate"].to_numpy()
    assert np.all(np.diff(rates) > 0)
    assert len(rates) <= 8
    assert (t["bin"] == MISSING).sum() == 1
    assert (t.loc[t["bin"] != MISSING, "share"] >= 0.05 - 1e-9).all()


def test_iv_matches_formula(data):
    X, y = data
    b = WoEBinner().fit(X, y)
    t = b.specs["x"].table
    G, B = (t["count"] - t["bads"]).sum(), t["bads"].sum()
    dg, db = (t["count"] - t["bads"]) / G, t["bads"] / B
    assert b.iv["x"] == pytest.approx(((dg - db) * t["woe"]).sum())
    assert b.iv["x"] > 0.3 and b.iv["noise"] < 0.02
    assert iv_strength(b.iv["noise"]) == "unpredictive"


def test_woe_sign_convention(data):
    X, y = data
    b = WoEBinner().fit(X, y)
    t = b.specs["x"].table.set_index("bin")
    # high x = high risk -> negative WoE (WoE = ln(%good/%bad))
    assert t["woe"].iloc[-2] < 0 < t["woe"].iloc[0]


def test_categorical_rare_and_unseen(data):
    X, y = data
    b = WoEBinner().fit(X, y)
    spec = b.specs["c"]
    assert any("__OTHER__" in lab for lab in spec.table["bin"])
    new = pd.DataFrame({"x": [0.0], "c": ["never_seen"], "noise": [0.0]})
    w = b.transform(new)
    other_label = spec.groups["__OTHER__"]
    assert w.loc[0, "c"] == pytest.approx(spec.woe[other_label])


def test_transform_missing_gets_missing_woe(data):
    X, y = data
    b = WoEBinner().fit(X, y)
    w = b.transform(pd.DataFrame({"x": [np.nan], "c": ["mid"], "noise": [0.0]}))
    assert w.loc[0, "x"] == pytest.approx(b.specs["x"].woe[MISSING])

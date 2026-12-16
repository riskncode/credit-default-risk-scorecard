import numpy as np
import pytest

from credit_risk import metrics as M


def test_gini_and_ks_extremes():
    y = np.array([0, 0, 0, 1, 1])
    assert M.gini(y, [0.1, 0.2, 0.3, 0.8, 0.9]) == pytest.approx(1.0)
    assert M.ks(y, [0.1, 0.2, 0.3, 0.8, 0.9]) == pytest.approx(1.0)
    assert M.gini(y, [0.9, 0.8, 0.7, 0.2, 0.1]) == pytest.approx(-1.0)


def test_gini_random_near_zero():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 20000)
    assert abs(M.gini(y, rng.random(20000))) < 0.03


def test_psi():
    rng = np.random.default_rng(2)
    a = rng.normal(size=50000)
    assert M.psi(a, a) == pytest.approx(0.0, abs=1e-12)
    assert M.psi(a, rng.normal(size=50000)) < 0.01
    shifted = M.psi(a, rng.normal(0.5, 1, 50000))
    assert 0.1 < shifted < 0.5
    assert M.traffic_light(shifted, 0.1, 0.25) in {"AMBER", "RED"}


def test_psi_known_value():
    e, a = np.array([0.5, 0.5]), np.array([0.25, 0.75])
    expected = (0.25 - 0.5) * np.log(0.25 / 0.5) + (0.75 - 0.5) * np.log(0.75 / 0.5)
    assert M.psi_from_shares(e, a) == pytest.approx(expected)


def test_gains_and_calibration():
    rng = np.random.default_rng(3)
    p = rng.uniform(0.01, 0.3, 50000)
    y = (rng.random(50000) < p).astype(int)
    g = M.gains_table(y, p)
    assert g["cum_bad_capture"].iloc[-1] == pytest.approx(1.0)
    assert g["bad_rate"].iloc[0] > g["bad_rate"].iloc[-1]
    assert g["ks"].max() == pytest.approx(M.ks(y, p), abs=0.02)
    c = M.calibration_table(y, p)
    assert np.allclose(c["predicted_pd"], c["observed_dr"], atol=0.015)
    chi2, pval = M.hosmer_lemeshow(y, p)
    assert pval > 0.01  # well calibrated by construction

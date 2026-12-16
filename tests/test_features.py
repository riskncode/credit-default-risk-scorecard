import numpy as np
import pytest

from credit_risk.data_quality import clean_application
from credit_risk.features import application_features, build_model_table, bureau_balance_per_loan, bureau_features


def test_bureau_balance_per_loan(tiny_tables):
    per = bureau_balance_per_loan(tiny_tables["bureau_balance"]).set_index("SK_ID_BUREAU")
    assert per.loc[10, "BB_MONTHS"] == 4
    assert per.loc[10, "BB_WORST_DPD"] == 2
    assert per.loc[10, "BB_WORST_DPD_12M"] == 1  # the "2" is 20 months ago
    assert per.loc[10, "BB_DPD_MONTHS"] == 2
    assert per.loc[10, "BB_DPD30_MONTHS"] == 1
    assert per.loc[10, "BB_LAST_DPD_MONTH"] == -1
    assert per.loc[11, "BB_WORST_DPD"] == 0  # C and X only (X ignored)
    assert np.isnan(per.loc[11, "BB_LAST_DPD_MONTH"])


def test_bureau_features(tiny_tables):
    f = bureau_features(tiny_tables["bureau"], bureau_balance_per_loan(tiny_tables["bureau_balance"])).set_index(
        "SK_ID_CURR"
    )
    a = f.loc[1]
    assert a["BUR_N_LOANS"] == 2 and a["BUR_N_ACTIVE"] == 1 and a["BUR_N_CLOSED"] == 1
    assert a["BUR_N_LOANS_LAST_1Y"] == 1
    assert a["BUR_ACTIVE_UTILISATION"] == pytest.approx(0.6)
    assert a["BUR_DAYS_SINCE_LAST_CREDIT"] == 100
    assert a["BUR_PROLONG_SUM"] == 1
    assert a["BB_DPD_MONTH_SHARE"] == pytest.approx(2 / 6)
    assert a["BB_N_LOANS_EVER_DPD30"] == 1
    b = f.loc[2]
    assert b["BUR_N_CREDIT_CARDS"] == 1 and b["BUR_N_OVERDUE_NOW"] == 1
    assert b["BUR_CC_UTILISATION"] == pytest.approx(1000 / 4000)
    assert b["BB_MONTHS_SINCE_LAST_DPD"] == 2


def test_model_table_thin_file(tiny_tables):
    app, _, _ = clean_application(tiny_tables["application_train"], income_cap=1e9)
    df = build_model_table(app, tiny_tables["bureau"], tiny_tables["bureau_balance"]).set_index("SK_ID_CURR")
    assert df.loc[3, "BUR_HAS_RECORD"] == 0 and df.loc[3, "BUR_N_LOANS"] == 0
    assert np.isnan(df.loc[3, "BUR_ACTIVE_UTILISATION"])
    assert df.loc[1, "BUR_DEBT_TO_INCOME"] == pytest.approx(6000 / 100000)


def test_application_features(tiny_tables):
    app, _, _ = clean_application(tiny_tables["application_train"], income_cap=1e9)
    f = application_features(app).set_index("SK_ID_CURR")
    assert f.loc[1, "CREDIT_TO_INCOME"] == pytest.approx(2.0)
    assert f.loc[1, "PAYMENT_RATE"] == pytest.approx(0.05)
    assert np.isnan(f.loc[2, "EMPLOYED_YEARS"])  # sentinel removed
    assert f.loc[2, "EXT_SOURCE_N_MISSING"] == 1
    assert f.loc[1, "EXT_SOURCE_MEAN"] == pytest.approx(0.55)

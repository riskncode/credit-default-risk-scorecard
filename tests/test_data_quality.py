import numpy as np

from credit_risk.data_quality import clean_application, clean_bureau, run_checks


def test_register_flags_planted_issues(tiny_tables):
    reg = run_checks(tiny_tables)[0].set_index("check")
    assert reg.loc["DAYS_EMPLOYED sentinel 365243", "status"] == "WARN"
    assert reg.loc["CODE_GENDER = 'XNA'", "value"] == 1
    assert set(reg["status"]) <= {"PASS", "INFO", "WARN", "FAIL"}


def test_duplicate_key_fails(tiny_tables):
    import pandas as pd

    t = dict(tiny_tables)
    t["application_train"] = pd.concat([t["application_train"], t["application_train"].head(1)])
    reg = run_checks(t)[0]
    row = reg[(reg["table"] == "application_train") & (reg["check"] == "primary key unique")].iloc[0]
    assert row["status"] == "FAIL" and row["value"] == 1


def test_cleaning_rules(tiny_tables):
    app, log, cap = clean_application(tiny_tables["application_train"])
    assert np.isnan(app.loc[1, "DAYS_EMPLOYED"]) and app.loc[1, "FLAG_EMPLOYED_SENTINEL"] == 1
    assert app["CODE_GENDER"].isna().sum() == 1
    b = tiny_tables["bureau"].copy()
    b.loc[0, "AMT_CREDIT_SUM_DEBT"] = -5
    b.loc[1, "DAYS_CREDIT_ENDDATE"] = -40000
    bc, _ = clean_bureau(b)
    assert bc.loc[0, "AMT_CREDIT_SUM_DEBT"] == 0 and np.isnan(bc.loc[1, "DAYS_CREDIT_ENDDATE"])


def test_income_cap_is_reused(tiny_tables):
    _, _, cap = clean_application(tiny_tables["application_train"], income_cap=60000)
    assert cap == 60000

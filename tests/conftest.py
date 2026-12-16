import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))


@pytest.fixture
def tiny_tables():
    """Three applicants: 1 has two bureau loans, 2 has one, 3 has none (thin file)."""
    bureau = pd.DataFrame(
        {
            "SK_ID_CURR": [1, 1, 2],
            "SK_ID_BUREAU": [10, 11, 20],
            "CREDIT_ACTIVE": ["Active", "Closed", "Active"],
            "CREDIT_CURRENCY": ["currency 1"] * 3,
            "DAYS_CREDIT": [-100.0, -2000.0, -400.0],
            "CREDIT_DAY_OVERDUE": [0, 0, 15],
            "DAYS_CREDIT_ENDDATE": [500.0, -1500.0, 300.0],
            "DAYS_ENDDATE_FACT": [np.nan, -1500.0, np.nan],
            "AMT_CREDIT_MAX_OVERDUE": [np.nan, 1000.0, 200.0],
            "CNT_CREDIT_PROLONG": [0, 1, 0],
            "AMT_CREDIT_SUM": [10000.0, 5000.0, 4000.0],
            "AMT_CREDIT_SUM_DEBT": [6000.0, 0.0, 1000.0],
            "AMT_CREDIT_SUM_LIMIT": [0.0, 0.0, 3000.0],
            "AMT_CREDIT_SUM_OVERDUE": [0.0, 0.0, 50.0],
            "CREDIT_TYPE": ["Consumer credit", "Consumer credit", "Credit card"],
            "DAYS_CREDIT_UPDATE": [-5, -1400, -20],
        }
    )
    bb = pd.DataFrame(
        {
            "SK_ID_BUREAU": [10, 10, 10, 10, 11, 11, 20, 20, 20],
            "MONTHS_BALANCE": [0, -1, -2, -20, -50, -51, 0, -1, -2],
            "STATUS": ["0", "1", "0", "2", "C", "X", "0", "0", "1"],
        }
    )
    app = pd.DataFrame(
        {
            "SK_ID_CURR": [1, 2, 3],
            "TARGET": [0, 1, 0],
            "DAYS_BIRTH": [-12000, -15000, -20000],
            "DAYS_EMPLOYED": [-1000, 365243, -3000],
            "AMT_INCOME_TOTAL": [100000.0, 50000.0, 80000.0],
            "AMT_CREDIT": [200000.0, 100000.0, 160000.0],
            "AMT_ANNUITY": [10000.0, 5000.0, 8000.0],
            "AMT_GOODS_PRICE": [180000.0, 100000.0, 150000.0],
            "CNT_FAM_MEMBERS": [2.0, 1.0, 4.0],
            "CODE_GENDER": ["F", "XNA", "M"],
            "EXT_SOURCE_1": [0.5, np.nan, 0.2],
            "EXT_SOURCE_2": [0.6, 0.1, 0.4],
            "EXT_SOURCE_3": [np.nan, 0.3, 0.5],
        }
    )
    return {"application_train": app, "bureau": bureau, "bureau_balance": bb}

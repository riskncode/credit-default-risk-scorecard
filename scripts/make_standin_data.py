"""Generate a SMALL STAND-IN dataset with the same tables and column names as Home Credit.

It exists only so the pipeline and tests can run without the Kaggle download. The numbers
it produces are NOT results and must never be quoted. Planted data-quality issues
(DAYS_EMPLOYED = 365243, CODE_GENDER = 'XNA', an income outlier, negative bureau debt,
an orphan bureau_balance row) let the data-quality checks be exercised.

Usage: python scripts/make_standin_data.py [out_dir] [n_applications]
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd


def make(n: int, seed: int, id_start: int, shift: float = 0.0, with_target: bool = True):
    rng = np.random.default_rng(seed)
    z = rng.normal(shift, 1, n)  # latent risk
    age = np.clip(rng.normal(43, 11, n) - 2 * z, 21, 69)
    pension = (age > 58) & (rng.random(n) < 0.6)
    emp_years = np.where(pension, np.nan, np.clip(rng.gamma(2, 3, n) - 0.8 * z, 0.1, age - 18))
    income = np.exp(rng.normal(11.9, 0.5, n) - 0.08 * z)
    credit = income * np.exp(rng.normal(1.0, 0.6, n) + 0.12 * z)
    goods = credit / np.exp(np.abs(rng.normal(0.08, 0.06, n)))
    annuity = credit * np.clip(rng.normal(0.05, 0.015, n), 0.02, 0.12)
    ext = lambda w: np.clip(1 / (1 + np.exp(0.9 * z * w + rng.normal(0, 0.9, n))), 0.01, 0.95)
    edu = rng.choice(
        ["Secondary / secondary special", "Higher education", "Incomplete higher", "Lower secondary"],
        n,
        p=[0.7, 0.24, 0.035, 0.025],
    )
    occ = rng.choice(
        [
            "Laborers",
            "Sales staff",
            "Core staff",
            "Managers",
            "Drivers",
            "High skill tech staff",
            "Accountants",
            "Medicine staff",
            "Low-skill Laborers",
        ],
        n,
    )
    df = pd.DataFrame(
        {
            "SK_ID_CURR": np.arange(id_start, id_start + n),
            "NAME_CONTRACT_TYPE": rng.choice(["Cash loans", "Revolving loans"], n, p=[0.9, 0.1]),
            "CODE_GENDER": np.where(rng.random(n) < 0.34 + 0.05 * (z > 0), "M", "F"),
            "FLAG_OWN_CAR": rng.choice(["Y", "N"], n, p=[0.34, 0.66]),
            "FLAG_OWN_REALTY": rng.choice(["Y", "N"], n, p=[0.69, 0.31]),
            "CNT_CHILDREN": rng.poisson(0.4, n),
            "AMT_INCOME_TOTAL": income.round(-2),
            "AMT_CREDIT": credit.round(1),
            "AMT_ANNUITY": np.where(rng.random(n) < 0.001, np.nan, annuity.round(1)),
            "AMT_GOODS_PRICE": goods.round(-2),
            "NAME_INCOME_TYPE": np.where(
                pension,
                "Pensioner",
                rng.choice(["Working", "Commercial associate", "State servant"], n, p=[0.6, 0.27, 0.13]),
            ),
            "NAME_EDUCATION_TYPE": edu,
            "NAME_FAMILY_STATUS": rng.choice(
                ["Married", "Single / not married", "Civil marriage", "Separated", "Widow"],
                n,
                p=[0.64, 0.15, 0.1, 0.06, 0.05],
            ),
            "NAME_HOUSING_TYPE": rng.choice(
                ["House / apartment", "With parents", "Municipal apartment", "Rented apartment"],
                n,
                p=[0.89, 0.05, 0.04, 0.02],
            ),
            "REGION_POPULATION_RELATIVE": rng.uniform(0.001, 0.07, n),
            "DAYS_BIRTH": (-age * 365.25).astype(int),
            "DAYS_EMPLOYED": np.where(pension, 365243, (-emp_years * 365.25).round()).astype(int),
            "DAYS_REGISTRATION": -rng.uniform(0, 15000, n).round(),
            "DAYS_ID_PUBLISH": -rng.uniform(0, 6000, n).round() - 300 * (z < 0),
            "OWN_CAR_AGE": np.where(rng.random(n) < 0.66, np.nan, rng.integers(0, 30, n)),
            "OCCUPATION_TYPE": np.where(rng.random(n) < 0.31, None, occ),
            "CNT_FAM_MEMBERS": rng.integers(1, 5, n).astype(float),
            "REGION_RATING_CLIENT": np.clip(np.round(2 + 0.4 * z + rng.normal(0, 0.5, n)), 1, 3).astype(int),
            "ORGANIZATION_TYPE": np.where(
                pension,
                "XNA",
                rng.choice(
                    [
                        "Business Entity Type 3",
                        "Self-employed",
                        "Other",
                        "Medicine",
                        "Government",
                        "School",
                        "Trade: type 7",
                        "Construction",
                    ],
                    n,
                ),
            ),
            "EXT_SOURCE_1": np.where(rng.random(n) < 0.56, np.nan, ext(0.8)),
            "EXT_SOURCE_2": np.where(rng.random(n) < 0.002, np.nan, ext(1.0)),
            "EXT_SOURCE_3": np.where(rng.random(n) < 0.2, np.nan, ext(1.0)),
            "DAYS_LAST_PHONE_CHANGE": -rng.exponential(900, n).round() * np.exp(-0.2 * z),
            "AMT_REQ_CREDIT_BUREAU_YEAR": np.where(rng.random(n) < 0.13, np.nan, rng.poisson(np.exp(0.5 + 0.15 * z))),
        }
    )
    df.loc[df.sample(n=min(4, n), random_state=seed).index, "CODE_GENDER"] = "XNA"
    df.loc[df.index[0], "AMT_INCOME_TOTAL"] = 117_000_000.0  # planted outlier
    risk = z  # bureau risk carries the latent factor too
    if with_target:
        logit = -3.0 + 1.0 * z + rng.normal(0, 0.6, n)
        df.insert(1, "TARGET", (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int))
    return df, risk, rng


def bureau_tables(app, risk, rng, id_start):
    n_loans = np.where(rng.random(len(app)) < 0.14, 0, rng.poisson(5, len(app)))
    cur = np.repeat(app["SK_ID_CURR"].to_numpy(), n_loans)
    r = np.repeat(risk, n_loans)
    m = len(cur)
    days_credit = -rng.integers(1, 2900, m) * np.exp(-0.15 * r).clip(0.3, 1)
    active = rng.random(m) < (0.33 + 0.08 * (r > 0.5))
    status = np.where(active, "Active", np.where(rng.random(m) < 0.004 * (1 + (r > 1.5) * 5), "Bad debt", "Closed"))
    ctype = rng.choice(
        ["Consumer credit", "Credit card", "Car loan", "Mortgage", "Microloan"], m, p=[0.73, 0.23, 0.02, 0.012, 0.008]
    )
    amt = np.exp(rng.normal(12, 1, m))
    debt = np.where(active, amt * np.clip(rng.beta(2, 3, m) + 0.12 * r, 0, 1.3), 0)
    over_days = np.where(rng.random(m) < 0.01 * np.exp(r), rng.integers(1, 120, m), 0)
    end = days_credit + rng.integers(100, 3000, m)
    end = np.where(rng.random(m) < 0.001, -42000, end)  # planted bad date
    b = pd.DataFrame(
        {
            "SK_ID_CURR": cur,
            "SK_ID_BUREAU": np.arange(id_start, id_start + m),
            "CREDIT_ACTIVE": status,
            "CREDIT_CURRENCY": np.where(rng.random(m) < 0.001, "currency 2", "currency 1"),
            "DAYS_CREDIT": days_credit.round(),
            "CREDIT_DAY_OVERDUE": over_days,
            "DAYS_CREDIT_ENDDATE": end,
            "DAYS_ENDDATE_FACT": np.where(active, np.nan, np.minimum(end, -1)),
            "AMT_CREDIT_MAX_OVERDUE": np.where(
                rng.random(m) < 0.35, np.nan, amt * 0.05 * (rng.random(m) < 0.1 * np.exp(r))
            ),
            "CNT_CREDIT_PROLONG": (rng.random(m) < 0.005).astype(int),
            "AMT_CREDIT_SUM": amt.round(1),
            "AMT_CREDIT_SUM_DEBT": np.where(rng.random(m) < 0.15, np.nan, debt.round(1)),
            "AMT_CREDIT_SUM_LIMIT": np.where(ctype == "Credit card", (amt * 0.3).round(1), 0.0),
            "AMT_CREDIT_SUM_OVERDUE": np.where(over_days > 0, amt * 0.02, 0.0),
            "CREDIT_TYPE": ctype,
            "DAYS_CREDIT_UPDATE": -rng.integers(0, 1000, m),
            "AMT_ANNUITY": np.nan,
        }
    )
    b.loc[b.sample(n=min(3, m), random_state=1).index, "AMT_CREDIT_SUM_DEBT"] = -1500.0  # planted negative debt
    # monthly history for ~70% of loans, up to 36 months
    has = rng.random(m) < 0.7
    months = np.where(has, rng.integers(3, 37, m), 0)
    bid = np.repeat(b["SK_ID_BUREAU"].to_numpy(), months)
    rr = np.repeat(r, months)
    mb = -np.concatenate([np.arange(k) for k in months]) if months.sum() else np.array([], int)
    p_dpd = 0.015 * np.exp(1.1 * rr)
    u = rng.random(len(bid))
    st = np.where(
        u < p_dpd * 0.15, "2", np.where(u < p_dpd, "1", np.where(u < p_dpd + 0.2, "X", np.where(u < 0.55, "C", "0")))
    )
    st = np.where((u < p_dpd * 0.03) & (rr > 1), "5", st)
    bb = pd.DataFrame({"SK_ID_BUREAU": bid, "MONTHS_BALANCE": mb, "STATUS": st})
    bb = pd.concat(
        [bb, pd.DataFrame({"SK_ID_BUREAU": [999_999_999], "MONTHS_BALANCE": [-1], "STATUS": ["0"]})]
    )  # orphan
    return b, bb


def main(out_dir: Path, n: int):
    out_dir.mkdir(parents=True, exist_ok=True)
    train, r_tr, rng = make(n, 1, 100_000)
    test, r_te, _ = make(n // 5, 2, 500_000, shift=0.15, with_target=False)
    app_all = pd.concat([train.drop(columns="TARGET"), test])
    b, bb = bureau_tables(app_all, np.r_[r_tr, r_te], rng, 5_000_000)
    train.to_csv(out_dir / "application_train.csv", index=False)
    test.to_csv(out_dir / "application_test.csv", index=False)
    b.to_csv(out_dir / "bureau.csv", index=False)
    bb.to_csv(out_dir / "bureau_balance.csv", index=False)
    (out_dir / "README.md").write_text(
        "STAND-IN DATA generated by scripts/make_standin_data.py. Same schema as Home Credit, "
        "synthetic values. For pipeline testing only; never quote results from it.\n"
    )
    print(f"wrote stand-in tables to {out_dir}: {len(train)} train apps, {len(b)} bureau loans, {len(bb)} monthly rows")


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "data" / "standin"
    main(out, int(sys.argv[2]) if len(sys.argv) > 2 else 30_000)

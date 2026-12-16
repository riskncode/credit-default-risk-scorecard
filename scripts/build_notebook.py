"""Build notebooks/credit_risk_walkthrough.ipynb: the whole pipeline step by step, with commentary.

Usage: python scripts/build_notebook.py   (then run it with jupyter nbconvert --execute)
"""

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

cells = [
    md(
        "# Credit default risk: bureau-enriched scorecard walkthrough\n\n"
        "This notebook runs the project step by step on the Home Credit Default Risk data: data-quality review, "
        "bureau feature engineering, WoE/IV coarse classing, a logistic-regression scorecard, LightGBM and neural-network "
        "challengers, and validation (Gini, KS, calibration, PSI). The same code runs end to end with "
        "`python -m credit_risk.pipeline`.\n\n"
        "**Colab:** upload the project folder (or zip) and the Kaggle CSVs to `data/raw/`, then run all cells."
    ),
    code(
        "import sys, warnings\nfrom pathlib import Path\nwarnings.filterwarnings('ignore')\n"
        "ROOT = Path.cwd() if (Path.cwd() / 'src').exists() else Path.cwd().parent\nsys.path.insert(0, str(ROOT / 'src'))\n"
        "import numpy as np, pandas as pd\npd.set_option('display.width', 160); pd.set_option('display.max_columns', 30)\n"
        "from credit_risk import metrics as M\nfrom credit_risk.config import *\nfrom credit_risk.data import load_tables\n"
        "from credit_risk.data_quality import run_checks, clean_application, clean_bureau\n"
        "from credit_risk.features import build_model_table, split_columns\nfrom credit_risk.woe import WoEBinner\n"
        "from credit_risk.scorecard import Scorecard, select_by_iv_and_corr\nfrom credit_risk.models import GBMModel, NeuralNetModel\n"
        "from sklearn.model_selection import train_test_split\n"
        "DATA = ROOT / 'data' / 'raw' if (ROOT / 'data' / 'raw' / 'application_train.csv').exists() else ROOT / 'data' / 'standin'\n"
        "print('data:', DATA)"
    ),
    md(
        "## 1. Load the tables\n`application_train` (one row per application, TARGET = payment difficulties), "
        "`bureau` (one row per loan the applicant holds with other lenders, as reported to the credit bureau) and "
        "`bureau_balance` (monthly delinquency status of each bureau loan)."
    ),
    code("tables = load_tables(DATA)\n{k: v.shape for k, v in tables.items()}"),
    md("## 2. Data-quality register\nEach check has a status. WARN items get an explicit cleaning rule below."),
    code("register, profile = run_checks(tables)\nregister"),
    code(
        "app = tables['application_train']\n"
        "dev_ids, hold_ids = train_test_split(app[ID], test_size=HOLDOUT_SHARE, stratify=app[TARGET], random_state=RANDOM_STATE)\n"
        "_, _, cap = clean_application(app[app[ID].isin(set(dev_ids))])   # income cap from development data only\n"
        "app_c, log_a, _ = clean_application(app, cap)\nbureau_c, log_b = clean_bureau(tables['bureau'])\npd.DataFrame(log_a + log_b)"
    ),
    md(
        "## 3. Feature engineering\nApplication ratios plus two-stage bureau aggregation "
        "(month → bureau loan → applicant)."
    ),
    code(
        "df = build_model_table(app_c, bureau_c, tables['bureau_balance'])\nnum, cat = split_columns(df, (ID, TARGET))\n"
        "feats = num + cat\ndev = df[df[ID].isin(set(dev_ids))].reset_index(drop=True)\nhold = df[df[ID].isin(set(hold_ids))].reset_index(drop=True)\n"
        "y_dev, y_hold = dev[TARGET].to_numpy(), hold[TARGET].to_numpy()\n"
        "print(df.shape, 'features:', len(feats))\ndf.filter(regex='^(BUR_|BB_)').describe().T.head(30)"
    ),
    md("## 4. WoE binning and Information Value"),
    code(
        "binner = WoEBinner().fit(dev[feats], y_dev)\nwoe_dev, woe_hold = binner.transform(dev[feats]), binner.transform(hold[feats])\n"
        "selected, sel_log = select_by_iv_and_corr(binner.iv, woe_dev)\nsel_log.head(30)"
    ),
    code("binner.specs[binner.iv.index[0]].table"),
    md("## 5. Logistic-regression scorecard"),
    code(
        "sc = Scorecard().fit(woe_dev[selected], y_dev)\nprint('dropped during fitting:', sc.drop_log)\nsc.coef_table"
    ),
    code("sc.points_table(binner).head(25)"),
    md("## 6. Challengers"),
    code(
        "gbm = GBMModel().fit(dev[feats], y_dev, cat)\nnn_feats = [f for f in binner.iv.index if binner.iv[f] >= 0.02]\n"
        "nn = NeuralNetModel().fit(woe_dev[nn_feats], y_dev)\n"
        "preds = {'Logistic scorecard': sc.predict_pd(woe_hold), 'LightGBM': gbm.predict_pd(hold[feats]), 'Neural network': nn.predict_pd(woe_hold[nn_feats])}\n"
        "pd.DataFrame([M.summary(y_hold, p, n) for n, p in preds.items()]).round(4)"
    ),
    md("## 7. Rank ordering and calibration"),
    code("M.gains_table(y_hold, preds['Logistic scorecard']).round(4)"),
    code("M.calibration_table(y_hold, preds['Logistic scorecard']).round(4)"),
    md(
        "## 8. Stability\nPSI of the score between development and holdout, and against the unlabelled `application_test` population."
    ),
    code(
        "rows = [('dev vs holdout', M.psi(sc.score(woe_dev), sc.score(woe_hold)))]\n"
        "if 'application_test' in tables:\n"
        "    t, _, _ = clean_application(tables['application_test'], cap)\n"
        "    oot = build_model_table(t, bureau_c, tables['bureau_balance'])\n"
        "    rows.append(('dev vs application_test', M.psi(sc.score(woe_dev), sc.score(binner.transform(oot[feats])))))\n"
        "pd.DataFrame(rows, columns=['comparison', 'psi'])"
    ),
    md("## 9. LightGBM drivers (TreeSHAP)"),
    code("gbm.shap_importance(hold[feats]).head(20)"),
    md("The full report with figures is produced by `python -m credit_risk.pipeline` → `reports/model_report.pdf`."),
]
nb = nbf.v4.new_notebook(
    cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}}
)
out = ROOT / "notebooks" / "credit_risk_walkthrough.ipynb"
out.parent.mkdir(exist_ok=True)
nbf.write(nb, out)
print("wrote", out)

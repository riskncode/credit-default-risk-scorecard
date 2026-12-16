"""End-to-end run: data quality -> features -> WoE/IV -> scorecard -> GBM / NN challengers ->
validation metrics -> stability -> report.

    python -m credit_risk.pipeline --data-dir data/raw --out-dir outputs
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from . import metrics as M
from .config import BUREAU_ID, HOLDOUT_SHARE, ID, PSI_AMBER, PSI_RED, RANDOM_STATE, TARGET
from .data import load_tables
from .data_quality import clean_application, clean_bureau, run_checks
from .features import build_model_table, bureau_balance_per_loan, bureau_features, split_columns
from .models import GBMModel, NeuralNetModel
from .scorecard import Scorecard, select_by_iv_and_corr
from .woe import WoEBinner

EXCLUDE = (ID, TARGET)


def run(data_dir: Path, out_dir: Path, nrows: int | None = None, label: str = "", report: bool = True) -> dict:
    t0 = time.time()
    tab_dir = out_dir / "tables"
    tab_dir.mkdir(parents=True, exist_ok=True)
    log = lambda msg: print(f"[{time.time() - t0:6.1f}s] {msg}", flush=True)

    tables = load_tables(data_dir, nrows=nrows)
    log({k: v.shape for k, v in tables.items()})

    # ---------------------------------------------------------- 1. data quality
    register, profile = run_checks(tables)
    register.to_csv(tab_dir / "dq_register.csv", index=False)
    profile.to_csv(tab_dir / "dq_missing_profile.csv", index=False)
    log(f"data-quality register: {register['status'].value_counts().to_dict()}")

    app = tables["application_train"]
    dev_ids, hold_ids = train_test_split(
        app[ID], test_size=HOLDOUT_SHARE, stratify=app[TARGET], random_state=RANDOM_STATE
    )
    dev_raw = app[app[ID].isin(set(dev_ids))]
    _, clean_log, income_cap = clean_application(dev_raw)  # cap fitted on development data only
    app_c, clean_log, _ = clean_application(app, income_cap)
    bureau_c, b_log = clean_bureau(tables["bureau"])
    pd.DataFrame(clean_log + b_log).to_csv(tab_dir / "dq_cleaning_log.csv", index=False)

    # ---------------------------------------------------------- 2. features
    df = build_model_table(app_c, bureau_c, tables["bureau_balance"])
    log(f"model table {df.shape}")
    num, cat = split_columns(df, EXCLUDE)
    dev = df[df[ID].isin(set(dev_ids))].reset_index(drop=True)
    hold = df[df[ID].isin(set(hold_ids))].reset_index(drop=True)
    y_dev, y_hold = dev[TARGET].to_numpy(), hold[TARGET].to_numpy()
    feats = num + cat

    oot = None
    if "application_test" in tables:
        test_c, _, _ = clean_application(tables["application_test"], income_cap)
        oot = build_model_table(test_c, bureau_c, tables["bureau_balance"])

    # ---------------------------------------------------------- 3. WoE / IV
    binner = WoEBinner().fit(dev[feats], y_dev)
    iv = binner.iv
    woe_dev, woe_hold = binner.transform(dev[feats]), binner.transform(hold[feats])
    selected, sel_log = select_by_iv_and_corr(iv, woe_dev)
    sel_log.to_csv(tab_dir / "iv_and_selection.csv", index=False)
    binner.bin_tables().to_csv(tab_dir / "woe_bins_all.csv", index=False)
    log(f"IV computed for {len(iv)} characteristics; {len(selected)} pass IV + correlation filters")

    # ---------------------------------------------------------- 4. scorecard
    sc = Scorecard().fit(woe_dev[selected], y_dev)
    sc.coef_table.to_csv(tab_dir / "scorecard_coefficients.csv", index=False)
    pd.DataFrame(sc.drop_log, columns=["characteristic", "reason"]).to_csv(tab_dir / "scorecard_drops.csv", index=False)
    points = sc.points_table(binner)
    points.to_csv(tab_dir / "scorecard_points.csv", index=False)
    log(f"scorecard: {len(sc.features)} characteristics")

    # ---------------------------------------------------------- 5. challengers
    gbm = GBMModel().fit(dev[feats], y_dev, cat)
    log(f"GBM best iteration {gbm.best_iteration}")
    nn_feats = [f for f in iv.index if iv[f] >= 0.02]  # all informative characteristics
    nn = NeuralNetModel().fit(woe_dev[nn_feats], y_dev)
    log("neural net fitted")

    preds_hold = {
        "Logistic scorecard": sc.predict_pd(woe_hold),
        "LightGBM": gbm.predict_pd(hold[feats]),
        "Neural network": nn.predict_pd(woe_hold[nn_feats]),
    }
    preds_dev = {
        "Logistic scorecard": sc.predict_pd(woe_dev),
        "LightGBM": gbm.predict_pd(dev[feats]),
        "Neural network": nn.predict_pd(woe_dev[nn_feats]),
    }

    # bureau uplift: same GBM without any bureau feature
    app_only = [f for f in feats if not f.startswith(("BUR_", "BB_"))]
    gbm_app = GBMModel().fit(dev[app_only], y_dev, [c for c in cat if c in app_only])
    preds_hold["LightGBM (no bureau data)"] = gbm_app.predict_pd(hold[app_only])
    log("bureau-uplift GBM fitted")

    # ---------------------------------------------------------- 6. validation
    rows = []
    for name, p in preds_hold.items():
        r = M.summary(y_hold, p, name)
        r["gini_dev"] = M.gini(y_dev, preds_dev[name]) if name in preds_dev else np.nan
        rows.append(r)
    perf = pd.DataFrame(rows)
    perf["gini_drop_dev_to_holdout"] = perf["gini_dev"] - perf["gini"]
    perf.to_csv(tab_dir / "model_performance.csv", index=False)

    score_hold, score_dev = sc.score(woe_hold), sc.score(woe_dev)
    gains = {n: M.gains_table(y_hold, p) for n, p in preds_hold.items() if n != "LightGBM (no bureau data)"}
    for n, g in gains.items():
        g.to_csv(tab_dir / f"gains_{n.split()[0].lower()}.csv", index=False)
    calib = {n: M.calibration_table(y_hold, p) for n, p in preds_hold.items() if n != "LightGBM (no bureau data)"}
    for n, c in calib.items():
        c.to_csv(tab_dir / f"calibration_{n.split()[0].lower()}.csv", index=False)

    # segment performance (thin file vs bureau-covered)
    seg_rows = []
    for seg, mask in {
        "has bureau record": hold["BUR_HAS_RECORD"] == 1,
        "no bureau record (thin file)": hold["BUR_HAS_RECORD"] == 0,
    }.items():
        m = mask.to_numpy()
        if m.sum() > 50 and y_hold[m].min() != y_hold[m].max():
            for name in ("Logistic scorecard", "LightGBM"):
                seg_rows.append(
                    {
                        "segment": seg,
                        "model": name,
                        "n": int(m.sum()),
                        "default_rate": y_hold[m].mean(),
                        "gini": M.gini(y_hold[m], preds_hold[name][m]),
                        "ks": M.ks(y_hold[m], preds_hold[name][m]),
                    }
                )
    pd.DataFrame(seg_rows).to_csv(tab_dir / "segment_performance.csv", index=False)

    # ---------------------------------------------------------- 7. stability (PSI / CSI)
    stab = [{"comparison": "development vs holdout", "psi_score": M.psi(score_dev, score_hold)}]
    ctx_extra: dict = {}
    csi_rows = []
    if oot is not None:
        woe_oot = binner.transform(oot[feats])
        score_oot = sc.score(woe_oot)
        stab.append(
            {
                "comparison": "development vs application_test (unlabelled population)",
                "psi_score": M.psi(score_dev, score_oot),
            }
        )
        stab.append(
            {
                "comparison": "development vs application_test, LightGBM PD",
                "psi_score": M.psi(preds_dev["LightGBM"], gbm.predict_pd(oot[feats])),
            }
        )
        for f in sc.features:
            v = M.psi_categorical(binner.bin_index(dev, f), binner.bin_index(oot, f))
            csi_rows.append({"characteristic": f, "csi": v, "status": M.traffic_light(v, PSI_AMBER, PSI_RED)})
        pd.DataFrame({ID: oot[ID], "score": score_oot.round(1), "pd_scorecard": sc.predict_pd(woe_oot)}).to_csv(
            tab_dir / "scored_application_test.csv", index=False
        )
    elif (data_dir / "sample_submission.csv").exists():
        # No application_test table, but the Kaggle submission file lists the 48,744 test applicants. The bureau
        # tables cover them, so bureau characteristics can be compared between the two populations (CSI).
        test_ids = pd.read_csv(data_dir / "sample_submission.csv", usecols=[ID])[ID]
        bb = tables["bureau_balance"]
        bf = bureau_features(bureau_c, bureau_balance_per_loan(bb[bb[BUREAU_ID].isin(set(bureau_c[BUREAU_ID]))]))
        te = pd.DataFrame({ID: test_ids}).merge(bf, on=ID, how="left")
        te["BUR_HAS_RECORD"] = te["BUR_N_LOANS"].notna().astype("int8")
        cnt = [c for c in bf.columns if c.startswith(("BUR_N_", "BB_N_"))] + ["BUR_OVERDUE_SUM", "BUR_PROLONG_SUM"]
        te[cnt] = te[cnt].fillna(0)
        bur_cols = [c for c in te.columns if c.startswith(("BUR_", "BB_")) and c in binner.specs]
        for f in bur_cols:
            v = M.psi_categorical(binner.bin_index(dev, f), binner.bin_index(te, f))
            csi_rows.append(
                {
                    "characteristic": f,
                    "csi": v,
                    "status": M.traffic_light(v, PSI_AMBER, PSI_RED),
                    "in_scorecard": f in sc.features,
                    "iv": iv[f],
                }
            )
        has_hist = lambda d: float((d["BB_N_LOANS_WITH_HISTORY"] > 0).mean())
        bb_cov = {
            "dev": has_hist(dev),
            "test": has_hist(te),
            "n_test": int(len(te)),
            "test_bureau_cover": float(te["BUR_HAS_RECORD"].mean()),
        }
        ctx_extra["bureau_test_csi"] = bb_cov
    stab = pd.DataFrame(stab)
    stab["status"] = stab["psi_score"].map(lambda v: M.traffic_light(v, PSI_AMBER, PSI_RED))
    stab.to_csv(tab_dir / "stability_psi.csv", index=False)
    pd.DataFrame(csi_rows).to_csv(tab_dir / "stability_csi.csv", index=False)

    # ---------------------------------------------------------- 8. explainability + BI export
    gbm.importance().to_csv(tab_dir / "gbm_importance.csv", index=False)
    shap = gbm.shap_importance(hold[feats])
    shap.to_csv(tab_dir / "gbm_shap_importance.csv", index=False)
    scored = pd.DataFrame(
        {
            ID: hold[ID],
            TARGET: y_hold,
            "score": score_hold.round(1),
            "pd_scorecard": preds_hold["Logistic scorecard"],
            "pd_lightgbm": preds_hold["LightGBM"],
            "pd_neural_net": preds_hold["Neural network"],
            "has_bureau_record": hold["BUR_HAS_RECORD"],
            "contract_type": hold.get("NAME_CONTRACT_TYPE"),
            "income_type": hold.get("NAME_INCOME_TYPE"),
        }
    )
    scored["score_band"] = pd.cut(
        scored["score"],
        bins=[-np.inf, 480, 510, 540, 570, 600, np.inf],
        labels=["<480", "480-510", "510-540", "540-570", "570-600", "600+"],
    )
    scored.to_csv(tab_dir / "dashboard_holdout_scored.csv", index=False)

    meta = {
        "label": label,
        "data_dir": str(data_dir),
        "n_applications": int(len(app)),
        "n_dev": int(len(dev)),
        "n_holdout": int(len(hold)),
        "n_bureau_loans": int(len(tables["bureau"])),
        "n_bureau_months": int(len(tables["bureau_balance"])),
        "n_features": len(feats),
        "n_scorecard_features": len(sc.features),
        "gbm_best_iteration": gbm.best_iteration,
        "nn_features": len(nn_feats),
        "default_rate": float(app[TARGET].mean()),
        "runtime_seconds": round(time.time() - t0, 1),
    }
    (out_dir / "run_metadata.json").write_text(json.dumps(meta, indent=2))
    log(perf[["model", "gini", "ks", "auc", "brier"]].round(4).to_string(index=False))

    ctx = dict(
        meta=meta,
        register=register,
        profile=profile,
        clean_log=pd.DataFrame(clean_log + b_log),
        sel_log=sel_log,
        iv=iv,
        binner=binner,
        sc=sc,
        points=points,
        perf=perf,
        gains=gains,
        calib=calib,
        stab=stab,
        csi=pd.DataFrame(csi_rows),
        shap=shap,
        preds_hold=preds_hold,
        y_hold=y_hold,
        score_hold=score_hold,
        segments=pd.DataFrame(seg_rows),
        **ctx_extra,
    )
    if report:
        from .report import build_report

        build_report(ctx, out_dir)
        log("report written")
    return ctx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/raw")
    ap.add_argument("--out-dir", default="outputs")
    ap.add_argument("--nrows", type=int, default=None)
    ap.add_argument("--label", default="")
    a = ap.parse_args()
    run(Path(a.data_dir), Path(a.out_dir), a.nrows, a.label)


if __name__ == "__main__":
    main()

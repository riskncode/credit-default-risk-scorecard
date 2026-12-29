"""Step 2: train one model on the cached data and save its holdout predictions.

    PYTHONPATH=src python scripts/train_deep.py outputs/deep_cache MODEL [--seed 42] [--threads 2]

MODEL is static, transformer, lgbm or lgbm_seq.

The models are independent, so they can run side by side. Epochs are chosen on the validation split; the holdout is only
scored at the end.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from credit_risk.config import ID, TARGET
from credit_risk.deep import RepaymentTransformer, TabularEncoder, fit, predict
from credit_risk.features import split_columns
from credit_risk.models import GBMModel
from credit_risk.sequences import sequence_aggregates

ap = argparse.ArgumentParser()
ap.add_argument("cache", type=Path)
ap.add_argument("model", choices=["static", "transformer", "lgbm", "lgbm_seq"])
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--threads", type=int, default=2)
ap.add_argument("--epochs", type=int, default=8)
ap.add_argument("--limit", type=int, default=0, help="train on this many rows (timing check)")
a = ap.parse_args()
torch.set_num_threads(a.threads)
torch.manual_seed(a.seed)
t0 = time.time()

df = pd.read_pickle(a.cache / "table.pkl")
num, cat = split_columns(df, (ID, TARGET, "SPLIT"))
idx = {s: np.flatnonzero(df["SPLIT"] == s) for s in ("train", "valid", "holdout")}
if a.limit:
    idx["train"] = idx["train"][: a.limit]
y = df[TARGET].to_numpy()
info = {"model": a.model, "seed": a.seed}

if a.model.startswith("lgbm"):
    dev = np.sort(np.concatenate([idx["train"], idx["valid"]]))  # GBMModel makes the same early-stopping split itself
    X = df[num + cat]
    if a.model == "lgbm_seq":
        agg = sequence_aggregates(np.load(a.cache / "seq.npy"), np.load(a.cache / "mask.npy"))
        X = pd.concat([X, agg.set_index(X.index)], axis=1)
    m = GBMModel({"n_jobs": a.threads, "random_state": a.seed}).fit(X.iloc[dev], y[dev], cat)
    p = {s: m.predict_pd(X.iloc[idx[s]]) for s in ("valid", "holdout")}
    info["best_iteration"] = m.best_iteration
else:
    enc = TabularEncoder().fit(df.iloc[idx["train"]], num, cat)
    use_seq = a.model == "transformer"
    if use_seq:
        S, M = np.load(a.cache / "seq.npy", mmap_mode="r"), np.load(a.cache / "mask.npy")

    def pack(s):
        out = enc.transform(df.iloc[idx[s]])
        return out + ((torch.from_numpy(S[idx[s]]), torch.from_numpy(M[idx[s]])) if use_seq else ())

    data = {s: pack(s) for s in idx}
    dims = {"n_channels": S.shape[2], "n_months": S.shape[1]} if use_seq else {}
    net = RepaymentTransformer(data["train"][0].shape[1], enc.cardinalities, **dims)
    info["parameters"] = sum(q.numel() for q in net.parameters())
    log = lambda m: print(m, flush=True)
    info["history"] = fit(
        net, data["train"], y[idx["train"]], data["valid"], y[idx["valid"]], a.epochs, seed=a.seed, log=log
    )
    p = {s: predict(net, data[s]) for s in ("valid", "holdout")}

info |= {"valid_auc": roc_auc_score(y[idx["valid"]], p["valid"]), "seconds": round(time.time() - t0)}
if not a.limit:
    name = f"{a.model}_{a.seed}"
    pd.DataFrame({ID: df[ID].iloc[idx["holdout"]], "p": p["holdout"]}).to_csv(a.cache / f"pred_{name}.csv", index=False)
    pd.DataFrame({ID: df[ID].iloc[idx["valid"]], "p": p["valid"]}).to_csv(a.cache / f"valid_{name}.csv", index=False)
    (a.cache / f"info_{name}.json").write_text(json.dumps(info, indent=2))
print(json.dumps({k: v for k, v in info.items() if k != "history"}))

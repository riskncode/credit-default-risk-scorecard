"""Step 3: score every saved prediction on the holdout, with paired bootstrap intervals for the key differences.

PYTHONPATH=src python scripts/compare_deep.py outputs/deep_cache outputs/tables
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score

from credit_risk.config import ID, TARGET
from credit_risk.metrics import ks

cache, out = Path(sys.argv[1]), Path(sys.argv[2])
df = pd.read_pickle(cache / "table.pkl")
y = df[df["SPLIT"] == "holdout"].set_index(ID)[TARGET]
logit = lambda p: np.log(p / (1 - p))


def load(model):
    runs = [pd.read_csv(f).set_index(ID)["p"].loc[y.index] for f in sorted(cache.glob(f"pred_{model}_[0-9]*.csv"))]
    return runs, 1 / (1 + np.exp(-np.mean([logit(r) for r in runs], axis=0)))  # seed ensemble


names = {"static": "PyTorch MLP, no monthly history", "transformer": "PyTorch Transformer on monthly history",
         "lgbm": "LightGBM, no monthly history", "lgbm_seq": "LightGBM + 76 history aggregates"}  # fmt: skip
P, rows = {}, []
for m, label in names.items():
    runs, P[m] = load(m)
    a = [roc_auc_score(y, r) for r in runs]
    rows.append(
        {
            "model": label,
            "seeds": len(a),
            "auc_single_mean": np.mean(a),
            "auc_single_min": min(a),
            "auc_single_max": max(a),
        }
    )
P["blend"] = 1 / (1 + np.exp(-(logit(P["lgbm_seq"]) + logit(P["transformer"])) / 2))  # equal weights, not tuned
rows.append({"model": "Blend: LightGBM + aggregates and Transformer", "seeds": 1})
for r, p in zip(rows, P.values()):
    r |= {"auc": roc_auc_score(y, p), "gini": 2 * roc_auc_score(y, p) - 1, "ks": ks(y.to_numpy(), p),
          "brier": brier_score_loss(y, p),
          "top10_capture": y.to_numpy()[np.argsort(-p)[: len(p) // 10]].sum() / y.sum()}  # fmt: skip
perf = pd.DataFrame(rows)

rng, yv, B = np.random.default_rng(0), y.to_numpy(), 500
pairs = [
    ("transformer", "static"),
    ("transformer", "lgbm"),
    ("lgbm_seq", "transformer"),
    ("lgbm_seq", "lgbm"),
    ("blend", "lgbm_seq"),
    ("blend", "lgbm"),
]
draws = {q: [] for q in pairs}
for _ in range(B):
    i = rng.integers(0, len(yv), len(yv))
    a = {m: roc_auc_score(yv[i], p[i]) for m, p in P.items()}
    for q in pairs:
        draws[q].append(a[q[0]] - a[q[1]])
diff = pd.DataFrame(
    [{"comparison": f"{a} - {b}", "auc_difference": roc_auc_score(yv, P[a]) - roc_auc_score(yv, P[b]),
      "ci_low": np.percentile(d, 2.5), "ci_high": np.percentile(d, 97.5)} for (a, b), d in draws.items()]
)  # fmt: skip
perf.to_csv(out / "deep_model_performance.csv", index=False)
diff.to_csv(out / "deep_model_differences.csv", index=False)
print(perf.round(4).to_string(index=False), "\n", diff.round(4).to_string(index=False))

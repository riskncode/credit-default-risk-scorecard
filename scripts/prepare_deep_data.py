"""Step 1 of the PyTorch study: features, sequences and the pipeline's own dev/holdout split, cached to disk.

PYTHONPATH=src python scripts/prepare_deep_data.py data/raw outputs/deep_cache
"""

import sys
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

from credit_risk.config import EARLY_STOP_SHARE, HOLDOUT_SHARE, ID, RANDOM_STATE, TARGET
from credit_risk.data import load_tables
from credit_risk.data_quality import clean_application, clean_bureau
from credit_risk.features import build_model_table
from credit_risk.sequences import build_sequences, load_behaviour_tables

raw, cache = Path(sys.argv[1]), Path(sys.argv[2])
cache.mkdir(parents=True, exist_ok=True)
t = load_tables(raw)
app = t["application_train"]
dev_ids, hold_ids = train_test_split(app[ID], test_size=HOLDOUT_SHARE, stratify=app[TARGET], random_state=RANDOM_STATE)
_, _, cap = clean_application(app[app[ID].isin(set(dev_ids))])
app_c, _, _ = clean_application(app, cap)
bureau_c, _ = clean_bureau(t["bureau"])
df = build_model_table(app_c, bureau_c, t["bureau_balance"])

dev = df[df[ID].isin(set(dev_ids))]
_, valid = train_test_split(dev[ID], test_size=EARLY_STOP_SHARE, stratify=dev[TARGET], random_state=RANDOM_STATE)
df["SPLIT"] = np.where(df[ID].isin(set(hold_ids)), "holdout", np.where(df[ID].isin(set(valid)), "valid", "train"))
df.to_pickle(cache / "table.pkl")

pos, cards = load_behaviour_tables(raw)
X, mask = build_sequences(df[ID], t["bureau"], t["bureau_balance"], pos, cards)
np.save(cache / "seq.npy", X)
np.save(cache / "mask.npy", mask)
print(df["SPLIT"].value_counts().to_dict(), X.shape, f"with history: {mask.any(1).mean():.3f}")

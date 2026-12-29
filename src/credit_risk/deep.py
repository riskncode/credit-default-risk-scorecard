"""PyTorch model: a Transformer over monthly repayment history, fused with application and bureau features."""

from __future__ import annotations

import copy
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from torch import nn

from .config import RANDOM_STATE


class TabularEncoder:
    """Clipped z-scores and missing flags for numbers, integer codes for categories. Fit on training rows only."""

    def fit(self, df: pd.DataFrame, num: list[str], cat: list[str]) -> TabularEncoder:
        self.num, self.cat = num, cat
        v = self._raw(df)
        self.median = np.nan_to_num(np.nanmedian(v, axis=0))
        self.lo, self.hi = np.nanpercentile(v, [0.5, 99.5], axis=0)
        z = np.clip(np.where(np.isnan(v), self.median, v), self.lo, self.hi)
        self.mean, self.std = z.mean(0), z.std(0) + 1e-6
        self.has_missing = np.isnan(v).any(0)
        self.levels = {c: {k: i + 1 for i, k in enumerate(sorted(df[c].dropna().astype(str).unique()))} for c in cat}
        return self

    def _raw(self, df):
        v = df[self.num].to_numpy(dtype="float32", na_value=np.nan).astype("float64")
        return np.where(np.isfinite(v), v, np.nan)

    def transform(self, df: pd.DataFrame) -> tuple[torch.Tensor, torch.Tensor]:
        v = self._raw(df)
        miss = np.isnan(v)
        z = (np.clip(np.where(miss, self.median, v), self.lo, self.hi) - self.mean) / self.std
        x = np.concatenate([z, miss[:, self.has_missing]], axis=1).astype("float32")
        codes = [df[c].astype(str).map(self.levels[c]).fillna(0).to_numpy("int64") for c in self.cat]  # 0 = unseen
        return torch.from_numpy(x), torch.from_numpy(np.stack(codes, 1) if codes else np.zeros((len(df), 0), "int64"))

    @property
    def cardinalities(self) -> list[int]:
        return [len(m) + 1 for m in self.levels.values()]


class RepaymentTransformer(nn.Module):
    """Static branch (embeddings + MLP) and, optionally, a masked Transformer encoder over the months.

    Consecutive months are grouped into patches (one token per quarter), so attention runs on 16 tokens, not 48.
    """

    def __init__(
        self, n_num, cards, n_channels=0, n_months=0, patch=3, d=48, heads=4, layers=2, hidden=192, dropout=0.3
    ):
        super().__init__()
        self.embeds = nn.ModuleList(nn.Embedding(c, min(16, (c + 1) // 2)) for c in cards)
        width = n_num + sum(e.embedding_dim for e in self.embeds)
        self.static = nn.Sequential(
            nn.Linear(width, hidden), nn.BatchNorm1d(hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, 64), nn.ReLU(), nn.Dropout(dropout),
        )  # fmt: skip
        self.use_seq = n_channels > 0
        if self.use_seq:
            self.patch = patch
            self.project = nn.Linear(n_channels * patch, d)
            self.position = nn.Parameter(torch.randn(1, n_months // patch, d) * 0.02)
            self.cls = nn.Parameter(torch.zeros(1, 1, d))
            layer = nn.TransformerEncoderLayer(d, heads, 2 * d, dropout=0.1, batch_first=True, norm_first=True)
            self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
            self.norm = nn.LayerNorm(d)
        self.head = nn.Sequential(nn.Linear(64 + (d if self.use_seq else 0), 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x, codes, seq=None, mask=None):
        h = self.static(torch.cat([x] + [e(codes[:, i]) for i, e in enumerate(self.embeds)], dim=1))
        if self.use_seq:
            seq = seq.reshape(len(seq), -1, self.patch * seq.shape[2])
            mask = mask.reshape(len(mask), -1, self.patch).any(2)
            t = torch.cat([self.cls.expand(len(seq), -1, -1), self.project(seq) + self.position], dim=1)
            keep = torch.cat([torch.ones(len(mask), 1, dtype=torch.bool), mask], dim=1)  # CLS is always visible
            h = torch.cat([h, self.norm(self.encoder(t, src_key_padding_mask=~keep)[:, 0])], dim=1)
        return self.head(h).squeeze(1)


def predict(model: nn.Module, data: tuple, batch: int = 4096) -> np.ndarray:
    model.eval()
    with torch.inference_mode():
        n = len(data[0])
        return torch.cat([torch.sigmoid(model(*(a[i : i + batch] for a in data))) for i in range(0, n, batch)]).numpy()


def fit(
    model: nn.Module, train: tuple, y: np.ndarray, valid: tuple, y_valid: np.ndarray, epochs=12, batch=512, lr=1e-3,
    patience=3, seed=RANDOM_STATE, log=print,
) -> list[dict]:  # fmt: skip
    """AdamW, one-cycle learning rate, log-loss; keeps the weights of the epoch with the best validation AUC."""
    gen = torch.Generator().manual_seed(seed)
    y_t = torch.from_numpy(np.asarray(y, dtype="float32"))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    steps = len(y_t) // batch
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=max(1, steps * epochs), pct_start=0.2)
    loss_fn, best, best_state, history = nn.BCEWithLogitsLoss(), -1.0, None, []
    for epoch in range(epochs):
        t0, total = time.time(), 0.0
        model.train()
        order = torch.randperm(len(y_t), generator=gen)
        for s in range(steps):
            i = order[s * batch : (s + 1) * batch]
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(*(a[i] for a in train)), y_t[i])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            total += loss.item()
        auc = roc_auc_score(y_valid, predict(model, valid))
        history.append({"epoch": epoch + 1, "train_loss": total / max(1, steps), "valid_auc": auc})
        log(f"  epoch {epoch + 1}: loss {total / max(1, steps):.4f}, valid AUC {auc:.4f}, {time.time() - t0:.0f}s")
        if auc > best:
            best, best_state = auc, copy.deepcopy(model.state_dict())
        elif epoch + 1 - max(history, key=lambda h: h["valid_auc"])["epoch"] >= patience:
            break
    model.load_state_dict(best_state)
    return history

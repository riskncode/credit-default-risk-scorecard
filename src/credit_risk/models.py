"""Challenger models: gradient boosting (LightGBM) and a small neural network."""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from .config import EARLY_STOP_SHARE, RANDOM_STATE

GBM_PARAMS = dict(
    # Regularised after a first run (31 leaves, 200 rows/leaf) showed development Gini 0.74 vs holdout 0.55.
    objective="binary",
    learning_rate=0.03,
    num_leaves=15,
    max_depth=-1,
    min_child_samples=1000,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.4,
    reg_lambda=10.0,
    reg_alpha=0.0,
    cat_smooth=50,
    min_data_per_group=1000,
    max_cat_threshold=16,
    n_estimators=5000,
    random_state=RANDOM_STATE,
    verbose=-1,
    n_jobs=-1,
)


def to_lgb_frame(X: pd.DataFrame, cat_cols: list[str], categories: dict | None = None):
    X = X.copy()
    categories = categories or {}
    for c in cat_cols:
        s = X[c].astype("string")
        if c not in categories:
            categories[c] = pd.Index(sorted(s.dropna().unique()))
        X[c] = pd.Categorical(s, categories=categories[c])
    return X, categories


class GBMModel:
    def __init__(self, params: dict | None = None):
        self.params = {**GBM_PARAMS, **(params or {})}

    def fit(self, X: pd.DataFrame, y, cat_cols: list[str]) -> GBMModel:
        self.cat_cols = cat_cols
        Xl, self.categories = to_lgb_frame(X, cat_cols)
        Xtr, Xes, ytr, yes = train_test_split(Xl, y, test_size=EARLY_STOP_SHARE, stratify=y, random_state=RANDOM_STATE)
        params = dict(self.params)
        for k in ("min_child_samples", "min_data_per_group"):  # keep leaf sizes sensible on small samples
            params[k] = min(params[k], max(20, len(Xtr) // 150))
        self.model = lgb.LGBMClassifier(**params)
        self.model.fit(
            Xtr, ytr, eval_set=[(Xes, yes)], eval_metric="auc", callbacks=[lgb.early_stopping(200, verbose=False)]
        )  # eval_set works on every LightGBM 4.x
        self.best_iteration = int(self.model.best_iteration_)
        self.columns = list(X.columns)
        return self

    def _frame(self, X):
        return to_lgb_frame(X[self.columns], self.cat_cols, self.categories)[0]

    def predict_pd(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba(self._frame(X), num_iteration=self.best_iteration)[:, 1]

    def importance(self) -> pd.DataFrame:
        b = self.model.booster_
        return pd.DataFrame(
            {"feature": b.feature_name(), "gain": b.feature_importance("gain"), "splits": b.feature_importance("split")}
        ).sort_values("gain", ascending=False)

    def shap_importance(self, X: pd.DataFrame, n: int = 5000) -> pd.DataFrame:
        """Mean |SHAP| from LightGBM's exact TreeSHAP (pred_contrib)."""
        Xs = X.sample(n=min(n, len(X)), random_state=RANDOM_STATE)
        contrib = self.model.predict(self._frame(Xs), pred_contrib=True, num_iteration=self.best_iteration)
        vals = np.abs(contrib[:, :-1]).mean(axis=0)
        return pd.DataFrame({"feature": self.columns, "mean_abs_shap": vals}).sort_values(
            "mean_abs_shap", ascending=False
        )


class NeuralNetModel:
    """Feed-forward network (64-32, ReLU, Adam) on the WoE features, so no imputation or encoding is needed.

    sklearn's built-in early stopping monitors accuracy, which is useless at an 8% default rate
    (predicting "no default" is already 92% accurate). Training is therefore run epoch by epoch
    with ``partial_fit`` and stopped on the validation log-loss instead.
    """

    def __init__(self, max_epochs: int = 60, patience: int = 6):
        self.max_epochs, self.patience = max_epochs, patience

    def fit(self, woe_X: pd.DataFrame, y) -> NeuralNetModel:
        import copy

        from sklearn.metrics import log_loss

        self.columns = list(woe_X.columns)
        y = np.asarray(y)
        Xtr, Xva, ytr, yva = train_test_split(
            woe_X.to_numpy(), y, test_size=EARLY_STOP_SHARE, stratify=y, random_state=RANDOM_STATE
        )
        self.scaler = StandardScaler().fit(Xtr)
        Xtr, Xva = self.scaler.transform(Xtr), self.scaler.transform(Xva)
        net = MLPClassifier(
            hidden_layer_sizes=(64, 32), alpha=1e-3, batch_size=512, learning_rate_init=5e-4, random_state=RANDOM_STATE
        )
        rng = np.random.default_rng(RANDOM_STATE)
        best, best_net, wait, self.history = np.inf, None, 0, []
        for _ in range(self.max_epochs):
            order = rng.permutation(len(Xtr))
            net.partial_fit(Xtr[order], ytr[order], classes=[0, 1])
            loss = log_loss(yva, net.predict_proba(Xva)[:, 1])
            self.history.append(loss)
            if loss < best - 1e-5:
                best, best_net, wait = loss, copy.deepcopy(net), 0
            else:
                wait += 1
                if wait >= self.patience:
                    break
        self.model, self.best_epoch = best_net, int(np.argmin(self.history)) + 1
        return self

    def predict_pd(self, woe_X: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba(self.scaler.transform(woe_X[self.columns].to_numpy()))[:, 1]

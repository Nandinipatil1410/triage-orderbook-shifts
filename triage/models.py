"""Forecasting models and metrics.

Models output calibrated probabilities P(down, flat, up) -- trained WITHOUT class
weights, because the surprise check (actual - expected log loss) needs honest
probabilities. The imbalance ("flat" dominates) is handled at decision time:
hard labels use argmax of P / training class frequency ("prior-adjusted"), which
gives macro-F1 / per-class recall the same benefit class weights would.

    prior    -- always predicts the training class frequencies (the floor to beat)
    logistic -- multinomial logistic regression on standardised features (baseline)
    lgbm     -- compact LightGBM, early-stopped on a validation block (main model)
"""
from __future__ import annotations

import time

import lightgbm as lgb
import numpy as np

EPS = 1e-12
CLASS_NAMES = ("down", "flat", "up")


class PriorModel:
    kind = "prior"

    def fit(self, X, y, X_val=None, y_val=None):
        self.p = np.bincount(y.astype(int), minlength=3) / len(y)
        return self

    def predict_proba(self, X):
        return np.tile(self.p, (len(X), 1))


class LogisticModel:
    kind = "logistic"

    def __init__(self, C: float = 1.0, seed: int = 42):
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        self.pipe = make_pipeline(StandardScaler(),
                                  LogisticRegression(C=C, max_iter=300, random_state=seed))

    def fit(self, X, y, X_val=None, y_val=None):
        self.pipe.fit(X, y.astype(int))
        return self

    def predict_proba(self, X):
        return self.pipe.predict_proba(X)


class LGBMModel:
    kind = "lgbm"

    def __init__(self, params: dict, num_boost_round: int = 300, early_stopping: int = 30):
        self.params = dict(params)
        self.num_boost_round = num_boost_round
        self.early_stopping = early_stopping
        self.booster: lgb.Booster | None = None

    def fit(self, X, y, X_val=None, y_val=None):
        dtr = lgb.Dataset(X, y.astype(int), free_raw_data=True)
        cbs, valid = [], []
        if X_val is not None:
            valid = [lgb.Dataset(X_val, y_val.astype(int), reference=dtr)]
            cbs = [lgb.early_stopping(self.early_stopping, verbose=False)]
        self.booster = lgb.train(self.params, dtr, num_boost_round=self.num_boost_round,
                                 valid_sets=valid, callbacks=cbs)
        return self

    def predict_proba(self, X):
        return self.booster.predict(X, num_iteration=self.booster.best_iteration or None)


def make_model(kind: str, cfg: dict):
    m = cfg["models"]
    if kind == "prior":
        return PriorModel()
    if kind == "logistic":
        return LogisticModel(C=m["logistic"]["C"], seed=cfg["seed"])
    if kind == "lgbm":
        p = dict(m["lgbm"]["params"])
        p["seed"] = cfg["seed"]
        return LGBMModel(p, m["lgbm"]["num_boost_round"], m["lgbm"]["early_stopping"])
    raise ValueError(kind)


# ------------------------------------------------------------------ metrics
def row_log_loss(y, P) -> np.ndarray:
    return -np.log(np.clip(P[np.arange(len(y)), y.astype(int)], EPS, 1.0))


def row_entropy(P) -> np.ndarray:
    """Expected log loss if the model's own probabilities were true."""
    Pc = np.clip(P, EPS, 1.0)
    return -(Pc * np.log(Pc)).sum(1)


def decide(P, train_prior) -> np.ndarray:
    return np.argmax(P / np.asarray(train_prior)[None, :], axis=1)


def metrics(y, P, train_prior) -> dict:
    from sklearn.metrics import f1_score, recall_score
    y = y.astype(int)
    yhat = decide(P, train_prior)
    rec = recall_score(y, yhat, labels=[0, 1, 2], average=None, zero_division=0)
    return {
        "n": int(len(y)),
        "log_loss": float(row_log_loss(y, P).mean()),
        "expected_log_loss": float(row_entropy(P).mean()),
        "macro_f1": float(f1_score(y, yhat, labels=[0, 1, 2], average="macro", zero_division=0)),
        **{f"recall_{c}": float(r) for c, r in zip(CLASS_NAMES, rec)},
    }


def timed_fit(model, *args):
    t0 = time.perf_counter()
    model.fit(*args)
    return model, time.perf_counter() - t0

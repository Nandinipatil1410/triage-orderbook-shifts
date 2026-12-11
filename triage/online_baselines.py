"""Streaming / online adaptive baselines using our own ADWIN (triage/adwin.py).

Replaces river's ARF after Windows Smart App Control blocked river's compiled .pyd binary.
Zero extra dependencies (pure Python + numpy + scikit-learn + triage.adwin).

Two causal streaming baselines (warm-started on the champion's training day, updated
continuously every second once 1-s labels mature):

  1. OnlineSGDADWIN:
     Causal running Welford z-scaler (updated every second after prediction, re-centered on
     ADWIN reset) + SGDClassifier(loss='log_loss') updated every second via partial_fit,
     with an ADWIN monitor on per-second log loss that resets on drift.

  2. AdaptiveForestADWIN (ARF-style sliding-window forest, inspired by Gomes et al. 2017):
     Ensemble of M shallow feature-subsampled batch decision trees (max_depth=6) initialized
     via Poisson(6) bagging. Unlike true Hoeffding-tree ARF (where trees grow incrementally
     on every sample), trees here remain static between drift events and are replaced from a
     post-warning sliding window when per-tree ADWIN warning (delta_w=0.01) / drift
     (delta_d=0.002) triggers. Ensemble probabilities are averaged across trees weighted by
     exponentially smoothed per-tree inverse log loss.
"""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import SGDClassifier
from sklearn.tree import DecisionTreeClassifier

from triage.adwin import ADWIN
from triage.models import EPS, row_log_loss
from triage.stream import H, RPS


def _clip_proba(P: np.ndarray) -> np.ndarray:
    P = np.clip(P, 1e-6, 1.0)
    return P / P.sum(axis=1, keepdims=True)


class OnlineSGDADWIN:
    """Streaming logistic classifier (partial_fit every second) + ADWIN drift reset."""

    def __init__(self, n_features: int, seed: int = 42, adwin_delta: float = 0.002,
                 reset_window_s: int = 180):
        self.nf = n_features
        self.seed = seed
        self.delta = adwin_delta
        self.reset_window_s = reset_window_s
        self.mean = np.zeros(n_features, dtype=np.float64)
        self.m2 = np.zeros(n_features, dtype=np.float64)
        self.var = np.ones(n_features, dtype=np.float64)
        self.count = 0
        self.clf = self._new_clf(seed)
        self.adwin = ADWIN(delta=adwin_delta, clock=4)
        self.resets = 0

    @staticmethod
    def _new_clf(seed: int) -> SGDClassifier:
        return SGDClassifier(loss="log_loss", alpha=1e-3, learning_rate="constant",
                             eta0=0.002, random_state=seed)

    def _reset_welford(self, X_batch: np.ndarray) -> None:
        X_batch = np.asarray(X_batch, dtype=np.float64)
        self.count = int(len(X_batch))
        self.mean = np.mean(X_batch, axis=0)
        self.m2 = np.sum((X_batch - self.mean) ** 2, axis=0)
        self.var = self.m2 / max(self.count, 1) + 1e-8

    def _update_welford(self, X_batch: np.ndarray) -> None:
        """Exact parallel Welford update (Chan et al. 1979) of running mean and variance."""
        X_batch = np.asarray(X_batch, dtype=np.float64)
        b_n = len(X_batch)
        if b_n == 0:
            return
        b_mean = np.mean(X_batch, axis=0)
        b_m2 = np.sum((X_batch - b_mean) ** 2, axis=0)
        if self.count == 0:
            self.mean = b_mean
            self.m2 = b_m2
            self.count = b_n
        else:
            n_new = self.count + b_n
            delta = b_mean - self.mean
            self.mean = self.mean + delta * (b_n / n_new)
            self.m2 = self.m2 + b_m2 + (delta ** 2) * (self.count * b_n / n_new)
            self.count = n_new
        self.var = self.m2 / max(self.count, 1) + 1e-8

    def _scale(self, X: np.ndarray) -> np.ndarray:
        return np.clip((X - self.mean) / np.sqrt(self.var + 1e-8), -5.0, 5.0)

    def warm_start(self, X_tr: np.ndarray, y_tr: np.ndarray) -> OnlineSGDADWIN:
        self._reset_welford(X_tr)
        Xs = self._scale(X_tr)
        # Fit initial streaming linear weights over a shuffled pass on warm-start data
        rng = np.random.default_rng(self.seed)
        idx = rng.permutation(len(y_tr))
        self.clf.partial_fit(Xs[idx], y_tr[idx].astype(int), classes=np.array([0, 1, 2]))
        return self

    def simulate_stream(self, X: np.ndarray, y: np.ndarray) -> dict:
        n_sec = len(y) // RPS
        n = n_sec * RPS
        P = np.zeros((n, 3), dtype=np.float32)
        events = []
        for s in range(n_sec):
            r0, r1 = s * RPS, (s + 1) * RPS
            Xs = self._scale(X[r0:r1])
            P[r0:r1] = _clip_proba(self.clf.predict_proba(Xs))
            # Strictly causal: update running feature statistics AFTER predicting current second
            self._update_welford(X[r0:r1])
            if s >= 1:
                m0, m1 = r0 - H, r1 - H
                Xm = self._scale(X[m0:m1])
                ym = y[m0:m1].astype(int)
                ll = float(row_log_loss(ym, P[m0:m1].astype(np.float64)).mean())
                before = self.adwin.estimation
                self.adwin.update(ll)
                if self.adwin.drift_detected and self.adwin.estimation > before:
                    lo = max(0, m1 - self.reset_window_s * RPS)
                    self.resets += 1
                    self._reset_welford(X[lo:m1])
                    self.clf = self._new_clf(self.seed + self.resets)
                    self.clf.partial_fit(self._scale(X[lo:m1]), y[lo:m1].astype(int),
                                         classes=np.array([0, 1, 2]))
                    self.adwin = ADWIN(delta=self.delta, clock=4)
                    events.append(dict(second=s, kind="adwin_reset"))
                else:
                    self.clf.partial_fit(Xm, ym)
        return dict(P=P, resets=self.resets, events=events)


class AdaptiveForestADWIN:
    """ARF-style sliding-window forest (inspired by Gomes et al. 2017): static shallow
    decision trees with Poisson(6) bagging + per-tree ADWIN warning/drift monitors that
    refit and swap replacement trees on post-warning windows (not incremental Hoeffding trees)."""

    def __init__(self, n_trees: int = 10, max_depth: int = 6, min_samples_leaf: int = 60,
                 warn_delta: float = 0.01, drift_delta: float = 0.002, lam: float = 6.0,
                 min_bg_rows: int = 1800, max_bg_rows: int = 18000, seed: int = 42):
        self.n_trees = n_trees
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.warn_delta = warn_delta
        self.drift_delta = drift_delta
        self.lam = lam
        self.min_bg_rows = min_bg_rows
        self.max_bg_rows = max_bg_rows
        self.rng = np.random.default_rng(seed)
        self.trees: list[DecisionTreeClassifier] = []
        self.warn_det: list[ADWIN] = []
        self.drift_det: list[ADWIN] = []
        self.warn_start: list[int | None] = []
        self.ewma_ll: np.ndarray = np.ones(n_trees, dtype=np.float64)
        self.swaps = 0

    def _fit_one(self, X: np.ndarray, y: np.ndarray) -> DecisionTreeClassifier:
        w = self.rng.poisson(self.lam, size=len(y)).astype(np.float64)
        if w.sum() == 0:
            w = np.ones(len(y), dtype=np.float64)
        min_leaf = min(self.min_samples_leaf, max(20, len(y) // 30))
        tree = DecisionTreeClassifier(
            max_depth=self.max_depth,
            max_features="sqrt",
            min_samples_leaf=min_leaf,
            random_state=int(self.rng.integers(0, 2**31 - 1)),
        )
        tree.fit(X, y.astype(int), sample_weight=w)
        return tree

    @staticmethod
    def _tree_proba(tree: DecisionTreeClassifier, X: np.ndarray) -> np.ndarray:
        raw = tree.predict_proba(X)
        if raw.shape[1] == 3:
            return raw
        out = np.zeros((len(X), 3), dtype=np.float64)
        for j, cls in enumerate(tree.classes_):
            out[:, int(cls)] = raw[:, j]
        return out

    def warm_start(self, X_tr: np.ndarray, y_tr: np.ndarray, max_init_rows: int = 80_000) -> AdaptiveForestADWIN:
        if len(y_tr) > max_init_rows:
            step = max(1, len(y_tr) // max_init_rows)
            X_tr, y_tr = X_tr[::step], y_tr[::step]
        self.trees = [self._fit_one(X_tr, y_tr) for _ in range(self.n_trees)]
        self.warn_det = [ADWIN(delta=self.warn_delta, clock=4) for _ in range(self.n_trees)]
        self.drift_det = [ADWIN(delta=self.drift_delta, clock=4) for _ in range(self.n_trees)]
        self.warn_start = [None] * self.n_trees
        self.ewma_ll = np.ones(self.n_trees, dtype=np.float64)
        return self

    def simulate_stream(self, X: np.ndarray, y: np.ndarray) -> dict:
        n_sec = len(y) // RPS
        n = n_sec * RPS
        P = np.zeros((n, 3), dtype=np.float32)
        tree_preds_prev = [None] * self.n_trees
        events = []
        alpha = 0.02  # smooth per-tree inverse-loss weighting
        for s in range(n_sec):
            r0, r1 = s * RPS, (s + 1) * RPS
            Xs = X[r0:r1]
            # Weighted vote across trees (inverse smoothed log-loss)
            weights = 1.0 / np.maximum(self.ewma_ll, 0.05)
            weights /= weights.sum()
            cur_preds = [self._tree_proba(t, Xs) for t in self.trees]
            ens = sum(w * p for w, p in zip(weights, cur_preds))
            P[r0:r1] = _clip_proba(ens)

            if s >= 1:
                m0, m1 = r0 - H, r1 - H
                ym = y[m0:m1].astype(int)
                for i in range(self.n_trees):
                    pm = _clip_proba(tree_preds_prev[i])
                    ll_i = float(row_log_loss(ym, pm).mean())
                    self.ewma_ll[i] = (1 - alpha) * self.ewma_ll[i] + alpha * ll_i
                    wb = self.warn_det[i].estimation
                    self.warn_det[i].update(ll_i)
                    if self.warn_det[i].drift_detected and self.warn_det[i].estimation > wb:
                        if self.warn_start[i] is None:
                            self.warn_start[i] = m0
                    db = self.drift_det[i].estimation
                    self.drift_det[i].update(ll_i)
                    if self.drift_det[i].drift_detected and self.drift_det[i].estimation > db:
                        # Fit replacement background tree on post-warning buffer (bounded)
                        lo = self.warn_start[i] if self.warn_start[i] is not None else max(0, m1 - self.min_bg_rows)
                        if m1 - lo < self.min_bg_rows:
                            lo = max(0, m1 - self.min_bg_rows)
                        if m1 - lo > self.max_bg_rows:
                            lo = m1 - self.max_bg_rows
                        self.trees[i] = self._fit_one(X[lo:m1], y[lo:m1])
                        self.warn_det[i] = ADWIN(delta=self.warn_delta, clock=4)
                        self.drift_det[i] = ADWIN(delta=self.drift_delta, clock=4)
                        self.warn_start[i] = None
                        self.ewma_ll[i] = float(np.median(self.ewma_ll))
                        self.swaps += 1
                        events.append(dict(second=s, kind="tree_swap", tree=i, train_rows=int(m1 - lo)))
            tree_preds_prev = cur_preds
        return dict(P=P, swaps=self.swaps, events=events)

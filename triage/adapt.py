"""Champion model, the three fixes (L1-L3) and the champion-challenger gate."""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
from scipy.optimize import minimize_scalar

from triage.models import decide, make_model, row_log_loss


def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


class Champion:
    """A LightGBM booster plus an L1 temperature. `version` = 'v<model>.<calibration>'."""

    def __init__(self, booster: lgb.Booster, T: float = 1.0, model_no: int = 0, cal_no: int = 0,
                 train_prior=None):
        self.booster, self.T = booster, T
        self.model_no, self.cal_no = model_no, cal_no
        self.train_prior = np.asarray(train_prior if train_prior is not None else [1 / 3] * 3)

    @property
    def version(self) -> str:
        return f"v{self.model_no}.{self.cal_no}"

    def raw(self, X: np.ndarray) -> np.ndarray:
        return self.booster.predict(X, raw_score=True, num_threads=1)

    def proba(self, X: np.ndarray) -> np.ndarray:
        return softmax(self.raw(X) / self.T)


# ------------------------------------------------------------------ fixes
def fit_temperature(raw: np.ndarray, y: np.ndarray) -> float:
    """L1: one scalar T minimising log loss of softmax(raw / T) on recent matured rows."""
    idx = np.arange(len(y))

    def nll(T):
        p = softmax(raw / T)
        return -np.log(np.clip(p[idx, y], 1e-12, 1)).mean()

    return float(minimize_scalar(nll, bounds=(0.05, 20.0), method="bounded",
                                 options={"xatol": 1e-3}).x)


def l2_refit(champ: Champion, X: np.ndarray, y: np.ndarray, decay: float) -> Champion:
    """L2: same trees, leaf values re-estimated on recent rows and blended with the old
    ones (new_leaf = decay * old + (1 - decay) * refit)."""
    b = champ.booster.refit(X, y, decay_rate=decay, num_threads=1)
    prior = np.bincount(y, minlength=3) / len(y)
    return Champion(b, 1.0, champ.model_no + 1, 0, prior)


def l3_retrain(champ: Champion, X: np.ndarray, y: np.ndarray, cfg: dict, val_frac: float = 0.2) -> Champion:
    """L3: a new LightGBM on the recent window; its last 20% is used for early stopping."""
    n = len(y)
    cut = int(n * (1 - val_frac))
    m = make_model("lgbm", cfg)
    m.params["num_threads"] = cfg["adapt"]["l3_threads"]
    # short post-change windows: keep leaves at <= 1/10 of the training rows so trees can still split
    m.params["min_data_in_leaf"] = int(min(m.params["min_data_in_leaf"], max(100, cut // 10)))
    m.fit(X[:cut], y[:cut], X[cut:], y[cut:])
    prior = np.bincount(y, minlength=3) / n
    return Champion(m.booster, 1.0, champ.model_no + 1, 0, prior)


# ------------------------------------------------------------------ gate
def gate(champ_p: np.ndarray, cand_p: np.ndarray, y: np.ndarray, train_prior,
         margin: float, recall_tol: float) -> tuple[bool, dict]:
    """Promote only if the candidate's log loss on the unseen shadow block is better by
    `margin` (relative) and no class's recall drops by more than `recall_tol`."""
    ll_c, ll_n = row_log_loss(y, champ_p).mean(), row_log_loss(y, cand_p).mean()
    rec = []
    for p in (champ_p, cand_p):
        yh = decide(p, train_prior)
        rec.append([((yh == k) & (y == k)).sum() / max((y == k).sum(), 1) for k in range(3)])
    drop = max(rc - rn for rc, rn in zip(*rec))
    ok = (ll_n <= ll_c * (1 - margin)) and (drop <= recall_tol)
    return ok, dict(ll_champion=float(ll_c), ll_candidate=float(ll_n), max_recall_drop=float(drop))

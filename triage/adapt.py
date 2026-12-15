"""Champion model, the three fixes (L1-L3) and the champion-challenger gate."""
from __future__ import annotations

import lightgbm as lgb
import numpy as np

from triage.models import decide, make_model, row_log_loss


def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


class Champion:
    """A LightGBM booster plus L1 calibration (temperature T and optional logit bias b).
    `version` = 'v<model>.<calibration>'."""

    def __init__(self, booster: lgb.Booster, T: float = 1.0, model_no: int = 0, cal_no: int = 0,
                 train_prior=None, bias=None):
        self.booster, self.T = booster, T
        self.model_no, self.cal_no = model_no, cal_no
        self.train_prior = np.asarray(train_prior if train_prior is not None else [1 / 3] * 3)
        self.bias = None if bias is None else np.asarray(bias, dtype=np.float64)

    @property
    def version(self) -> str:
        return f"v{self.model_no}.{self.cal_no}"

    def raw(self, X: np.ndarray) -> np.ndarray:
        return self.booster.predict(X, raw_score=True, num_threads=1)

    def raw_and_proba(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (uncalibrated softmax(raw), calibrated softmax(raw/T + bias)) in one booster pass."""
        z = self.raw(X)
        p_raw = softmax(z)
        zc = z / self.T
        if self.bias is not None:
            zc = zc + self.bias[None, :]
        return p_raw, softmax(zc)

    def proba(self, X: np.ndarray) -> np.ndarray:
        z = self.raw(X) / self.T
        if self.bias is not None:
            z = z + self.bias[None, :]
        return softmax(z)


# ------------------------------------------------------------------ fixes
def fit_temperature(raw: np.ndarray, y: np.ndarray) -> float:
    """L1: one scalar T in [0.05, 20.0] minimising log loss of softmax(raw / T).
    Solved via damped 1D Newton-Raphson in beta = 1 / T (strictly convex, < 1 ms)."""
    z = np.ascontiguousarray(raw, dtype=np.float64)
    y = np.asarray(y, dtype=np.intp)
    if z.shape[1] != 3:
        from scipy.optimize import minimize_scalar
        idx = np.arange(len(y))

        def nll(T):
            p = softmax(z / T)
            return -np.log(np.clip(p[idx, y], 1e-12, 1)).mean()

        return float(minimize_scalar(nll, bounds=(0.05, 20.0), method="bounded",
                                     options={"xatol": 1e-3}).x)

    z0, z1, z2 = z[:, 0], z[:, 1], z[:, 2]
    z0_sq, z1_sq, z2_sq = z0 * z0, z1 * z1, z2 * z2
    zy_mean = float(z[np.arange(len(y)), y].mean())

    def eval_state(b: float):
        a0, a1, a2 = b * z0, b * z1, b * z2
        m = np.maximum(np.maximum(a0, a1), a2)
        e0, e1, e2 = np.exp(a0 - m), np.exp(a1 - m), np.exp(a2 - m)
        s = e0 + e1 + e2
        loss = float((m + np.log(s)).mean()) - b * zy_mean
        return loss, e0, e1, e2, s

    beta = 1.0
    cur_loss, e0, e1, e2, s = eval_state(beta)
    for _ in range(15):
        inv = 1.0 / s
        p0, p1, p2 = e0 * inv, e1 * inv, e2 * inv
        ez = p0 * z0 + p1 * z1 + p2 * z2
        g = float(ez.mean()) - zy_mean
        if abs(g) < 1e-7:
            break
        h = float((p0 * z0_sq + p1 * z1_sq + p2 * z2_sq - ez * ez).mean())
        if h < 1e-12:
            break
        step = g / h
        cand = min(max(beta - step, 0.05), 20.0)
        if abs(cand - beta) < 1e-7:
            break
        cand_loss, ce0, ce1, ce2, cs = eval_state(cand)
        while cand_loss > cur_loss + 1e-12 and abs(cand - beta) > 1e-6:
            cand = 0.5 * (beta + cand)
            cand_loss, ce0, ce1, ce2, cs = eval_state(cand)
        if cand_loss > cur_loss + 1e-12:
            break
        beta, cur_loss, e0, e1, e2, s = cand, cand_loss, ce0, ce1, ce2, cs
        if abs(step) < 1e-5:
            break
    return float(1.0 / beta)


def fit_affine_l1(raw: np.ndarray, y: np.ndarray, reg: float = 1e-4) -> tuple[float, np.ndarray]:
    """L1+: scalar temperature T + 3-class logit bias b minimising log loss of
    softmax(raw / T + b) with tiny L2 ridge on b (identifiability: b[1] = 0).
    Solves both confidence miscalibration AND class-prior shifts in ~1-2 ms."""
    z = np.ascontiguousarray(raw, dtype=np.float64)
    y = np.asarray(y, dtype=np.intp)
    n = len(y)
    z0, z1, z2 = z[:, 0], z[:, 1], z[:, 2]
    z0_sq, z1_sq, z2_sq = z0 * z0, z1 * z1, z2 * z2
    zy_mean = float(z[np.arange(n), y].mean())
    y0_mean = float((y == 0).mean())
    y2_mean = float((y == 2).mean())

    def eval_loss(beta: float, b0: float, b2: float) -> float:
        a0, a1, a2 = beta * z0 + b0, beta * z1, beta * z2 + b2
        m = np.maximum(np.maximum(a0, a1), a2)
        lse = m + np.log(np.exp(a0 - m) + np.exp(a1 - m) + np.exp(a2 - m))
        return float(lse.mean()) - beta * zy_mean - b0 * y0_mean - b2 * y2_mean + 0.5 * reg * (b0 * b0 + b2 * b2)

    beta, b0, b2 = 1.0, 0.0, 0.0
    cur_loss = eval_loss(beta, b0, b2)
    for _ in range(15):
        a0, a1, a2 = beta * z0 + b0, beta * z1, beta * z2 + b2
        m = np.maximum(np.maximum(a0, a1), a2)
        e0, e1, e2 = np.exp(a0 - m), np.exp(a1 - m), np.exp(a2 - m)
        inv = 1.0 / (e0 + e1 + e2)
        p0, p1, p2 = e0 * inv, e1 * inv, e2 * inv
        ez = p0 * z0 + p1 * z1 + p2 * z2
        g = np.array([
            float(ez.mean()) - zy_mean,
            float(p0.mean()) - y0_mean + reg * b0,
            float(p2.mean()) - y2_mean + reg * b2,
        ])
        if np.max(np.abs(g)) < 1e-6:
            break
        h_bb = float((p0 * z0_sq + p1 * z1_sq + p2 * z2_sq - ez * ez).mean()) + 1e-8
        h_b0 = float((p0 * (z0 - ez)).mean())
        h_b2 = float((p2 * (z2 - ez)).mean())
        h_00 = float((p0 * (1.0 - p0)).mean()) + reg
        h_22 = float((p2 * (1.0 - p2)).mean()) + reg
        h_02 = float((-p0 * p2).mean())
        H = np.array([[h_bb, h_b0, h_b2], [h_b0, h_00, h_02], [h_b2, h_02, h_22]])
        try:
            step = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            break
        alpha = 1.0
        moved = False
        for _ in range(8):
            nb = min(max(beta - alpha * step[0], 0.05), 20.0)
            n0 = min(max(b0 - alpha * step[1], -6.0), 6.0)
            n2 = min(max(b2 - alpha * step[2], -6.0), 6.0)
            nl = eval_loss(nb, n0, n2)
            if nl <= cur_loss + 1e-12:
                beta, b0, b2, cur_loss = nb, n0, n2, nl
                moved = True
                break
            alpha *= 0.5
        if not moved or float(np.max(np.abs(alpha * step))) < 1e-5:
            break
    bias = np.array([b0, 0.0, b2], dtype=np.float64)
    bias -= bias.mean()  # zero-mean gauge (invariant under softmax)
    return float(1.0 / beta), bias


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


def guard_l1_fit(raw: np.ndarray, y: np.ndarray, champ_T: float = 1.0, champ_bias=None,
                 affine: bool = True, margin: float = 0.01, holdout_frac: float = 0.25,
                 purge_rows: int = 10) -> tuple[bool, float, np.ndarray | None, dict]:
    """Causal chronological split-window guard for L1 / L1+ calibration.

    Fits (T, bias) on the earlier (1 - holdout_frac) of the matured window (minus a
    1-second purge gap so overlapping labels never straddle), then checks whether it
    improves log loss over the current champion's calibration on the unseen most-recent
    holdout slice by at least `margin` (relative). If it passes, refits on the full
    matured window for lowest variance. Runs in ~2-3 ms with zero future lookahead.
    """
    n = len(y)
    cut = int(n * (1.0 - holdout_frac))
    fit_end = cut - purge_rows
    if fit_end < 200 or (n - cut) < 100:
        if affine:
            T_f, b_f = fit_affine_l1(raw, y)
        else:
            T_f, b_f = fit_temperature(raw, y), None
        return False, T_f, b_f, dict(reason="window_too_short", n=int(n))

    raw_fit, y_fit = raw[:fit_end], y[:fit_end]
    raw_ho, y_ho = raw[cut:], y[cut:]

    zc = raw_ho / champ_T
    if champ_bias is not None:
        zc = zc + np.asarray(champ_bias, dtype=np.float64)[None, :]
    ll_champ = float(row_log_loss(y_ho, softmax(zc)).mean())

    if affine:
        T_tr, b_tr = fit_affine_l1(raw_fit, y_fit)
        zn = raw_ho / T_tr + b_tr[None, :]
    else:
        T_tr, b_tr = fit_temperature(raw_fit, y_fit), None
        zn = raw_ho / T_tr
    ll_cand = float(row_log_loss(y_ho, softmax(zn)).mean())

    ok = bool(ll_cand <= ll_champ * (1.0 - margin))
    if ok:
        if affine:
            T_out, b_out = fit_affine_l1(raw, y)
        else:
            T_out, b_out = fit_temperature(raw, y), None
    else:
        T_out, b_out = T_tr, b_tr

    return ok, float(T_out), b_out, dict(
        ll_champion_ho=round(ll_champ, 5),
        ll_candidate_ho=round(ll_cand, 5),
        T_ho=round(float(T_tr), 3),
        T_final=round(float(T_out), 3),
    )


# ------------------------------------------------------------------ gate
def gate(champ_p: np.ndarray, cand_p: np.ndarray, y: np.ndarray, train_prior,
         margin: float, recall_tol: float,
         fair_prior: bool = False, cand_prior=None, recent_prior=None,
         min_class_support: int = 15, min_recall_floor: float = 0.15) -> tuple[bool, dict]:
    """Promote only if the candidate's log loss on the unseen shadow block is better by
    `margin` (relative) and recall stays within tolerance.

    Legacy mode (`fair_prior=False`): applies `train_prior` to both models and checks
    max per-class recall drop <= `recall_tol` (preserved for v2/v3 reproducibility).

    Fair mode (`fair_prior=True`): evaluates each model using its own calibrated prior
    (`train_prior` for champion, `cand_prior` for candidate, or shared `recent_prior`),
    requires `min_class_support` rows per class (falling back to pooled directional vs
    flat so majority 'flat' is never judged alone), checks macro-recall drop <= `recall_tol`
    across supported classes, and blocks any supported class from collapsing below
    `min_recall_floor` (when the champion was above the floor).
    """
    ll_c, ll_n = float(row_log_loss(y, champ_p).mean()), float(row_log_loss(y, cand_p).mean())
    if not fair_prior:
        rec = []
        for p in (champ_p, cand_p):
            yh = decide(p, train_prior)
            rec.append([((yh == k) & (y == k)).sum() / max((y == k).sum(), 1) for k in range(3)])
        drop = max(rc - rn for rc, rn in zip(*rec))
        ok = bool((ll_n <= ll_c * (1 - margin)) and (drop <= recall_tol))
        return ok, dict(ll_champion=ll_c, ll_candidate=ll_n, max_recall_drop=float(drop))

    p_c = recent_prior if recent_prior is not None else train_prior
    p_n = recent_prior if recent_prior is not None else (cand_prior if cand_prior is not None else train_prior)
    p_c = np.clip(np.asarray(p_c, dtype=np.float64), 1e-4, 1.0)
    p_n = np.clip(np.asarray(p_n, dtype=np.float64), 1e-4, 1.0)
    yh_c, yh_n = decide(champ_p, p_c), decide(cand_p, p_n)
    counts = [int((y == k).sum()) for k in range(3)]
    rec_c = [float(((yh_c == k) & (y == k)).sum() / max(counts[k], 1)) for k in range(3)]
    rec_n = [float(((yh_n == k) & (y == k)).sum() / max(counts[k], 1)) for k in range(3)]

    supported = [k for k in range(3) if counts[k] >= min_class_support]
    if len(supported) < 2:
        # Never evaluate recall on majority 'flat' alone: pool non-flat {0, 2} as directional
        dir_mask = y != 1
        flat_mask = y == 1
        rc_eval, rn_eval = [], []
        if flat_mask.sum() > 0:
            rc_eval.append(float(((yh_c == 1) & flat_mask).sum() / flat_mask.sum()))
            rn_eval.append(float(((yh_n == 1) & flat_mask).sum() / flat_mask.sum()))
        if dir_mask.sum() > 0:
            rc_eval.append(float(((yh_c == y) & dir_mask).sum() / dir_mask.sum()))
            rn_eval.append(float(((yh_n == y) & dir_mask).sum() / dir_mask.sum()))
        macro_drop = float(np.mean(rc_eval) - np.mean(rn_eval)) if rc_eval else 0.0
        max_drop = float(max(a - b for a, b in zip(rc_eval, rn_eval))) if rc_eval else 0.0
        collapsed = any(a >= min_recall_floor and b < min_recall_floor for a, b in zip(rc_eval, rn_eval))
    else:
        macro_drop = float(np.mean([rec_c[k] for k in supported]) - np.mean([rec_n[k] for k in supported]))
        max_drop = float(max(rec_c[k] - rec_n[k] for k in supported))
        collapsed = any(rec_c[k] >= min_recall_floor and rec_n[k] < min_recall_floor for k in supported)

    ok = bool((ll_n <= ll_c * (1 - margin)) and (macro_drop <= recall_tol) and (not collapsed))
    return ok, dict(
        ll_champion=ll_c,
        ll_candidate=ll_n,
        max_recall_drop=max_drop,
        macro_recall_drop=macro_drop,
        supported_classes=supported,
        collapsed=collapsed,
        recall_champion=[round(r, 4) for r in rec_c],     # down, flat, up (reported, not used above)
        recall_candidate=[round(r, 4) for r in rec_n],
    )

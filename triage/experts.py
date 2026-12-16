"""Multi-head regime bank + causal Fixed-Share Online Hedge (Herbster & Warmuth 1998).

Addresses two fundamental limits of single-head slow-path adaptation:
  1. First-10-minute paralysis: shifts weight across pre-trained regime heads in seconds
     using only matured t-1s log losses (zero retrain delay, zero shadow-gate wait).
  2. Retains Calm so its weight can recover when its relative losses improve.

Four-head bank (or 3-head when no strictly earlier stressed day exists):
  0. calm      : frozen copy of the initial deployed champion (permanent rollback anchor)
  1. stressed  : pre-trained on strictly earlier high-volatility Tardis days (< target_day)
  2. adapted   : active TRIAGE champion updated by the gated L1+/L2/L3 slow path
  3. defensive : zero-cost causal EWMA empirical class prior (Laplace-smoothed toward 1/3),
                 providing immediate protection during novel shifts (e.g. concept inversion)
                 before L2/L3 finishes.

Fixed-Share update on matured second s-1 (strictly causal):
  w_tilde_m  propto  w_{s, m} * exp(-eta * ll_{m, s-1})
  w_{s+1, m}  =  (1 - alpha) * w_tilde_m + alpha / M

This delayed, tempered implementation makes no instantaneous rollback or regret guarantee.
"""
from __future__ import annotations

import math
from pathlib import Path

import lightgbm as lgb
import numpy as np

from triage.adapt import Champion, check_labels, check_probabilities, softmax
from triage.data import available, load_features, time_split, xy
from triage.models import EPS, make_model, row_log_loss

HEAD_NAMES = ("calm", "stressed", "adapted", "defensive")
STRESSED_MODEL_DIR = Path("results/models/v4")


def _softmax3_one(z0: float, z1: float, z2: float) -> tuple[float, float, float]:
    m = z0 if z0 >= z1 else z1
    if z2 > m:
        m = z2
    e0 = math.exp(z0 - m)
    e1 = math.exp(z1 - m)
    e2 = math.exp(z2 - m)
    inv = 1.0 / (e0 + e1 + e2)
    return e0 * inv, e1 * inv, e2 * inv


def _clip_norm(P: np.ndarray) -> np.ndarray:
    P = np.clip(P, EPS, 1.0)
    return P / P.sum(axis=1, keepdims=True)


class DefensivePriorHead:
    """Zero-cost causal EWMA empirical class prior, Laplace-smoothed toward uniform 1/3.

    Never sees future labels: predicts using state from matured seconds <= s-1, then
    updates once second s-1's 1-second-ahead labels mature.
    """

    def __init__(self, init_prior=None, halflife_s: float = 60.0, uniform_mix: float = 0.05):
        p0 = np.asarray(init_prior if init_prior is not None else [1 / 3] * 3, dtype=np.float64)
        if p0.shape != (3,) or not np.isfinite(p0).all() or (p0 < 0).any() or p0.sum() <= 0:
            raise ValueError("invalid defensive prior")
        p0 = np.clip(p0, 1e-4, 1.0)
        p0 /= p0.sum()
        self.ewma = p0.copy()
        self.decay = 0.5 ** (1.0 / max(halflife_s, 1.0))
        self.uniform_mix = float(uniform_mix)

    @property
    def current_prior(self) -> np.ndarray:
        p = (1.0 - self.uniform_mix) * self.ewma + self.uniform_mix * (1.0 / 3.0)
        return p / p.sum()

    def proba(self, n_rows: int) -> np.ndarray:
        return np.tile(self.current_prior, (n_rows, 1))

    def update(self, y_matured: np.ndarray) -> None:
        if len(y_matured) == 0:
            return
        check_labels(y_matured)
        freq = np.bincount(y_matured.astype(int), minlength=3) / float(len(y_matured))
        self.ewma = self.decay * self.ewma + (1.0 - self.decay) * freq


class FixedShareBank:
    """Causal Fixed-Share Online Hedge over the 4-head regime bank."""

    def __init__(self, calm: Champion, stressed: Champion | None = None,
                 eta: float = 0.4, alpha: float = 0.01,
                 def_halflife_s: float = 60.0, def_uniform_mix: float = 0.05,
                 include_adapted: bool = True):
        # Permanent frozen copy of the initial calm anchor (booster + initial calibration)
        self.calm = Champion(
            calm.booster, T=calm.T, model_no=calm.model_no, cal_no=calm.cal_no,
            train_prior=calm.train_prior.copy(),
            bias=None if calm.bias is None else calm.bias.copy(),
        )
        self.stressed = stressed
        self.adapted = calm
        self.include_adapted = include_adapted
        self.defensive = DefensivePriorHead(
            init_prior=calm.train_prior, halflife_s=def_halflife_s, uniform_mix=def_uniform_mix,
        )
        self.eta = float(eta)
        self.alpha = float(alpha)
        if not (0 <= self.alpha <= 1 and math.isfinite(self.eta) and self.eta >= 0):
            raise ValueError("invalid learning or sharing rate")

        self.active_names: list[str] = ["calm"]
        if stressed is not None:
            self.active_names.append("stressed")
        if include_adapted:
            self.active_names.append("adapted")
        self.active_names.append("defensive")
        m = len(self.active_names)
        self.weights = np.full(m, 1.0 / m, dtype=np.float64)
        self._last_head_P: dict[str, np.ndarray] | None = None
        self._one_buf = np.empty((1, 3), dtype=np.float64)

    def set_adapted(self, champ: Champion) -> None:
        """Update the active TRIAGE adapted head after an L1+/L2/L3 promotion."""
        self.adapted = champ

    def weight_dict(self) -> dict[str, float]:
        out = {name: 0.0 for name in HEAD_NAMES}
        for name, w in zip(self.active_names, self.weights):
            out[name] = float(w)
        return out

    @property
    def defensive_weight(self) -> float:
        idx = self.active_names.index("defensive")
        return float(self.weights[idx])

    def predict_one(self, x_row: np.ndarray) -> np.ndarray:
        """Zero-allocation single-tick (1x20) ensemble inference for the 100 ms hot path.
        Mathematically identical to `predict(x_row)[0]` without dict/tile/2D-softmax overhead."""
        w = self.weights
        idx = 0
        # Calm + Adapted (shared-booster fast path when boosters are identical)
        if self.adapted.booster is self.calm.booster:
            z = self.calm.raw(x_row)[0]
            z0, z1, z2 = float(z[0]), float(z[1]), float(z[2])
            inv_tc = 1.0 / self.calm.T
            cb = self.calm.bias
            if cb is not None:
                c0, c1, c2 = _softmax3_one(z0 * inv_tc + float(cb[0]), z1 * inv_tc + float(cb[1]), z2 * inv_tc + float(cb[2]))
            else:
                c0, c1, c2 = _softmax3_one(z0 * inv_tc, z1 * inv_tc, z2 * inv_tc)
            if self.include_adapted:
                inv_ta = 1.0 / self.adapted.T
                ab = self.adapted.bias
                if ab is not None:
                    a0, a1, a2 = _softmax3_one(z0 * inv_ta + float(ab[0]), z1 * inv_ta + float(ab[1]), z2 * inv_ta + float(ab[2]))
                else:
                    a0, a1, a2 = _softmax3_one(z0 * inv_ta, z1 * inv_ta, z2 * inv_ta)
        else:
            zc = self.calm.raw(x_row)[0]
            inv_tc = 1.0 / self.calm.T
            cb = self.calm.bias
            if cb is not None:
                c0, c1, c2 = _softmax3_one(float(zc[0]) * inv_tc + float(cb[0]), float(zc[1]) * inv_tc + float(cb[1]), float(zc[2]) * inv_tc + float(cb[2]))
            else:
                c0, c1, c2 = _softmax3_one(float(zc[0]) * inv_tc, float(zc[1]) * inv_tc, float(zc[2]) * inv_tc)
            if self.include_adapted:
                za = self.adapted.raw(x_row)[0]
                inv_ta = 1.0 / self.adapted.T
                ab = self.adapted.bias
                if ab is not None:
                    a0, a1, a2 = _softmax3_one(float(za[0]) * inv_ta + float(ab[0]), float(za[1]) * inv_ta + float(ab[1]), float(za[2]) * inv_ta + float(ab[2]))
                else:
                    a0, a1, a2 = _softmax3_one(float(za[0]) * inv_ta, float(za[1]) * inv_ta, float(za[2]) * inv_ta)

        wc = float(w[idx])
        idx += 1
        p0, p1, p2 = wc * c0, wc * c1, wc * c2

        if self.stressed is not None:
            zs = self.stressed.raw(x_row)[0]
            inv_ts = 1.0 / self.stressed.T
            sb = self.stressed.bias
            if sb is not None:
                s0, s1, s2 = _softmax3_one(float(zs[0]) * inv_ts + float(sb[0]), float(zs[1]) * inv_ts + float(sb[1]), float(zs[2]) * inv_ts + float(sb[2]))
            else:
                s0, s1, s2 = _softmax3_one(float(zs[0]) * inv_ts, float(zs[1]) * inv_ts, float(zs[2]) * inv_ts)
            ws = float(w[idx])
            idx += 1
            p0 += ws * s0
            p1 += ws * s1
            p2 += ws * s2

        if self.include_adapted:
            wa = float(w[idx])
            idx += 1
            p0 += wa * a0
            p1 += wa * a1
            p2 += wa * a2

        wd = float(w[idx])
        dp = self.defensive.current_prior
        p0 += wd * float(dp[0])
        p1 += wd * float(dp[1])
        p2 += wd * float(dp[2])

        if not math.isfinite(p0 + p1 + p2):
            raise ValueError("non-finite head prediction")
        if p0 < EPS:
            p0 = EPS
        if p1 < EPS:
            p1 = EPS
        if p2 < EPS:
            p2 = EPS
        inv_s = 1.0 / (p0 + p1 + p2)
        out = self._one_buf
        out[0, 0] = p0 * inv_s
        out[0, 1] = p1 * inv_s
        out[0, 2] = p2 * inv_s
        return out

    def predict(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute ensemble probability plus adapted head's (raw, calibrated) probabilities.

        Exploits shared-booster caching: when `adapted.booster is calm.booster` (before any
        L2/L3 tree change), only ONE LightGBM forward pass is needed for calm + adapted!
        Returns: (P_ens, P_adapted_raw, P_adapted_cal)
        """
        n = len(X)
        # Fast-path optimization: avoid redundant LightGBM calls when boosters are identical
        if self.adapted.booster is self.calm.booster:
            z_calm = self.calm.raw(X)
            p_ad_raw = softmax(z_calm)
            zc_calm = z_calm / self.calm.T
            if self.calm.bias is not None:
                zc_calm = zc_calm + self.calm.bias[None, :]
            p_calm = softmax(zc_calm)
            zc_ad = z_calm / self.adapted.T
            if self.adapted.bias is not None:
                zc_ad = zc_ad + self.adapted.bias[None, :]
            p_ad_cal = softmax(zc_ad)
        else:
            p_calm = self.calm.proba(X)
            p_ad_raw, p_ad_cal = self.adapted.raw_and_proba(X)

        head_P: dict[str, np.ndarray] = {
            "calm": p_calm,
            "defensive": self.defensive.proba(n),
        }
        if self.include_adapted:
            head_P["adapted"] = p_ad_cal
        if self.stressed is not None:
            head_P["stressed"] = self.stressed.proba(X)

        P_ens = np.zeros((n, 3), dtype=np.float64)
        for name, w in zip(self.active_names, self.weights):
            check_probabilities(head_P[name], n)
            P_ens += w * head_P[name]
        P_ens = _clip_norm(P_ens)
        self._last_head_P = head_P
        return P_ens, p_ad_raw, p_ad_cal

    def update(self, y_matured: np.ndarray, prev_head_P: dict[str, np.ndarray] | None = None) -> np.ndarray:
        """Causal Fixed-Share Hedge update from the previous second's matured labels."""
        hp = prev_head_P if prev_head_P is not None else self._last_head_P
        if hp is None or len(y_matured) == 0:
            return self.weights.copy()

        check_labels(y_matured)
        for name in self.active_names:
            check_probabilities(hp[name], len(y_matured))
        y_int = y_matured.astype(int)
        losses = np.array([float(row_log_loss(y_int, hp[name]).mean()) for name in self.active_names],
                          dtype=np.float64)
        # Stable log-space exponential weights update
        log_w = np.log(np.maximum(self.weights, 1e-15)) - self.eta * losses
        if not np.isfinite(log_w).all():
            raise ValueError("invalid weight update")
        log_w -= log_w.max()
        w_tilde = np.exp(log_w)
        w_tilde /= w_tilde.sum()

        # Fixed share puts a positive floor under every weight when alpha > 0.
        m = len(self.active_names)
        self.weights = (1.0 - self.alpha) * w_tilde + (self.alpha / m)
        self.weights /= self.weights.sum()

        # Update causal defensive prior strictly AFTER scoring its previous prediction
        self.defensive.update(y_int)
        return self.weights.copy()


def select_stressed_days(target_day: str, cfg: dict, source: str = "tardis",
                         max_days: int = 2, exclude_days: set[str] | None = None) -> list[str]:
    """Select the highest-volatility historical days strictly earlier than `target_day`.

    Uses ONLY the training block (first 60%) of strictly earlier days to rank volatility
    (non-flat label share). Never uses target_day, future days, or excluded days.
    """
    excl = set(exclude_days or ())
    cands = [d for d in available(source) if d < target_day and d not in excl]
    if not cands:
        return []
    scored = []
    sp = cfg["split"]
    for d in cands:
        df = load_features(source, d)
        tr, _, _ = time_split(df, tuple(sp["fracs"]), sp["purge_ms"])
        nonflat = float((tr["y"].to_numpy() != 1).mean())
        scored.append((nonflat, d))
    scored.sort(reverse=True)
    chosen = sorted([d for _, d in scored[:max_days]])
    for d in chosen:
        assert d < target_day, f"Temporal leakage guard violated: {d} >= {target_day}"
    return chosen


def ensure_stressed_head(target_day: str, cfg: dict, train_days: list[str] | None = None,
                         source: str = "tardis", exclude_days: set[str] | None = None,
                         cache_dir: Path = STRESSED_MODEL_DIR) -> tuple[Champion | None, list[str]]:
    """Load or train a stressed-regime LightGBM head strictly on days < `target_day`.

    Hard temporal leakage assertion: raises ValueError if ANY training day >= target_day.
    Returns (Champion, train_days) or (None, []) if no earlier day exists.
    """
    if train_days is None:
        train_days = select_stressed_days(target_day, cfg, source=source, exclude_days=exclude_days)
    train_days = sorted(train_days)
    for d in train_days:
        if not (d < target_day):
            raise ValueError(
                f"Temporal leakage guard: stressed training day '{d}' must be strictly earlier than target_day '{target_day}'"
            )
    if not train_days:
        return None, []

    tag = "_".join(train_days)
    cache_dir.mkdir(parents=True, exist_ok=True)
    mp = cache_dir / f"lgbm_stressed_{source}_{tag}.txt"
    prior_path = cache_dir / f"lgbm_stressed_{source}_{tag}_prior.npy"

    if mp.exists() and prior_path.exists():
        b = lgb.Booster(model_file=str(mp))
        prior = np.load(prior_path)
        return Champion(b, 1.0, model_no=0, cal_no=0, train_prior=prior), train_days

    sp = cfg["split"]
    Xtrs, ytrs, Xvas, yvas = [], [], [], []
    for d in train_days:
        df = load_features(source, d)
        tr, va, _ = time_split(df, tuple(sp["fracs"]), sp["purge_ms"])
        Xtr, ytr = xy(tr, sp["train_stride"])
        Xva, yva = xy(va, sp["train_stride"])
        Xtrs.append(Xtr)
        ytrs.append(ytr)
        Xvas.append(Xva)
        yvas.append(yva)

    Xtr_all, ytr_all = np.vstack(Xtrs), np.concatenate(ytrs)
    Xva_all, yva_all = np.vstack(Xvas), np.concatenate(yvas)
    m = make_model("lgbm", cfg).fit(Xtr_all, ytr_all, Xva_all, yva_all)
    m.booster.save_model(str(mp))
    prior = np.bincount(ytr_all, minlength=3) / len(ytr_all)
    np.save(prior_path, prior)
    return Champion(m.booster, 1.0, model_no=0, cal_no=0, train_prior=prior), train_days

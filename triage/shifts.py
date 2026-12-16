"""Synthetic shift episodes with known start time t0, built from Tardis days.

Every stream = 20 min warm-up + 40 min pre-shift + 60 min post-shift (100 ms rows), taken
from the TEST block of the day the champion was trained on (never seen in training).

  covariate_splice  pre: day A; post: day B's test block (a different, busier regime).
                    Inputs and the input->price link both change.
  concept_invert    same inputs; after t0 up and down are swapped (learnable concept shift).
  prior_shift       same inputs; after t0 the flat band is 3x wider (class mix changes).
  concept_shuffle   same inputs; after t0 labels are shuffled in 1-min blocks
                    (unlearnable: no fix can help, so the gate should refuse candidates).

The "oracle" for each episode is the proposal's reference: a model trained on held-out
post-shift data (another part of the data with the same shift applied), never on the stream.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import lightgbm as lgb
import numpy as np

from triage.data import load_features, time_split, xy
from triage.features import FEATURES
from triage.models import PriorModel, make_model

if TYPE_CHECKING:  # type hints only: the live demo must start without pandas
    import pandas as pd

WARM_S, PRE_S, POST_S = 1200, 2400, 3600


@dataclass
class Episode:
    name: str
    X: np.ndarray
    y: np.ndarray
    t0_s: int
    warm_s: int
    oracle_P: np.ndarray
    champion_day: str
    note: str
    mid: np.ndarray | None = None


def _blocks(day: str, cfg: dict, source: str = "tardis"):
    df = load_features(source, day)
    return time_split(df, tuple(cfg["split"]["fracs"]), cfg["split"]["purge_ms"])


def _relabel(df: pd.DataFrame, kind: str, cfg: dict, seed: int) -> np.ndarray:
    y = df["y"].to_numpy().astype(int)
    if kind == "concept_invert":
        return 2 - y
    if kind == "prior_shift":
        band = 3 * cfg["labels"]["k"] * df["vol_5m"].to_numpy()
        fwd = df["fwd_bps"].to_numpy()
        return np.where(fwd > band, 2, np.where(fwd < -band, 0, 1))
    if kind == "concept_shuffle":
        rng = np.random.default_rng(seed)
        nb = len(y) // 600
        order = rng.permutation(nb)
        yb = y[: nb * 600].reshape(nb, 600)[order].ravel()
        return np.r_[yb, y[nb * 600:]]
    raise ValueError(kind)


def _train_oracle(X, y, cfg):
    n = len(y)
    m = make_model("lgbm", cfg)
    cut = int(n * 0.8)
    m.fit(X[:cut], y[:cut], X[cut:], y[cut:])
    return m


def build(kind: str, day_a: str, cfg: dict, day_b: str | None = None) -> Episode:
    seed = cfg["seed"]
    tr_a, va_a, te_a = _blocks(day_a, cfg)
    pre = te_a.iloc[: (WARM_S + PRE_S) * 10]
    if kind == "covariate_splice":
        tr_b, va_b, te_b = _blocks(day_b, cfg)
        post = te_b.iloc[: POST_S * 10]
        y_post = post["y"].to_numpy().astype(int)
        oracle = lgb.Booster(model_file=f"results/models/lgbm_{day_b}.txt")  # trained on B's train block
        Xs = np.vstack([pre[FEATURES].to_numpy(), post[FEATURES].to_numpy()])
        ys = np.r_[pre["y"].to_numpy().astype(int), y_post]
        n_pre = len(pre)
        P_or = np.vstack([lgb.Booster(model_file=f"results/models/lgbm_{day_a}.txt").predict(Xs[:n_pre]),
                          oracle.predict(Xs[n_pre:])])
        mid = np.r_[pre["mid"].to_numpy(), post["mid"].to_numpy()]
        note = f"{day_a} test block, then {day_b} test block"
    else:
        post = te_a.iloc[(WARM_S + PRE_S) * 10: (WARM_S + PRE_S + POST_S) * 10]
        Xs = np.vstack([pre[FEATURES].to_numpy(), post[FEATURES].to_numpy()])
        y_post = _relabel(post, kind, cfg, seed)
        ys = np.r_[pre["y"].to_numpy().astype(int), y_post]
        # oracle: same transformation applied to the TRAIN block, model trained on that
        Xtr, _ = xy(tr_a, cfg["split"]["train_stride"])
        ytr = _relabel(tr_a.iloc[:: cfg["split"]["train_stride"]], kind, cfg, seed + 1)
        if kind == "concept_shuffle":
            orc = PriorModel().fit(Xtr, ytr)          # nothing learnable beyond the class mix
        else:
            orc = _train_oracle(Xtr, ytr, cfg)
        champ = lgb.Booster(model_file=f"results/models/lgbm_{day_a}.txt")
        n_pre = len(pre)
        P_or = np.vstack([champ.predict(Xs[:n_pre]), orc.predict_proba(Xs[n_pre:])])
        mid = np.r_[pre["mid"].to_numpy(), post["mid"].to_numpy()]
        note = f"{day_a} test block; labels after t0: {kind}"
    return Episode(kind, Xs, ys, (WARM_S + PRE_S), WARM_S, P_or, day_a, note, mid)


def calibrate(day: str, booster: lgb.Booster, cfg: dict, source: str = "tardis"):
    """KS thresholds from the champion's training block, tau from its validation block."""
    tr, va, _ = _blocks(day, cfg, source)
    return calibrate_arrays(*xy(tr), *xy(va), booster, cfg)


def calibrate_arrays(Xtr, ytr, Xv, yv, booster: lgb.Booster, cfg: dict):
    """Core of `calibrate` on plain arrays (shared with the live demo)."""
    from triage.checks import KSMonitor, SurpriseMonitor
    from triage.models import row_entropy, row_log_loss
    a = cfg["adapt"]
    ks = KSMonitor(len(FEATURES), a["ks"]["ref_s"], a["ks"]["recent_s"], a["ks"]["min_features"],
                   a["ks"]["consecutive"], a["ks"]["quantile"])
    thr = ks.calibrate(Xtr[::10])
    Pv = booster.predict(Xv)
    ll = row_log_loss(yv, Pv)
    w, eff = a["surprise"]["window_s"] * 10, a["surprise"]["effect"]
    tau_s = SurpriseMonitor.calibrate_baseline(ll - row_entropy(Pv), w) + eff
    tau_raw = SurpriseMonitor.calibrate_baseline(ll, w) + eff
    prior = np.bincount(ytr, minlength=3) / len(ytr)
    return thr, tau_s, tau_raw, prior, ks.calib_windows


def calibrate_prior_tau(day: str, booster: lgb.Booster, cfg: dict, source: str = "tardis") -> float:
    """Calibrate PriorMonitor TV threshold on the champion's validation block."""
    from triage.checks import PriorMonitor
    _, va, _ = _blocks(day, cfg, source)
    Xv, yv = xy(va)
    Pv = booster.predict(Xv)
    w = cfg["adapt"]["surprise"]["window_s"] * 10
    return PriorMonitor.calibrate_threshold(Pv, yv, window_rows=w)


def calibrate_v4(day: str, booster: lgb.Booster, cfg: dict, source: str = "tardis",
                 min_families: int = 2) -> dict:
    """Calibrate v4 monitors strictly on the champion's train/validation blocks (zero test leakage):
      * tau_down: downward surprise threshold (baseline - effect) for lower-entropy 'flat' shifts
      * val_skill: median validation rolling skill H(pi_w) - NLL_w for SkillMonitor
      * ks_ref: ChampionRefKSMonitor reference (from train) and family thresholds (from val)
    """
    tr, va, _ = _blocks(day, cfg, source)
    return calibrate_v4_arrays(xy(tr)[0], *xy(va), booster, cfg, min_families)


def calibrate_v4_arrays(Xtr, Xv, yv, booster: lgb.Booster, cfg: dict, min_families: int = 2) -> dict:
    """Core of `calibrate_v4` on plain arrays (shared with the live demo)."""
    from triage.checks import ChampionRefKSMonitor, SkillMonitor, SurpriseMonitor
    from triage.models import row_entropy, row_log_loss
    a = cfg["adapt"]
    tr_sec, va_sec = Xtr[::10], Xv[::10]
    ks_ref = ChampionRefKSMonitor(
        len(FEATURES), recent_s=a["ks"]["recent_s"], min_families=min_families,
        consecutive=a["ks"]["consecutive"], quantile=0.95,
    )
    ks_ref.calibrate(tr_sec, va_sec)
    Pv = booster.predict(Xv)
    ll = row_log_loss(yv, Pv)
    w, eff = a["surprise"]["window_s"] * 10, a["surprise"]["effect"]
    base_s = SurpriseMonitor.calibrate_baseline(ll - row_entropy(Pv), w)
    val_skill = SkillMonitor.calibrate_val_skill(Pv, yv, w)
    return {
        "tau_down": float(min(base_s - eff, -eff)),
        "val_skill": float(val_skill),
        "ks_ref": {
            "ref_sorted": ks_ref.ref_sorted,
            "feat_scales": ks_ref.feat_scales,
            "thresholds": ks_ref.thresholds,
            "family_thresholds": ks_ref.family_thresholds,
            "calib_windows": ks_ref.calib_windows,
            "min_families": min_families,
        },
    }

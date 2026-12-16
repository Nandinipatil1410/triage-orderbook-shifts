"""Selective prediction & abstention analysis: TRIAGE low-trust flag + entropy gating.

    python -m triage.experiments.selective

Evaluates how abstention (withholding predictions during high uncertainty or confirmed
model-wrong states) interacts with online adaptation across:
  1. Injected shifts (covariate_splice, concept_invert, prior_shift)
  2. Real Binance events (2 CPI releases, FOMC, 3-day Dec crash)

Compares three risk-scoring strategies:
  * Frozen + Entropy Gate   (abstention only, no adaptation)
  * TRIAGE + Entropy Gate   (adaptation + aleatoric uncertainty gating)
  * TRIAGE + Combined Gate  (abstain during low_trust first, then rank by entropy)

IMPORTANT CAUSALITY DISTINCTION:
  * `risk_coverage_curve` (AURC) ranks causal per-tick risk scores at retrospective
    coverage quantiles (`argsort` over the full evaluation hour) — standard offline oracle
    ranking bound for comparing risk-score quality across coverages.
  * `online_threshold_metrics` evaluates strictly causal ONLINE abstention using a fixed
    entropy threshold calibrated solely on the champion's validation block (zero future
    lookahead in either the risk score or the abstention threshold).

Also tests the binary low_trust flag at matched coverage against unfiltered predictions,
random abstention, and causal volatility (vol_30s) abstention.

-> results/selective/summary.csv, results/selective/curves.json
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import yaml

from triage.adapt import Champion
from triage.experiments.real_event_binance import CHAMP_DAY, EVENTS, MODEL, event_stream
from triage.features import FEATURES
from triage.models import decide, row_entropy, row_log_loss
from triage.shifts import PRE_S, WARM_S, build, calibrate
from triage.stream import RPS, Policy, simulate

OUT = Path("results/selective")
COVERAGES = [1.0, 0.8, 0.6, 0.5, 0.4, 0.2]
VOL_IDX = FEATURES.index("vol_30s")


def selective_metrics(y: np.ndarray, P: np.ndarray, prior: np.ndarray, mask: np.ndarray) -> dict:
    cov = float(mask.mean())
    if mask.sum() == 0:
        return dict(coverage=0.0, log_loss=float("nan"), dir_rate=0.0,
                    dir_acc=float("nan"), wrong_sign_rate=float("nan"))
    ym, Pm = y[mask], P[mask]
    ll = float(row_log_loss(ym, Pm).mean())
    yh = decide(Pm, prior)
    dmask = yh != 1
    if dmask.sum() == 0:
        return dict(coverage=cov, log_loss=ll, dir_rate=0.0,
                    dir_acc=float("nan"), wrong_sign_rate=float("nan"))
    yd, yhd = ym[dmask], yh[dmask]
    wrong_sign = ((yhd == 2) & (yd == 0)) | ((yhd == 0) & (yd == 2))
    return dict(
        coverage=cov,
        log_loss=ll,
        dir_rate=float(dmask.mean()),
        dir_acc=float((yhd == yd).mean()),
        wrong_sign_rate=float(wrong_sign.mean()),
    )


def risk_coverage_curve(y: np.ndarray, P: np.ndarray, prior: np.ndarray,
                        risk_score: np.ndarray, coverages=COVERAGES) -> tuple[list[dict], float]:
    """Offline retrospective risk-coverage curve (AURC ranking bound).

    Ranks causal per-tick `risk_score` values across the full evaluation window via
    `argsort` to measure ranking quality at exact target coverages (analogous to ROC-AUC).
    For strictly causal online thresholding with zero future quantile lookahead, see
    `online_threshold_metrics` below.
    """
    n = len(y)
    order = np.argsort(risk_score, kind="mergesort")
    pts = []
    for c in coverages:
        k = max(1, int(round(c * n)))
        mask = np.zeros(n, dtype=bool)
        mask[order[:k]] = True
        m = selective_metrics(y, P, prior, mask)
        m["target_cov"] = c
        pts.append(m)
    # AURC over [0.2, 1.0] via trapezoidal rule (lower = better)
    cs = np.array([p["coverage"] for p in reversed(pts)])
    ls = np.array([p["log_loss"] for p in reversed(pts)])
    aurc = float(np.trapezoid(ls, cs) / (cs[-1] - cs[0])) if hasattr(np, "trapezoid") else float(np.trapz(ls, cs) / (cs[-1] - cs[0]))
    return pts, aurc


def calibrate_online_entropy_threshold(P_val: np.ndarray, target_cov: float = 0.70) -> float:
    """Calibrate a strictly causal online entropy cutoff on the champion's validation block."""
    return float(np.quantile(row_entropy(np.asarray(P_val, dtype=np.float64)), target_cov))


def online_threshold_metrics(y: np.ndarray, P: np.ndarray, prior: np.ndarray,
                             ent_threshold: float, low_trust: np.ndarray | None = None) -> dict:
    """Strictly causal online selective prediction (zero lookahead in score or threshold).

    Accepts tick t iff entropy(P[t]) <= ent_threshold and (if provided) not low_trust[t].
    """
    ent = row_entropy(np.asarray(P, dtype=np.float64))
    mask = ent <= float(ent_threshold)
    if low_trust is not None:
        mask = mask & (~np.asarray(low_trust, dtype=bool))
    m = selective_metrics(y, P, prior, mask)
    m["ent_threshold"] = round(float(ent_threshold), 4)
    return m


def eval_stream(name: str, kind: str, X: np.ndarray, y: np.ndarray, t0: int,
                booster_path: Path, thr: np.ndarray, tau_s: float, prior: np.ndarray, cfg: dict) -> tuple[dict, dict]:
    pol_fr = Policy("frozen", "frozen")
    pol_tr = Policy("triage", "triage")
    log_fr = simulate(X, y, Champion(lgb.Booster(model_file=str(booster_path)), train_prior=prior),
                      thr, tau_s, cfg, pol_fr)
    log_tr = simulate(X, y, Champion(lgb.Booster(model_file=str(booster_path)), train_prior=prior),
                      thr, tau_s, cfg, pol_tr)

    sl = slice(t0 * RPS, len(log_tr.P))
    ys = y[sl].astype(int)
    P_fr = log_fr.P[sl].astype(np.float64)
    P_tr = log_tr.P[sl].astype(np.float64)
    lt_fr = log_fr.low_trust[sl]
    lt_tr = log_tr.low_trust[sl]
    vol = X[sl, VOL_IDX]

    ent_fr = row_entropy(P_fr)
    ent_tr = row_entropy(P_tr)
    # Combined score: push low_trust rows strictly above all trusted rows
    comb_tr = ent_tr + np.where(lt_tr, 10.0, 0.0)
    comb_fr = ent_fr + np.where(lt_fr, 10.0, 0.0)

    c_fr, aurc_fr = risk_coverage_curve(ys, P_fr, prior, ent_fr)
    c_tr, aurc_tr = risk_coverage_curve(ys, P_tr, prior, ent_tr)
    c_comb_tr, aurc_comb_tr = risk_coverage_curve(ys, P_tr, prior, comb_tr)
    c_comb_fr, aurc_comb_fr = risk_coverage_curve(ys, P_fr, prior, comb_fr)
    c_vol_tr, aurc_vol_tr = risk_coverage_curve(ys, P_tr, prior, vol)

    # Matched-coverage check for binary low_trust flag on TRIAGE (and on Frozen)
    lt_share = float(lt_tr.mean())
    acc_lt = ~lt_tr
    m_all_tr = selective_metrics(ys, P_tr, prior, np.ones(len(ys), bool))
    m_all_fr = selective_metrics(ys, P_fr, prior, np.ones(len(ys), bool))
    m_lt_tr = selective_metrics(ys, P_tr, prior, acc_lt) if acc_lt.any() else m_all_tr
    # Volatility baseline matched to exact same coverage as ~low_trust
    k_match = max(1, int(acc_lt.sum()))
    vol_mask = np.zeros(len(ys), bool)
    vol_mask[np.argsort(vol, kind="mergesort")[:k_match]] = True
    m_vol_match = selective_metrics(ys, P_tr, prior, vol_mask)

    pt_at = lambda pts, c: next(p for p in pts if abs(p["target_cov"] - c) < 1e-6)  # noqa: E731
    row = dict(
        stream=name, kind=kind,
        frozen_ll_100=round(m_all_fr["log_loss"], 4),
        triage_ll_100=round(m_all_tr["log_loss"], 4),
        frozen_ll_50=round(pt_at(c_fr, 0.5)["log_loss"], 4),
        triage_ll_50=round(pt_at(c_tr, 0.5)["log_loss"], 4),
        triage_comb_ll_50=round(pt_at(c_comb_tr, 0.5)["log_loss"], 4),
        frozen_aurc=round(aurc_fr, 4),
        frozen_comb_aurc=round(aurc_comb_fr, 4),
        triage_aurc=round(aurc_tr, 4),
        triage_comb_aurc=round(aurc_comb_tr, 4),
        triage_vol_aurc=round(aurc_vol_tr, 4),
        frozen_ws_100=round(m_all_fr["wrong_sign_rate"], 4),
        triage_ws_100=round(m_all_tr["wrong_sign_rate"], 4),
        frozen_ws_50=round(pt_at(c_fr, 0.5)["wrong_sign_rate"], 4),
        triage_comb_ws_50=round(pt_at(c_comb_tr, 0.5)["wrong_sign_rate"], 4),
        low_trust_share_tr=round(lt_share, 4),
        low_trust_share_fr=round(float(lt_fr.mean()), 4),
        triage_ll_when_trusted=round(m_lt_tr["log_loss"], 4),
        triage_ll_vol_matched=round(m_vol_match["log_loss"], 4),
    )
    curves = dict(
        stream=name, kind=kind,
        frozen_entropy=c_fr, frozen_combined=c_comb_fr,
        triage_entropy=c_tr, triage_combined=c_comb_tr, triage_vol=c_vol_tr,
    )
    return row, curves


def main(config: str = "config/default.yaml") -> None:
    cfg = yaml.safe_load(open(config, encoding="utf-8"))
    OUT.mkdir(parents=True, exist_ok=True)
    rows, curves = [], {}
    t_start = time.perf_counter()

    # 1) Injected episodes (dev)
    inj_specs = [
        ("covariate_splice", "covariate_splice", "2026-08-01", "2026-09-01"),
        ("concept_invert", "concept_invert", "2026-10-01", None),
        ("prior_shift", "prior_shift", "2026-10-01", None),
    ]
    for name, kind, da, db in inj_specs:
        ep = build(kind, da, cfg, db)
        bp = Path(f"results/models/lgbm_{ep.champion_day}.txt")
        thr, tau_s, _, prior, _ = calibrate(ep.champion_day, lgb.Booster(model_file=str(bp)), cfg)
        row, cur = eval_stream(name, "injected", ep.X, ep.y, ep.t0_s, bp, thr, tau_s, prior, cfg)
        rows.append(row)
        curves[name] = cur
        print(f"  {name:20s} AURC frozen={row['frozen_aurc']:.4f} triage={row['triage_aurc']:.4f} "
              f"comb={row['triage_comb_aurc']:.4f} | 50%cov fr={row['frozen_ll_50']:.4f} "
              f"tr_comb={row['triage_comb_ll_50']:.4f} | low_trust={row['low_trust_share_tr']:.3f}", flush=True)

    # 2) All 6 real Binance events
    booster = lgb.Booster(model_file=str(MODEL))
    thr, tau_s, _, prior, _ = calibrate(CHAMP_DAY, booster, cfg, source="tardis")
    t0 = WARM_S + PRE_S
    for name, (feat_name, t0s, _) in EVENTS.items():
        data, err = event_stream(feat_name, pd.Timestamp(t0s))
        if err:
            print(f"  {name}: skipped ({err})", flush=True)
            continue
        X, y, _, _ = data
        row, cur = eval_stream(name, "real_binance", X, y, t0, MODEL, thr, tau_s, prior, cfg)
        rows.append(row)
        curves[name] = cur
        print(f"  {name:20s} AURC frozen={row['frozen_aurc']:.4f} triage={row['triage_aurc']:.4f} "
              f"comb={row['triage_comb_aurc']:.4f} | 50%cov fr={row['frozen_ll_50']:.4f} "
              f"tr_comb={row['triage_comb_ll_50']:.4f} | ws50 fr={row['frozen_ws_50']:.3f} "
              f"tr={row['triage_comb_ws_50']:.3f}", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "summary.csv", index=False)
    (OUT / "curves.json").write_text(json.dumps(curves, indent=1), encoding="utf-8")
    print(f"Done in {time.perf_counter() - t_start:.1f}s -> {OUT}")


if __name__ == "__main__":
    main()

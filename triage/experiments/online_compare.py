"""Compare pure-Python streaming/online baselines (OnlineSGDADWIN, AdaptiveForestADWIN)
against frozen, scheduled retraining, and TRIAGE on:
  1. Development injected episodes (covariate_splice, concept_invert, prior_shift)
  2. All 6 real Binance events (2 CPI, FOMC, 3-day Dec crash)

    python -m triage.experiments.online_compare

Replaces the planned river ARF baseline after Windows Smart App Control blocked river's
compiled .pyd binary (uses our own verified plain-Python triage/adwin.py).

-> results/online_baselines/summary.csv, summary.json
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import yaml

from triage.data import block_bootstrap_ci, load_features, time_split, xy
from triage.experiments.real_event_binance import CHAMP_DAY, EVENTS, MODEL, event_stream
from triage.models import row_log_loss
from triage.online_baselines import AdaptiveForestADWIN, OnlineSGDADWIN
from triage.shifts import PRE_S, WARM_S, build
from triage.stream import RPS

OUT = Path("results/online_baselines")


def _warm_data(day: str, cfg: dict):
    df = load_features("tardis", day)
    tr, _, _ = time_split(df, tuple(cfg["split"]["fracs"]), cfg["split"]["purge_ms"])
    return xy(tr, cfg["split"]["train_stride"])


def run_online_on(name: str, kind: str, X: np.ndarray, y: np.ndarray, t0: int,
                  ref_P: np.ndarray, ref_label: str, Xtr: np.ndarray, ytr: np.ndarray,
                  cfg: dict) -> list[dict]:
    seed = cfg["seed"]
    rows = []
    ll_ref = row_log_loss(y[: (len(y) // RPS) * RPS], ref_P[: (len(y) // RPS) * RPS])
    for pname, make in (
        ("online_sgd_adwin", lambda: OnlineSGDADWIN(X.shape[1], seed=seed).warm_start(Xtr, ytr)),
        ("adaptive_forest_adwin", lambda: AdaptiveForestADWIN(n_trees=10, seed=seed).warm_start(Xtr, ytr)),
    ):
        t = time.perf_counter()
        model = make()
        out = model.simulate_stream(X, y)
        wall = round(time.perf_counter() - t, 1)
        P = out["P"].astype(np.float64)
        n = len(P)
        ll = row_log_loss(y[:n], P)
        d = ll - ll_ref[:n]
        r = dict(
            stream=name, kind=kind, policy=pname, ref=ref_label,
            ll_pre40=round(float(ll[WARM_S * RPS: t0 * RPS].mean()), 4),
            ll_post10=round(float(ll[t0 * RPS: (t0 + 600) * RPS].mean()), 4),
            ll_post60=round(float(ll[t0 * RPS:].mean()), 4),
            diff_10min=round(float(d[t0 * RPS: (t0 + 600) * RPS].mean()), 4),
            diff_60min=round(float(d[t0 * RPS:].mean()), 4),
            adapt_events=int(out.get("resets", out.get("swaps", 0))),
            sim_seconds=wall,
        )
        m10, lo10, hi10 = block_bootstrap_ci(d[t0 * RPS: (t0 + 600) * RPS], seed=seed)
        m60, lo60, hi60 = block_bootstrap_ci(d[t0 * RPS:], seed=seed)
        r["diff_10min_ci95"] = [round(lo10, 4), round(hi10, 4)]
        r["diff_60min_ci95"] = [round(lo60, 4), round(hi60, 4)]
        rows.append(r)
        print(f"  {name:20s} {pname:22s} 10m={r['diff_10min']:+.4f} "
              f"60m={r['diff_60min']:+.4f} [{lo60:+.4f},{hi60:+.4f}] "
              f"events={r['adapt_events']} ({wall}s)", flush=True)
    return rows


def main(config: str = "config/default.yaml") -> None:
    cfg = yaml.safe_load(open(config, encoding="utf-8"))
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []

    # 1) Injected development episodes (vs oracle, plus vs frozen)
    warm_cache = {}
    for name, kind, da, db in (
        ("covariate_splice", "covariate_splice", "2026-08-01", "2026-09-01"),
        ("concept_invert", "concept_invert", "2026-10-01", None),
        ("prior_shift", "prior_shift", "2026-10-01", None),
    ):
        ep = build(kind, da, cfg, db)
        if da not in warm_cache:
            warm_cache[da] = _warm_data(da, cfg)
        Xtr, ytr = warm_cache[da]
        rows += run_online_on(name, "injected", ep.X, ep.y, ep.t0_s, ep.oracle_P,
                              "oracle", Xtr, ytr, cfg)

    # 2) All 6 real Binance events (vs frozen lgbm_2026-11-01)
    Xtr_nov, ytr_nov = _warm_data(CHAMP_DAY, cfg)
    booster = lgb.Booster(model_file=str(MODEL))
    t0 = WARM_S + PRE_S
    for name, (feat_name, t0s, _) in EVENTS.items():
        data, err = event_stream(feat_name, pd.Timestamp(t0s))
        if err:
            print(f"  {name}: skipped ({err})")
            continue
        X, y, _, _ = data
        P_frozen = booster.predict(X)
        rows += run_online_on(name, "real_binance", X, y, t0, P_frozen,
                              "frozen_lgbm", Xtr_nov, ytr_nov, cfg)

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "summary.csv", index=False)
    (OUT / "summary.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    print(f"Saved {len(rows)} rows -> {OUT}")


if __name__ == "__main__":
    main()

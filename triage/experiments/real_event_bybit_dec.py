"""Second-exchange extra test on Bybit: Dec 9 FOMC (19:00 UTC) and Dec 10 CPI (13:30 UTC).

    python -m triage.bybit all 2026-12-09 2026-12-10 --delete-raw    # data first
    python -m triage.experiments.real_event_bybit_dec

Evaluates BOTH:
  * Bybit champion trained on 2026-11-09 (30-31 days old, matching the Binance champion age)
  * For Dec 10 CPI: also a 1-day-old Bybit champion trained on 2026-12-09 (matching Section 8's
    protocol on Nov 10 CPI) — tests whether champion age explains the Section 8 vs Section 9 gap!

Compares frozen, scheduled, retrain_on_alarm, TRIAGE v2, and TRIAGE v3.

-> results/bybit/dec_events/summary.csv, summary.json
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
from triage.data import block_bootstrap_ci, load_features, time_split, xy
from triage.experiments.injected import evaluate
from triage.features import FEATURES
from triage.models import make_model, row_log_loss
from triage.shifts import POST_S, PRE_S, WARM_S, Episode, calibrate, calibrate_prior_tau
from triage.stream import RPS, Policy, simulate

OUT = Path("results/bybit/dec_events")
POLICIES_DEC = {
    "frozen": Policy("frozen", "frozen"),
    "scheduled": Policy("scheduled", "scheduled"),
    "retrain_on_alarm": Policy("retrain_on_alarm", "retrain_on_alarm"),
    "triage_v2": Policy("triage_v2", "triage"),
    "triage_v3": Policy("triage_v3", "triage", affine_l1=True, prior_check=True, ks_escalate=True),
}


def ensure_bybit_model(train_day: str, cfg: dict) -> Path:
    mp = Path("results/models/bybit") / f"lgbm_{train_day}.txt"
    if mp.exists():
        return mp
    sp = cfg["split"]
    df = load_features("bybit", train_day)
    tr, va, _ = time_split(df, tuple(sp["fracs"]), sp["purge_ms"])
    Xtr, ytr = xy(tr, sp["train_stride"])
    Xva, yva = xy(va, sp["train_stride"])
    m = make_model("lgbm", cfg).fit(Xtr, ytr, Xva, yva)
    mp.parent.mkdir(parents=True, exist_ok=True)
    m.booster.save_model(str(mp))
    print(f"trained Bybit champion -> {mp}", flush=True)
    return mp


def bybit_stream(day: str, t0_str: str):
    f = load_features("bybit", day)
    t0_ms = int(pd.Timestamp(t0_str).value // 1_000_000)
    lo, hi = t0_ms - (WARM_S + PRE_S) * 1000, t0_ms + POST_S * 1000
    w = f[(f["ts"] > lo) & (f["ts"] <= hi)].reset_index(drop=True)
    need = (WARM_S + PRE_S + POST_S) * RPS
    if len(w) != need or not (np.diff(w["ts"].to_numpy()) == 100).all():
        return None, f"incomplete: {len(w)}/{need}"
    return (w[FEATURES].to_numpy(np.float64), w["y"].to_numpy().astype(int), w["mid"].to_numpy()), None


def main(config: str = "config/default.yaml") -> None:
    cfg = yaml.safe_load(open(config, encoding="utf-8"))
    OUT.mkdir(parents=True, exist_ok=True)
    specs = [
        ("bybit_fomc_2026-12-09_age30d", "2026-12-09", "2026-12-09 19:00:00", "2026-11-09"),
        ("bybit_cpi_2026-12-10_age31d", "2026-12-10", "2026-12-10 13:30:00", "2026-11-09"),
        ("bybit_cpi_2026-12-10_age1d", "2026-12-10", "2026-12-10 13:30:00", "2026-12-09"),
    ]
    rows = []
    for run_id, day, t0s, train_day in specs:
        mp = ensure_bybit_model(train_day, cfg)
        data, err = bybit_stream(day, t0s)
        if err:
            print(f"{run_id}: skipped ({err})")
            continue
        X, y, mid = data
        b = lgb.Booster(model_file=str(mp))
        thr, tau_s, tau_raw, prior, _ = calibrate(train_day, b, cfg, source="bybit")
        prior_tau = calibrate_prior_tau(train_day, b, cfg, source="bybit")
        P_fr = b.predict(X)
        ll_fr = row_log_loss(y, P_fr)
        t0 = WARM_S + PRE_S
        ep = Episode(run_id, X, y, t0, WARM_S, P_fr, train_day, f"Bybit {day} {t0s} UTC (champ {train_day})", mid)
        for pn, pol in POLICIES_DEC.items():
            champ = Champion(lgb.Booster(model_file=str(mp)), train_prior=prior)
            t = time.perf_counter()
            log = simulate(X, y, champ, thr, tau_s if pol.use_surprise else tau_raw, cfg, pol,
                           prior_tau=prior_tau)
            res, _, ll, _ = evaluate(ep, log, 0.01)
            res.pop("recover_s")
            n = len(log.P)
            d = ll - ll_fr[:n]
            m10, lo10, hi10 = block_bootstrap_ci(d[t0 * RPS: (t0 + 600) * RPS], seed=cfg["seed"])
            m60, lo60, hi60 = block_bootstrap_ci(d[t0 * RPS:], seed=cfg["seed"])
            res.update(
                run_id=run_id, event_day=day, train_day=train_day, policy=pn,
                ll_pre40=round(float(ll[WARM_S * RPS: t0 * RPS].mean()), 4),
                ll_post10=round(float(ll[t0 * RPS: (t0 + 600) * RPS].mean()), 4),
                ll_post60=round(float(ll[t0 * RPS:].mean()), 4),
                diff_vs_frozen_10min=round(m10, 4), diff_vs_frozen_10min_ci95=[round(lo10, 4), round(hi10, 4)],
                diff_vs_frozen_60min=round(m60, 4), diff_vs_frozen_60min_ci95=[round(lo60, 4), round(hi60, 4)],
                changes_by_level=str(res["changes_by_level"]),
                sim_seconds=round(time.perf_counter() - t, 1),
            )
            rows.append(res)
            print(f"  {run_id:30s} {pn:18s} 10m={m10:+.4f} 60m={m60:+.4f} [{lo60:+.4f},{hi60:+.4f}] "
                  f"ch={res['changes_pre']}/{res['changes_post']} {res['changes_by_level']} rej={res['rejected']}",
                  flush=True)

    pd.DataFrame(rows).to_csv(OUT / "summary.csv", index=False)
    (OUT / "summary.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    print(f"Saved {len(rows)} rows -> {OUT}")


if __name__ == "__main__":
    main()

"""Pre-registered validation of TRIAGE v3 strictly on BRAND-NEW UNSEEN Binance data.

    python -m triage.experiments.v3_unseen

NEVER touches the 28 frozen held-out episodes (Section 7) or the 6 Dec/Nov Binance events
used to diagnose v2 (Section 9). Runs ONLY on data never seen when designing v3:

  1. Tardis 2026-12-01 (free Binance day, newly downloaded):
       * covariate_splice: 2026-11-01 -> 2026-12-01
       * concept_invert:   2026-12-01 (champion trained on 2026-12-01 train block)
       * prior_shift:      2026-12-01 (3x wider flat band)
  2. Unseen real Binance shock from CryptoHFTData:
       * move_2026-11-21:  2026-11-21 06:00 UTC (+2.17% day, 5.33% hourly range;
                           champion lgbm_2026-11-01, 20 days old)

Compares:
  * frozen
  * scheduled (every 30 min)
  * retrain_on_alarm
  * triage_v2 (frozen config/default.yaml)
  * triage_v3 (affine L1 + PriorMonitor + sustained-KS escalation behind shadow gate)

-> results/v3_unseen/summary.csv, summary.json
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
from triage.experiments.real_event_binance import event_stream
from triage.models import make_model, row_log_loss
from triage.shifts import PRE_S, WARM_S, Episode, build, calibrate, calibrate_prior_tau
from triage.stream import RPS, Policy, simulate

OUT = Path("results/v3_unseen")
V3_POLICIES = {
    "frozen": Policy("frozen", "frozen"),
    "scheduled": Policy("scheduled", "scheduled"),
    "retrain_on_alarm": Policy("retrain_on_alarm", "retrain_on_alarm"),
    "triage_v2": Policy("triage_v2", "triage"),
    "triage_v3": Policy("triage_v3", "triage", affine_l1=True, prior_check=True, ks_escalate=True),
}


def ensure_dec1_model(cfg: dict) -> Path:
    mp = Path("results/models/lgbm_2026-12-01.txt")
    if mp.exists():
        return mp
    df = load_features("tardis", "2026-12-01")
    sp = cfg["split"]
    tr, va, _ = time_split(df, tuple(sp["fracs"]), sp["purge_ms"])
    Xtr, ytr = xy(tr, sp["train_stride"])
    Xva, yva = xy(va, sp["train_stride"])
    m = make_model("lgbm", cfg).fit(Xtr, ytr, Xva, yva)
    mp.parent.mkdir(parents=True, exist_ok=True)
    m.booster.save_model(str(mp))
    print(f"trained unseen champion -> {mp}", flush=True)
    return mp


def run_episode(ep_id: str, ep: Episode, booster_path: Path, cfg: dict, is_real: bool = False) -> list[dict]:
    b = lgb.Booster(model_file=str(booster_path))
    thr, tau_s, tau_raw, prior, _ = calibrate(ep.champion_day, b, cfg)
    prior_tau = calibrate_prior_tau(ep.champion_day, b, cfg)
    P_frozen = b.predict(ep.X)
    ll_frozen = row_log_loss(ep.y, P_frozen)
    rows = []
    for pn, pol in V3_POLICIES.items():
        champ = Champion(lgb.Booster(model_file=str(booster_path)), train_prior=prior)
        t = time.perf_counter()
        log = simulate(ep.X, ep.y, champ, thr, tau_s if pol.use_surprise else tau_raw, cfg, pol,
                       prior_tau=prior_tau)
        res, _, ll, _ = evaluate(ep, log, 0.01)
        n = len(log.P)
        t0 = ep.t0_s
        d = ll - ll_frozen[:n]
        m10, lo10, hi10 = block_bootstrap_ci(d[t0 * RPS: (t0 + 600) * RPS], seed=cfg["seed"])
        m60, lo60, hi60 = block_bootstrap_ci(d[t0 * RPS:], seed=cfg["seed"])
        res.update(
            episode=ep_id, policy=pn, is_real=is_real,
            prior_tau=round(prior_tau, 4),
            diff_vs_frozen_10min=round(m10, 4), diff_vs_frozen_10min_ci95=[round(lo10, 4), round(hi10, 4)],
            diff_vs_frozen_60min=round(m60, 4), diff_vs_frozen_60min_ci95=[round(lo60, 4), round(hi60, 4)],
            ll_post60=round(float(ll[t0 * RPS:].mean()), 4),
            prior_alarms=int(sum(e["kind"] == "prior_alarm" for e in log.events)),
            changes_by_level=str(res["changes_by_level"]),
            sim_seconds=round(time.perf_counter() - t, 1),
        )
        rows.append(res)
        tag = f"vs_fr60={m60:+.4f} [{lo60:+.4f},{hi60:+.4f}]" if is_real else f"extra60={res['extra_ll_post60']:+.4f} vs_fr60={m60:+.4f}"
        print(f"  {ep_id:34s} {pn:18s} {tag} "
              f"ch={res['changes_pre']}/{res['changes_post']} {res['changes_by_level']} "
              f"rej={res['rejected']} p_al={res['prior_alarms']}", flush=True)
    return rows


def main(config: str = "config/default.yaml") -> None:
    cfg = yaml.safe_load(open(config, encoding="utf-8"))
    OUT.mkdir(parents=True, exist_ok=True)
    ensure_dec1_model(cfg)
    rows = []

    # 1) Unseen Tardis 2026-12-01 episodes
    for ep_id, kind, da, db in (
        ("unseen_splice:2026-11>12", "covariate_splice", "2026-11-01", "2026-12-01"),
        ("unseen_invert:2026-12-01", "concept_invert", "2026-12-01", None),
        ("unseen_prior:2026-12-01", "prior_shift", "2026-12-01", None),
    ):
        ep = build(kind, da, cfg, db)
        bp = Path(f"results/models/lgbm_{ep.champion_day}.txt")
        rows += run_episode(ep_id, ep, bp, cfg, is_real=False)

    # 2) Unseen real Binance shock: 2026-11-21 06:00 UTC (5.33% hourly range)
    chd_feat = Path("data/features/chd/move_2026-11-21.feather")
    if chd_feat.exists():
        data, err = event_stream("move_2026-11-21", pd.Timestamp("2026-11-21 06:00:00"))
        if err:
            print(f"move_2026-11-21 skipped: {err}")
        else:
            X, y, mid, _ = data
            bp = Path("results/models/lgbm_2026-11-01.txt")
            P_fr = lgb.Booster(model_file=str(bp)).predict(X)
            ep = Episode("move_2026-11-21", X, y, WARM_S + PRE_S, WARM_S, P_fr, "2026-11-01",
                         "Binance unseen 21 Nov 2026 06:00 UTC volatility move (5.33% hourly range)", mid)
            rows += run_episode("unseen_real:move_2026-11-21", ep, bp, cfg, is_real=True)

    pd.DataFrame(rows).to_csv(OUT / "summary.csv", index=False)
    (OUT / "summary.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    print(f"Saved {len(rows)} rows -> {OUT}")


if __name__ == "__main__":
    main()

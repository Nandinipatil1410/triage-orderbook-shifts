"""DEV-ONLY comparison for TRIAGE v4 Batch 1 (strictly dev days 2026-08-01, 09-01, 10-01).

    python -m triage.experiments.v4_dev_batch1

Compares on the 3 dev injected episodes (plus OnlineSGDADWIN Welford fix check):
  * frozen
  * scheduled (30 min)
  * triage_v2 (frozen baseline settings)
  * triage_v4_batch1 (fair gate + L1 guard + anti-anesthesia surprise/skill + champ-ref KS)
  * online_sgd_adwin (fixed causal Welford scaler)

NEVER touches held-out days, v3_unseen, or Dec 9-10 FOMC/CPI.
Outputs -> results/v4/dev_batch1.csv, results/v4/dev_batch1.json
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
from triage.data import load_features, time_split, xy
from triage.experiments.injected import EPISODES, evaluate
from triage.models import row_log_loss
from triage.online_baselines import OnlineSGDADWIN
from triage.shifts import build, calibrate, calibrate_v4
from triage.stream import RPS, Policy, simulate

DEV_DAYS = {"2026-08-01", "2026-09-01", "2026-10-01"}
DEV_EPS = ("covariate_splice", "concept_invert", "prior_shift")
OUT = Path("results/v4")


def main(config: str = "config/default.yaml") -> None:
    cfg = yaml.safe_load(open(config, encoding="utf-8"))
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    event_dump = {}

    policies = {
        "frozen": Policy("frozen", "frozen"),
        "scheduled": Policy("scheduled", "scheduled"),
        "triage_v2": Policy("triage_v2", "triage"),
        "triage_v4_batch1": Policy.v4("triage_v4_batch1"),
    }

    for en in DEV_EPS:
        spec = EPISODES[en]
        assert spec["day_a"] in DEV_DAYS and (spec.get("day_b") is None or spec["day_b"] in DEV_DAYS)
        ep = build(en, cfg=cfg, **spec)
        bp = f"results/models/lgbm_{ep.champion_day}.txt"
        b = lgb.Booster(model_file=bp)
        thr, tau_s, _, prior, _ = calibrate(ep.champion_day, b, cfg)
        v4c = calibrate_v4(ep.champion_day, b, cfg)
        print(f"\n=== {en} ({ep.note}) | tau_s={tau_s:.4f}, tau_down={v4c['tau_down']:.4f}, "
              f"val_skill={v4c['val_skill']:.4f} ===", flush=True)
        event_dump[en] = {}

        for pn, pol in policies.items():
            champ = Champion(lgb.Booster(model_file=bp), train_prior=prior)
            t0 = time.perf_counter()
            log = simulate(ep.X, ep.y, champ, thr, tau_s, cfg, pol,
                           v4_calib=v4c if pn.startswith("triage_v4") else None)
            wall = round(time.perf_counter() - t0, 1)
            res, _, _, _ = evaluate(ep, log, 0.01)
            res.update(
                episode=en, policy=pn, sim_seconds=wall,
                l1_rejected=int(sum(e["kind"] == "l1_reject" for e in log.events)),
                underconf_alarms=int(sum(e["kind"] == "underconfident" for e in log.events)),
                changes_by_level=str(res["changes_by_level"]),
            )
            rows.append(res)
            if pn in ("triage_v2", "triage_v4_batch1"):
                event_dump[en][pn] = [
                    {k: v for k, v in e.items() if k != "train_sec"}
                    for e in log.events
                    if e["kind"] in ("input_alarm", "model_wrong", "underconfident", "promote", "reject", "l1_reject")
                ]
            print(f"  {pn:18s} ex10={res['extra_ll_10min']:+.4f} ex60={res['extra_ll_post60']:+.4f} "
                  f"rec={str(res['recover_s']):>5s} ch={res['changes_pre']}/{res['changes_post']} "
                  f"{res['changes_by_level']:22s} rej={res['rejected']} l1rej={res['l1_rejected']} "
                  f"fKS={res['false_input_alarms_pre']} fMW={res['false_model_alarms_pre']} "
                  f"lt10={res['low_trust_share_post10']:.2f}", flush=True)

        # Also evaluate fixed OnlineSGDADWIN on the same dev episode
        df = load_features("tardis", ep.champion_day)
        tr, _, _ = time_split(df, tuple(cfg["split"]["fracs"]), cfg["split"]["purge_ms"])
        Xtr, ytr = xy(tr, cfg["split"]["train_stride"])
        t0 = time.perf_counter()
        sgd = OnlineSGDADWIN(ep.X.shape[1], seed=cfg["seed"]).warm_start(Xtr, ytr)
        out_sgd = sgd.simulate_stream(ep.X, ep.y)
        n = len(out_sgd["P"])
        ll = row_log_loss(ep.y[:n], out_sgd["P"].astype(np.float64))
        llo = row_log_loss(ep.y[:n], ep.oracle_P[:n])
        ex_s = (ll - llo).reshape(n // RPS, RPS).mean(1)
        ex10 = float(ex_s[ep.t0_s:ep.t0_s + 600].mean())
        ex60 = float(ex_s[ep.t0_s:].mean())
        rows.append(dict(
            episode=en, policy="online_sgd_welford", extra_ll_10min=ex10, extra_ll_post60=ex60,
            changes_pre=0, changes_post=out_sgd["resets"], changes_by_level=f"resets={out_sgd['resets']}",
            rejected=0, l1_rejected=0, sim_seconds=round(time.perf_counter() - t0, 1),
        ))
        print(f"  {'online_sgd_welford':18s} ex10={ex10:+.4f} ex60={ex60:+.4f} resets={out_sgd['resets']}", flush=True)

    pd.DataFrame(rows).to_csv(OUT / "dev_batch1.csv", index=False)
    (OUT / "dev_batch1.json").write_text(json.dumps({"rows": rows, "events": event_dump}, indent=1, default=float),
                                         encoding="utf-8")
    print(f"\nSaved -> {OUT / 'dev_batch1.csv'}")


if __name__ == "__main__":
    main()

"""Injected shifts x policies on the same streams.

    python -m triage.experiments.injected                 # all episodes, all policies
    python -m triage.experiments.injected --episodes covariate_splice --policies frozen,triage

Outputs (results/injected/):
  summary.csv                         one row per (episode, policy)
  <episode>/<policy>_seconds.feather  per-second series for the dashboard
  <episode>/<policy>_events.json      alarms, fixes, gate decisions, promotions
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import yaml

from triage.adapt import Champion
from triage.models import row_log_loss
from triage.shifts import build, calibrate
from triage.stream import RPS, Policy, simulate

EPISODES = {
    "covariate_splice": dict(day_a="2026-08-01", day_b="2026-09-01"),
    "concept_invert": dict(day_a="2026-10-01"),
    "prior_shift": dict(day_a="2026-10-01"),
    "concept_shuffle": dict(day_a="2026-10-01"),
}
POLICIES = {
    "frozen": Policy("frozen", "frozen"),
    "scheduled": Policy("scheduled", "scheduled"),
    "retrain_on_alarm": Policy("retrain_on_alarm", "retrain_on_alarm"),
    "triage": Policy("triage"),
    "triage_no_input_check": Policy("triage_no_input_check", use_ks=False),
    "triage_raw_error": Policy("triage_raw_error", use_surprise=False),
    "triage_no_gate": Policy("triage_no_gate", use_gate=False),
    "triage_all_L3": Policy("triage_all_L3", force_l3=True),
}
OUT = Path("results/injected")


def per_second(x: np.ndarray) -> np.ndarray:
    n = len(x) // RPS
    return x[: n * RPS].reshape(n, RPS).mean(1)


def onsets(flag: np.ndarray, lo: int, hi: int) -> list[int]:
    f = flag[lo:hi] > 0
    return [lo + i for i in np.flatnonzero(f & ~np.r_[False, f[:-1]])]


def evaluate(ep, log, recover_eps: float) -> dict:
    n = len(log.P)
    y = ep.y[:n]
    ll = row_log_loss(y, log.P.astype(np.float64))
    llo = row_log_loss(y, ep.oracle_P[:n])
    ex_s = per_second(ll - llo)
    t0 = ep.t0_s
    roll = pd.Series(ex_s).rolling(300, min_periods=300).mean().to_numpy()
    rec = next((s - t0 for s in range(t0 + 300, len(roll)) if roll[s] <= recover_eps), None)
    ia, mw = log.sec["input_alarm"], log.sec["model_wrong"]
    first = lambda arr: next((s - t0 for s in range(t0, len(arr)) if arr[s] > 0), None)  # noqa: E731
    pro = [e for e in log.events if e["kind"] == "promote"]
    return dict(
        extra_ll_10min=float(ex_s[t0:t0 + 600].mean()),
        extra_ll_post60=float(ex_s[t0:].mean()),
        extra_ll_pre=float(ex_s[ep.warm_s:t0].mean()),
        recover_s=rec,
        input_alarm_delay_s=first(ia), model_wrong_delay_s=first(mw),
        false_input_alarms_pre=len(onsets(ia, ep.warm_s, t0)),
        false_model_alarms_pre=len(onsets(mw, ep.warm_s, t0)),
        changes_pre=sum(e["second"] < t0 for e in pro),
        changes_post=sum(e["second"] >= t0 for e in pro),
        changes_by_level={lv: sum(e.get("level") == lv for e in pro) for lv in (1, 2, 3)},
        rejected=sum(e["kind"] == "reject" for e in log.events),
        low_trust_share_pre=float(log.low_trust[ep.warm_s * RPS: t0 * RPS].mean()),
        low_trust_share_post10=float(log.low_trust[t0 * RPS:(t0 + 600) * RPS].mean()),
    ), ex_s, ll, llo


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/default.yaml")
    ap.add_argument("--episodes", default=",".join(EPISODES))
    ap.add_argument("--policies", default=",".join(POLICIES))
    ap.add_argument("--recover-eps", type=float, default=0.01)
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config, encoding="utf-8"))
    rows = []
    for en in a.episodes.split(","):
        spec = EPISODES[en]
        ep = build(en, cfg=cfg, **spec)
        booster = lgb.Booster(model_file=f"results/models/lgbm_{ep.champion_day}.txt")
        thr, tau_s, tau_raw, prior, nwin = calibrate(ep.champion_day, booster, cfg)
        print(f"== {en}: {ep.note}; t0 = {ep.t0_s} s; tau(surprise)={tau_s:.4f} tau(raw)={tau_raw:.4f}; "
              f"KS calibrated on {nwin} windows", flush=True)
        d = OUT / en
        d.mkdir(parents=True, exist_ok=True)
        for pn in a.policies.split(","):
            pol = POLICIES[pn]
            champ = Champion(lgb.Booster(model_file=f"results/models/lgbm_{ep.champion_day}.txt"),
                             train_prior=prior)
            tau = tau_s if pol.use_surprise else tau_raw
            t = time.perf_counter()
            log = simulate(ep.X, ep.y, champ, thr, tau, cfg, pol)
            wall = time.perf_counter() - t
            res, ex_s, ll, llo = evaluate(ep, log, a.recover_eps)
            res.update(episode=en, policy=pn, tau=tau, sim_seconds=round(wall, 1))
            rows.append(res)
            secs = pd.DataFrame({k: v for k, v in log.sec.items()})
            secs["second"] = np.arange(len(secs))
            secs["ll"] = per_second(ll)
            secs["ll_oracle"] = per_second(llo)
            secs["extra_ll"] = ex_s
            secs["version"] = per_second(log.version_idx.astype(float))
            secs["low_trust"] = per_second(log.low_trust.astype(float))
            last = np.arange(len(secs)) * RPS + RPS - 1
            for k, c in enumerate(("p_down", "p_flat", "p_up")):
                secs[c] = log.P[last, k]
            secs["y_last"] = ep.y[last]
            secs["mid"] = ep.mid[last]
            secs.to_feather(d / f"{pn}_seconds.feather")
            (d / f"{pn}_events.json").write_text(json.dumps(
                dict(t0_s=ep.t0_s, warm_s=ep.warm_s, note=ep.note, events=log.events,
                     versions=log.versions, tau=tau, ks_thresholds=[float(v) for v in thr],
                     ks_evals=log.ks_evals, min_features=cfg["adapt"]["ks"]["min_features"],
                     champion_day=ep.champion_day), indent=1, default=float))
            print(f"  {pn:24s} extra10={res['extra_ll_10min']:+.4f} post60={res['extra_ll_post60']:+.4f} "
                  f"rec={res['recover_s']} ks_delay={res['input_alarm_delay_s']} "
                  f"surprise_delay={res['model_wrong_delay_s']} changes pre/post={res['changes_pre']}/"
                  f"{res['changes_post']} {res['changes_by_level']} rej={res['rejected']} "
                  f"falseKS={res['false_input_alarms_pre']} falseMW={res['false_model_alarms_pre']} "
                  f"({wall:.0f}s)", flush=True)
    s = pd.DataFrame(rows)
    path = OUT / "summary.csv"
    partial = set(a.episodes.split(",")) != set(EPISODES) or set(a.policies.split(",")) != set(POLICIES)
    if path.exists() and partial:
        old = pd.read_csv(path) if path.exists() else pd.DataFrame()
        if len(old):
            old = old[~(old.episode.isin(s.episode) & old.policy.isin(s.policy))]
        s = pd.concat([old, s], ignore_index=True)
    s.to_csv(path, index=False)


if __name__ == "__main__":
    main()

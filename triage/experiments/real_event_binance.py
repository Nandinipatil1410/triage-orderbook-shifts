"""Real events on Binance (the main exchange), from CryptoHFTData hour files.

    python -m triage.chd all 2026-11-10T12 2026-11-10T14 --name cpi_2026-11-10     # data first (see triage/chd.py)
    python -m triage.experiments.real_event_binance                                # all events below
    python -m triage.experiments.real_event_binance cpi_2026-11-10                 # one event

Written down before the run (nothing below was tuned on these events):
  * settings: config/default.yaml unchanged (the frozen held-out settings).
  * champion: the newest Binance champion, results/models/lgbm_2026-11-01.txt (Tardis 2026-11-01,
    trained exactly like all main champions). Same model for every event; its age at the event is
    reported (9 days for 10 Nov, 32 to 39 days for December). KS thresholds and tau come from that
    day's train / validation blocks (shifts.calibrate), as in the held-out test.
  * t0: scheduled releases at their release time (US CPI 13:30 UTC). For the 3 to 5 Dec crash, which
    has no scheduled time: t0 = start of the first UTC hour in the downloaded window whose high-low
    range on Binance hourly candles is at least 5% AND whose previous hour is complete in the data.
    (Hourly ranges: 3 Dec 09h 7.04%; 4 Dec 22h 8.89%; 5 Dec 10h 7.27% but 09:14-10:00 is missing in
    the source, so 5 Dec 12h 5.29%.) The crash lead-in hours are not calm (2.2% to 3.5% ranges).
  * stream: t0 - 60 min to t0 + 60 min = 20 min warm-up + 40 min before + 60 min after, the same
    layout as the injected, held-out and Bybit episodes.
  * no oracle exists for a real event, so every policy is compared with the never-updated (frozen)
    model on the same rows: diff = policy log loss - frozen log loss (negative = better), over the
    10 and 60 minutes after t0, with a 1-minute block bootstrap 95% CI. Also: alarm delays, false
    alarms in the 40 min before, model changes, and the log loss of the training class frequencies.
  * each event is reported as it comes out; this is not a re-test of H1 to H3.

-> results/binance_events/<event>/summary.csv, summary.json, <policy>_seconds.feather, <policy>_events.json
   results/binance_events/all_events.csv
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import yaml

from triage.adapt import Champion
from triage.data import block_bootstrap_ci, load_features
from triage.experiments.injected import POLICIES, evaluate, per_second
from triage.features import FEATURES
from triage.models import row_log_loss
from triage.shifts import POST_S, PRE_S, WARM_S, Episode, calibrate
from triage.stream import RPS, simulate

CHAMP_DAY = "2026-11-01"
MODEL = Path("results/models") / f"lgbm_{CHAMP_DAY}.txt"
OUT = Path("results/binance_events")

# name -> (features file in data/features/chd, t0 UTC, description)
EVENTS = {
    "cpi_2026-11-10": ("cpi_2026-11-10", "2026-11-10 13:30:00", "US CPI release (October data)"),
    "cpi_2026-12-10": ("cpi_2026-12-10", "2026-12-10 13:30:00", "US CPI release (November data)"),
    "crash_2026-12-03": ("crash_2026-12-03", "2026-12-03 09:00:00", "crash day 1, first hour with range >= 5%"),
    "crash_2026-12-04": ("crash_2026-12-04", "2026-12-04 22:00:00", "crash day 2, first hour with range >= 5%"),
    "crash_2026-12-05": ("crash_2026-12-05", "2026-12-05 12:00:00", "crash day 3, first complete-lead-in hour with range >= 5%"),
    "fomc_2026-12-09": ("fomc_2026-12-09", "2026-12-09 19:00:00", "FOMC decision"),
}


def event_stream(feat_name: str, t0_utc: pd.Timestamp):
    f = load_features("chd", feat_name)
    t0_ms = int(t0_utc.value // 1_000_000)
    lo, hi = t0_ms - (WARM_S + PRE_S) * 1000, t0_ms + POST_S * 1000
    w = f[(f["ts"] > lo) & (f["ts"] <= hi)].reset_index(drop=True)
    need = (WARM_S + PRE_S + POST_S) * RPS
    if len(w) != need or not (np.diff(w["ts"].to_numpy()) == 100).all():
        return None, f"stream incomplete: {len(w)} of {need} rows (lead-in or follow-up missing in the data)"
    return (w[FEATURES].to_numpy(np.float64), w["y"].to_numpy().astype(int), w["mid"].to_numpy(), w["ts"]), None


def run_event(name: str, cfg: dict, booster_path: Path, calib) -> dict:
    feat_name, t0s, desc = EVENTS[name]
    t0_utc = pd.Timestamp(t0s)
    out_dir = OUT / name
    data, err = event_stream(feat_name, t0_utc)
    res_ev = {"event": name, "description": desc, "t0_utc": t0s,
              "champion": str(booster_path), "champion_age_days": (t0_utc.normalize() - pd.Timestamp(CHAMP_DAY)).days}
    if err:
        print(f"{name}: NOT RUN, {err}", flush=True)
        res_ev["not_run"] = err
        return res_ev
    thr, tau_s, tau_raw, prior, nwin = calib
    X, y, mid, ts = data
    t0 = WARM_S + PRE_S
    booster = lgb.Booster(model_file=str(booster_path))
    P_frozen = booster.predict(X)
    ep = Episode(name, X, y, t0, WARM_S, P_frozen, CHAMP_DAY, f"Binance {desc}, t0 = {t0s} UTC; reference = never-updated model", mid)
    ll_frozen = row_log_loss(y, P_frozen)
    ll_prior = row_log_loss(y, np.tile(prior, (len(y), 1)))
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for pn, pol in POLICIES.items():
        champ = Champion(lgb.Booster(model_file=str(booster_path)), train_prior=prior)
        tau = tau_s if pol.use_surprise else tau_raw
        t = time.perf_counter()
        log = simulate(X, y, champ, thr, tau, cfg, pol)
        n = len(log.P)
        res, ex_s, ll, _ = evaluate(ep, log, 0.01)
        res.pop("recover_s")  # needs an oracle; not defined for a real event
        d = ll - ll_frozen[:n]
        for key, a, b in (("diff_vs_frozen_10min", t0, t0 + 600), ("diff_vs_frozen_60min", t0, n // RPS),
                          ("diff_vs_frozen_pre40", WARM_S, t0)):
            m_, lo_, hi_ = block_bootstrap_ci(d[a * RPS:b * RPS], seed=cfg["seed"])
            res[key], res[key + "_ci95"] = m_, [lo_, hi_]
        res.update(ll_post10=float(ll[t0 * RPS:(t0 + 600) * RPS].mean()),
                   ll_post60=float(ll[t0 * RPS:].mean()), ll_pre40=float(ll[WARM_S * RPS:t0 * RPS].mean()),
                   policy=pn, tau=tau, sim_seconds=round(time.perf_counter() - t, 1), event=name)
        res["changes_by_level"] = str(res["changes_by_level"])
        rows.append(res)
        secs = pd.DataFrame({k: v for k, v in log.sec.items()})
        secs["second"] = np.arange(len(secs))
        secs["ll"] = per_second(ll)
        secs["ll_frozen"] = per_second(ll_frozen[:n])
        secs["diff_vs_frozen"] = ex_s
        secs["version"] = per_second(log.version_idx.astype(float))
        last = np.arange(len(secs)) * RPS + RPS - 1
        secs["mid"] = mid[last]
        secs["utc"] = pd.to_datetime(ts.to_numpy()[last], unit="ms")
        secs.to_feather(out_dir / f"{pn}_seconds.feather")
        (out_dir / f"{pn}_events.json").write_text(json.dumps(
            dict(t0_s=t0, warm_s=WARM_S, note=ep.note, events=log.events, tau=tau), indent=1, default=float))
        print(f"  {name} {pn:22s} 10min={res['diff_vs_frozen_10min']:+.4f} "
              f"[{res['diff_vs_frozen_10min_ci95'][0]:+.4f},{res['diff_vs_frozen_10min_ci95'][1]:+.4f}] "
              f"60min={res['diff_vs_frozen_60min']:+.4f} "
              f"[{res['diff_vs_frozen_60min_ci95'][0]:+.4f},{res['diff_vs_frozen_60min_ci95'][1]:+.4f}] "
              f"ks={res['input_alarm_delay_s']} surprise={res['model_wrong_delay_s']} "
              f"changes pre/post={res['changes_pre']}/{res['changes_post']} {res['changes_by_level']} "
              f"rej={res['rejected']} falseKS={res['false_input_alarms_pre']} falseMW={res['false_model_alarms_pre']}",
              flush=True)
    pd.DataFrame(rows).to_csv(out_dir / "summary.csv", index=False)
    res_ev["frozen_ll"] = dict(pre40=float(ll_frozen[WARM_S * RPS:t0 * RPS].mean()),
                               post10=float(ll_frozen[t0 * RPS:(t0 + 600) * RPS].mean()),
                               post60=float(ll_frozen[t0 * RPS:].mean()))
    res_ev["class_freq_ll"] = dict(pre40=float(ll_prior[WARM_S * RPS:t0 * RPS].mean()),
                                   post10=float(ll_prior[t0 * RPS:(t0 + 600) * RPS].mean()),
                                   post60=float(ll_prior[t0 * RPS:].mean()))
    res_ev["price"] = dict(at_t0=float(mid[t0 * RPS]), min_post60=float(mid[t0 * RPS:].min()),
                           max_post60=float(mid[t0 * RPS:].max()), end=float(mid[-1]))
    res_ev["tau_surprise"], res_ev["tau_raw"], res_ev["ks_calib_windows"] = tau_s, tau_raw, nwin
    (out_dir / "summary.json").write_text(json.dumps(res_ev, indent=1, default=float))
    print(f"{name}: frozen {json.dumps(res_ev['frozen_ll'])} class-freq {json.dumps(res_ev['class_freq_ll'])}", flush=True)
    return res_ev


def main(names: list[str], config: str = "config/default.yaml") -> None:
    cfg = yaml.safe_load(open(config, encoding="utf-8"))
    booster = lgb.Booster(model_file=str(MODEL))
    calib = calibrate(CHAMP_DAY, booster, cfg, source="tardis")
    print(f"champion {MODEL}; tau(surprise)={calib[1]:.4f} tau(raw)={calib[2]:.4f}; KS calibrated on {calib[4]} windows",
          flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    for name in names:
        run_event(name, cfg, MODEL, calib)
    rows = []
    for name in EVENTS:
        p = OUT / name / "summary.csv"
        if p.exists():
            rows.append(pd.read_csv(p))
    if rows:
        pd.concat(rows).to_csv(OUT / "all_events.csv", index=False)


if __name__ == "__main__":
    main(sys.argv[1:] or list(EVENTS))

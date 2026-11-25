"""Real event on a second exchange: US CPI, 10 Nov 2026, 13:30 UTC, Bybit BTCUSDT perpetual.

    python -m triage.bybit all 2026-11-09 2026-11-10 --delete-raw     # data first
    python -m triage.experiments.real_event_bybit

An EXTRA test. The main system and all main results stay on Binance.

Written down before the run (nothing below was tuned on this event):
  * settings: config/default.yaml unchanged (the frozen held-out settings).
  * champion: LightGBM trained exactly like the Binance champions (time_split of ONE day,
    train block, early stopping on the validation block) on Bybit 2026-11-09, the day before.
    KS thresholds and tau come from that day's train / validation blocks (shifts.calibrate).
  * stream: Bybit 2026-11-10, 12:30:00 to 14:30:00 UTC = 20 min warm-up + 40 min before
    the release + 60 min after it. Same layout as the injected and held-out episodes.
  * no oracle exists for a real event, so every policy is compared with the never-updated
    (frozen) model on the same rows: diff = policy log loss - frozen log loss
    (negative = better), over the 10 and 60 minutes after 13:30, with a 1-minute block
    bootstrap 95% CI. Also: alarm delays, false alarms in the 40 min before, model changes.
  * one event: reported as it comes out, not as a test of H1-H3.

-> results/bybit/cpi_2026-11-10/summary.csv, summary.json, <policy>_seconds.feather, <policy>_events.json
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
from triage.experiments.injected import POLICIES, evaluate, per_second
from triage.features import FEATURES
from triage.models import make_model, metrics, row_log_loss
from triage.shifts import POST_S, PRE_S, WARM_S, Episode, calibrate
from triage.stream import RPS, simulate

TRAIN_DAY, EVENT_DAY = "2026-11-09", "2026-11-10"
EVENT_UTC = pd.Timestamp("2026-11-10 13:30:00")
OUT = Path("results/bybit/cpi_2026-11-10")
MODEL = Path("results/models/bybit") / f"lgbm_{TRAIN_DAY}.txt"


def train_champion(cfg: dict) -> dict:
    sp = cfg["split"]
    df = load_features("bybit", TRAIN_DAY)
    tr, va, te = time_split(df, tuple(sp["fracs"]), sp["purge_ms"])
    Xtr, ytr = xy(tr, sp["train_stride"])
    Xva, yva = xy(va, sp["train_stride"])
    m = make_model("lgbm", cfg).fit(Xtr, ytr, Xva, yva)
    MODEL.parent.mkdir(parents=True, exist_ok=True)
    m.booster.save_model(str(MODEL))
    Xte, yte = xy(te)
    prior = np.bincount(ytr, minlength=3) / len(ytr)
    res = {"champion_test_block": metrics(yte, m.predict_proba(Xte), prior)}
    res["prior_test_block_log_loss"] = float(row_log_loss(yte, np.tile(prior, (len(yte), 1))).mean())
    return res


def event_stream() -> tuple[np.ndarray, np.ndarray, np.ndarray, pd.Series]:
    f = load_features("bybit", EVENT_DAY)
    t0_ms = int(EVENT_UTC.value // 1_000_000)
    lo, hi = t0_ms - (WARM_S + PRE_S) * 1000, t0_ms + POST_S * 1000
    w = f[(f["ts"] > lo) & (f["ts"] <= hi)].reset_index(drop=True)
    assert len(w) == (WARM_S + PRE_S + POST_S) * RPS, f"stream has gaps: {len(w)} rows"
    assert (np.diff(w["ts"].to_numpy()) == 100).all(), "stream not contiguous"
    return w[FEATURES].to_numpy(np.float64), w["y"].to_numpy().astype(int), w["mid"].to_numpy(), w["ts"]


def main(config: str = "config/default.yaml") -> None:
    cfg = yaml.safe_load(open(config, encoding="utf-8"))
    OUT.mkdir(parents=True, exist_ok=True)
    out = {"script": "python -m triage.experiments.real_event_bybit", "config": config,
           "exchange": "Bybit USDT perpetual BTCUSDT (public daily ob200 + trades)",
           "train_day": TRAIN_DAY, "event": "US CPI (October data), 2026-11-10 13:30 UTC",
           "stream_utc": [str(EVENT_UTC - pd.Timedelta(seconds=WARM_S + PRE_S)),
                          str(EVENT_UTC + pd.Timedelta(seconds=POST_S))]}
    out.update(train_champion(cfg))
    booster = lgb.Booster(model_file=str(MODEL))
    thr, tau_s, tau_raw, prior, nwin = calibrate(TRAIN_DAY, booster, cfg, source="bybit")
    X, y, mid, ts = event_stream()
    t0 = WARM_S + PRE_S
    P_frozen = booster.predict(X)
    ep = Episode("cpi_2026-11-10", X, y, t0, WARM_S, P_frozen, TRAIN_DAY,
                 "Bybit 10 Nov 2026, US CPI at 13:30 UTC (t = 0); reference = never-updated model", mid)
    print(f"tau(surprise)={tau_s:.4f} tau(raw)={tau_raw:.4f}; KS calibrated on {nwin} windows; "
          f"champion test LL={out['champion_test_block']['log_loss']:.4f} "
          f"(class frequencies {out['prior_test_block_log_loss']:.4f})", flush=True)

    ll_frozen = row_log_loss(y, P_frozen)
    rows = []
    for pn, pol in POLICIES.items():
        champ = Champion(lgb.Booster(model_file=str(MODEL)), train_prior=prior)
        tau = tau_s if pol.use_surprise else tau_raw
        t = time.perf_counter()
        log = simulate(X, y, champ, thr, tau, cfg, pol)
        n = len(log.P)
        res, ex_s, ll, _ = evaluate(ep, log, 0.01)
        res.pop("recover_s")  # needs an oracle; not defined for a real event
        d = ll - ll_frozen[:n]
        for name, a, b in (("diff_vs_frozen_10min", t0, t0 + 600), ("diff_vs_frozen_60min", t0, n // RPS),
                           ("diff_vs_frozen_pre40", WARM_S, t0)):
            m_, lo_, hi_ = block_bootstrap_ci(d[a * RPS:b * RPS], seed=cfg["seed"])
            res[name], res[name + "_ci95"] = m_, [lo_, hi_]
        res.update(ll_post10=float(ll[t0 * RPS:(t0 + 600) * RPS].mean()),
                   ll_post60=float(ll[t0 * RPS:].mean()), ll_pre40=float(ll[WARM_S * RPS:t0 * RPS].mean()),
                   policy=pn, tau=tau, sim_seconds=round(time.perf_counter() - t, 1))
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
        secs.to_feather(OUT / f"{pn}_seconds.feather")
        (OUT / f"{pn}_events.json").write_text(json.dumps(
            dict(t0_s=t0, warm_s=WARM_S, note=ep.note, events=log.events, tau=tau), indent=1, default=float))
        print(f"  {pn:22s} 10min={res['diff_vs_frozen_10min']:+.4f} "
              f"[{res['diff_vs_frozen_10min_ci95'][0]:+.4f},{res['diff_vs_frozen_10min_ci95'][1]:+.4f}] "
              f"60min={res['diff_vs_frozen_60min']:+.4f} "
              f"[{res['diff_vs_frozen_60min_ci95'][0]:+.4f},{res['diff_vs_frozen_60min_ci95'][1]:+.4f}] "
              f"ks_delay={res['input_alarm_delay_s']} surprise_delay={res['model_wrong_delay_s']} "
              f"changes pre/post={res['changes_pre']}/{res['changes_post']} {res['changes_by_level']} "
              f"rej={res['rejected']} falseKS={res['false_input_alarms_pre']} "
              f"falseMW={res['false_model_alarms_pre']}", flush=True)
    pd.DataFrame(rows).to_csv(OUT / "summary.csv", index=False)
    out["frozen_ll"] = dict(pre40=float(ll_frozen[WARM_S * RPS:t0 * RPS].mean()),
                            post10=float(ll_frozen[t0 * RPS:(t0 + 600) * RPS].mean()),
                            post60=float(ll_frozen[t0 * RPS:].mean()))
    out["tau_surprise"], out["tau_raw"] = tau_s, tau_raw
    (OUT / "summary.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps(out["frozen_ll"]))


if __name__ == "__main__":
    main()

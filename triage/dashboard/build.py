"""Build the replay dashboard: one self-contained HTML file per episode (no server, no
internet, no extra packages -- open it in any browser).

    python -m triage.dashboard.build            # -> results/dashboard/<episode>.html + index.html

Builds both:
  * Injected shift replays from results/injected/<episode>/
  * Real Binance event replays (FOMC 9 Dec, CPI 10 Dec, Crash 3 Dec, Crash 4 Dec)
"""
from __future__ import annotations

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import yaml

from triage.adapt import Champion
from triage.experiments.injected import per_second
from triage.experiments.real_event_binance import CHAMP_DAY, EVENTS, MODEL, event_stream
from triage.features import FEATURES
from triage.models import row_log_loss
from triage.shifts import PRE_S, WARM_S, calibrate
from triage.stream import RPS, Policy, simulate

SRC = Path("results/injected")
OUT = Path("results/dashboard")
TEMPLATE = Path(__file__).with_name("template.html")

TITLES = {
    "covariate_splice": "Injected · Covariate shift: quiet day spliced into a busy day",
    "concept_invert": "Injected · Concept shift: up and down swapped",
    "prior_shift": "Injected · Prior shift: class mix changes",
    "concept_shuffle": "Injected · Unlearnable shift: labels shuffled",
}
REAL_DASH_EVENTS = [
    ("real_fomc_2026-12-09", "fomc_2026-12-09", "Real Binance · FOMC decision (9 Dec 2026, 19:00 UTC)"),
    ("real_cpi_2026-12-10", "cpi_2026-12-10", "Real Binance · US CPI release (10 Dec 2026, 13:30 UTC)"),
    ("real_cpi_2026-11-10", "cpi_2026-11-10", "Real Binance · US CPI release (10 Nov 2026, 13:30 UTC)"),
    ("real_crash_2026-12-03", "crash_2026-12-03", "Real Binance · Market crash day 1 (3 Dec 2026, 09:00 UTC)"),
]


def r(a, nd=4):
    a = np.asarray(a, dtype=float)
    return [None if not np.isfinite(v) else round(float(v), nd) for v in a]


def build_episode(ep: str) -> dict:
    d = SRC / ep
    tr = pd.read_feather(d / "triage_seconds.feather")
    fr = pd.read_feather(d / "frozen_seconds.feather")
    ev = json.loads((d / "triage_events.json").read_text())
    t0 = ev["t0_s"]
    roll = lambda s, w: s.rolling(w, min_periods=w // 2).mean()  # noqa: E731
    return dict(
        id=ep, is_real=False, title=TITLES.get(ep, ep), note=ev["note"], t0=t0, warm=ev["warm_s"], n=len(tr),
        tau=ev["tau"], min_features=ev["min_features"], features=FEATURES,
        ks_thresholds=r(ev["ks_thresholds"]), ks_evals=ev["ks_evals"],
        events=ev["events"], versions=ev["versions"],
        s=dict(
            extra_t=r(roll(tr["extra_ll"], 300)), extra_f=r(roll(fr["extra_ll"], 300)),
            ll_t=r(roll(tr["ll"], 120)), ll_f=r(roll(fr["ll"], 120)), ll_o=r(roll(tr["ll_oracle"], 120)),
            surprise=r(tr["minute_mean"]), model_wrong=r(tr["model_wrong"], 0),
            input_alarm=r(tr["input_alarm"], 0), low_trust=r(tr["low_trust"], 2),
            version=r(tr["version"], 0),
            pt=[r(tr[c], 3) for c in ("p_down", "p_flat", "p_up")],
            pf=[r(fr[c], 3) for c in ("p_down", "p_flat", "p_up")],
            y=r(tr["y_last"], 0), mid=r(tr["mid"], 1),
        ),
    )


def build_real_event(dash_id: str, ev_name: str, title: str, cfg: dict, calib) -> dict | None:
    feat_name, t0s, desc = EVENTS[ev_name]
    data, err = event_stream(feat_name, pd.Timestamp(t0s))
    if err:
        print(f"SKIP {dash_id}: {err}")
        return None
    X, y, mid, _ = data
    thr, tau_s, _, prior, _ = calib
    t0 = WARM_S + PRE_S
    log_fr = simulate(X, y, Champion(lgb.Booster(model_file=str(MODEL)), train_prior=prior),
                      thr, tau_s, cfg, Policy("frozen", "frozen"))
    log_sc = simulate(X, y, Champion(lgb.Booster(model_file=str(MODEL)), train_prior=prior),
                      thr, tau_s, cfg, Policy("scheduled", "scheduled"))
    log_tr = simulate(X, y, Champion(lgb.Booster(model_file=str(MODEL)), train_prior=prior),
                      thr, tau_s, cfg, Policy("triage", "triage"))
    n = len(log_tr.P)
    ll_fr = per_second(row_log_loss(y[:n], log_fr.P.astype(np.float64)))
    ll_sc = per_second(row_log_loss(y[:n], log_sc.P.astype(np.float64)))
    ll_tr = per_second(row_log_loss(y[:n], log_tr.P.astype(np.float64)))
    roll = lambda a, w: pd.Series(a).rolling(w, min_periods=w // 2).mean().to_numpy()  # noqa: E731
    last = np.arange(len(ll_tr)) * RPS + RPS - 1
    return dict(
        id=dash_id, is_real=True, title=title,
        note=f"Binance BTCUSDT perpetual ({desc}, t0 = {t0s} UTC); champion lgbm_{CHAMP_DAY}",
        t0=t0, warm=WARM_S, n=len(ll_tr), tau=float(tau_s),
        min_features=cfg["adapt"]["ks"]["min_features"], features=FEATURES,
        ks_thresholds=r(thr), ks_evals=log_tr.ks_evals,
        events=log_tr.events, versions=log_tr.versions,
        s=dict(
            extra_t=r(roll(ll_tr - ll_fr, 300)),
            extra_f=r(roll(ll_sc - ll_fr, 300)),
            ll_t=r(roll(ll_tr, 120)), ll_f=r(roll(ll_fr, 120)), ll_o=r(roll(ll_sc, 120)),
            surprise=r(log_tr.sec["minute_mean"]), model_wrong=r(log_tr.sec["model_wrong"], 0),
            input_alarm=r(log_tr.sec["input_alarm"], 0), low_trust=r(per_second(log_tr.low_trust.astype(float)), 2),
            version=r(per_second(log_tr.version_idx.astype(float)), 0),
            pt=[r(log_tr.P[last, k], 3) for k in range(3)],
            pf=[r(log_fr.P[last, k], 3) for k in range(3)],
            y=r(y[last], 0), mid=r(mid[last], 1),
        ),
    )


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    tpl = TEMPLATE.read_text(encoding="utf-8")
    cfg = yaml.safe_load(open("config/default.yaml", encoding="utf-8"))
    eps = [p.name for p in sorted(SRC.iterdir()) if (p / "triage_events.json").exists()]
    items: list[dict] = [build_episode(e) for e in eps]

    if MODEL.exists():
        calib = calibrate(CHAMP_DAY, lgb.Booster(model_file=str(MODEL)), cfg, source="tardis")
        for dash_id, ev_name, title in REAL_DASH_EVENTS:
            if (Path("data/features/chd") / f"{ev_name}.feather").exists():
                d = build_real_event(dash_id, ev_name, title, cfg, calib)
                if d is not None:
                    items.append(d)

    nav = [dict(id=d["id"], title=d["title"]) for d in items]
    for data in items:
        data["nav"] = nav
        html = tpl.replace("/*__DATA__*/null", json.dumps(data, separators=(",", ":")))
        out_p = OUT / f"{data['id']}.html"
        out_p.write_text(html, encoding="utf-8")
        print(f"{out_p}  ({len(html) / 1e6:.1f} MB)", flush=True)
    links = "\n".join(f'<li><a href="{d["id"]}.html">{d["title"]}</a></li>' for d in items)
    (OUT / "index.html").write_text(
        "<!doctype html><meta charset=utf-8><title>TRIAGE replays</title>"
        "<style>body{font:16px system-ui;margin:40px;max-width:720px;line-height:1.6}</style>"
        f"<h1>TRIAGE replay dashboard</h1><p>Self-contained replays (no server or internet needed).</p><ul>{links}</ul>",
        encoding="utf-8")


if __name__ == "__main__":
    main()

"""Build the TRIAGE v4 finals replay dashboard: one self-contained HTML file per episode
(no server, no internet, no extra packages — open results/dashboard/index.html in any browser).

    python -m triage.dashboard.build            # -> results/dashboard/<episode>.html + index.html

Showcases TRIAGE v4 (Fixed-Share 4-head bank + anti-anesthesia L1+/L2/L3) across:
  * 6 Real Binance event replays (Dec 9 FOMC & Dec 10 CPI with BOTH fresh Dec-1 and Nov-1
    champions, plus Nov 10 CPI and Dec 3 Crash)
  * 4 Synthetic dev regime-shift replays (covariate_splice, concept_invert, prior_shift,
    and transient_spike demonstrating automatic Calm Anchor rollback)
"""
from __future__ import annotations

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import yaml

from triage.adapt import Champion
from triage.data import load_features, time_split, xy
from triage.experts import ensure_stressed_head
from triage.experiments.injected import EPISODES, per_second
from triage.experiments.real_event_binance import EVENTS
from triage.experiments.trading_eval import calibrate_trading_thresholds
from triage.experiments.v4_dev_batch2 import DEV_DAYS, build_dev_transient_spike, episode_fwd_bps
from triage.features import FEATURES
from triage.models import row_log_loss
from triage.shifts import PRE_S, WARM_S, Episode, build, calibrate, calibrate_v4
from triage.stream import RPS, Policy, simulate

OUT = Path("results/dashboard")
SACRED_LOGS = Path("results/v4/sacred/binance_logs")
TEMPLATE = Path(__file__).with_name("template.html")

REAL_SPECS = [
    ("real_fomc_2026-12-09_fresh", "fomc_2026-12-09_champ1201", "fomc_2026-12-09", "2026-12-01",
     "Real Binance · FOMC decision (9 Dec 2026, fresh 8d champ)"),
    ("real_cpi_2026-12-10_fresh", "cpi_2026-12-10_champ1201", "cpi_2026-12-10", "2026-12-01",
     "Real Binance · US CPI release (10 Dec 2026, fresh 9d champ)"),
    ("real_fomc_2026-12-09", "fomc_2026-12-09", "fomc_2026-12-09", "2026-11-01",
     "Real Binance · FOMC decision (9 Dec 2026, 38d champ)"),
    ("real_cpi_2026-12-10", "cpi_2026-12-10", "cpi_2026-12-10", "2026-11-01",
     "Real Binance · US CPI release (10 Dec 2026, 39d champ)"),
    ("real_cpi_2026-11-10", "cpi_2026-11-10", "cpi_2026-11-10", "2026-11-01",
     "Real Binance · US CPI release (10 Nov 2026, 9d champ)"),
    ("real_crash_2026-12-03", "crash_2026-12-03", "crash_2026-12-03", "2026-11-01",
     "Real Binance · Market crash day 1 (3 Dec 2026, 700 bps)"),
]

SYNTH_SPECS = [
    ("covariate_splice", "Injected · Covariate shift: quiet day spliced into busy day"),
    ("concept_invert", "Injected · Concept shift: up and down swapped (anti-anesthesia)"),
    ("prior_shift", "Injected · Prior shift: 3× wider flat band (two-sided surprise)"),
    ("transient_spike", "Injected · Transient 10-min shock & automatic Calm rollback"),
]


def r(a, nd=4):
    arr = np.asarray(a, dtype=float)
    return [None if not np.isfinite(v) else round(float(v), nd) for v in arr]


def _cum_mm_saved_series(
    p_down_tr: np.ndarray, p_up_tr: np.ndarray, lt_tr: np.ndarray,
    p_down_fr: np.ndarray, p_up_fr: np.ndarray, lt_fr: np.ndarray,
    fwd_bps: np.ndarray, spread_bps: np.ndarray, theta_mm: float, t0: int,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Strictly causal post-t0 cumulative MM adverse-selection bps avoided vs frozen & naive."""
    n = len(fwd_bps)
    half_spr = 0.5 * np.maximum(spread_bps, 0.0)
    bid_loss = np.where(fwd_bps < -half_spr, half_spr + fwd_bps, 0.0)
    ask_loss = np.where(fwd_bps > half_spr, half_spr - fwd_bps, 0.0)
    naive_as = bid_loss + ask_loss

    tr_q_bid = (lt_tr < 0.5) & (p_down_tr <= theta_mm)
    tr_q_ask = (lt_tr < 0.5) & (p_up_tr <= theta_mm)
    tr_as = np.where(tr_q_bid, bid_loss, 0.0) + np.where(tr_q_ask, ask_loss, 0.0)

    fr_q_bid = (lt_fr < 0.5) & (p_down_fr <= theta_mm)
    fr_q_ask = (lt_fr < 0.5) & (p_up_fr <= theta_mm)
    fr_as = np.where(fr_q_bid, bid_loss, 0.0) + np.where(fr_q_ask, ask_loss, 0.0)

    diff_fr = np.zeros(n, dtype=np.float64)
    diff_nv = np.zeros(n, dtype=np.float64)
    diff_fr[t0:] = tr_as[t0:] - fr_as[t0:]
    diff_nv[t0:] = tr_as[t0:] - naive_as[t0:]
    cum_fr = np.cumsum(diff_fr)
    cum_nv = np.cumsum(diff_nv)
    return cum_fr, cum_nv, float(cum_nv[-1]) if n > 0 else 0.0


def build_real_from_logs(dash_id: str, log_name: str, title: str) -> dict | None:
    d = SACRED_LOGS / log_name
    if not (d / "triage_v4_combined_events.json").exists():
        print(f"SKIP {dash_id}: missing {d}")
        return None
    tr = pd.read_feather(d / "triage_v4_combined_seconds.feather")
    fr = pd.read_feather(d / "frozen_seconds.feather")
    sc = pd.read_feather(d / "scheduled_seconds.feather")
    ev = json.loads((d / "triage_v4_combined_events.json").read_text(encoding="utf-8"))
    t0 = int(ev["t0_s"])
    theta_mm = float(ev["theta_mm"])
    roll = lambda s, w: pd.Series(s).rolling(w, min_periods=w // 2).mean().to_numpy()  # noqa: E731

    cum_fr, cum_nv, total_nv = _cum_mm_saved_series(
        tr["p_down"].to_numpy(), tr["p_up"].to_numpy(), tr["low_trust"].to_numpy(),
        fr["p_down"].to_numpy(), fr["p_up"].to_numpy(), fr["low_trust"].to_numpy(),
        tr["fwd_bps"].to_numpy(), tr["spread_bps"].to_numpy(), theta_mm, t0,
    )
    return dict(
        id=dash_id, is_real=True, title=title, note=ev["note"],
        t0=t0, warm=int(ev["warm_s"]), n=len(tr),
        tau=float(ev["tau"]), theta_mm=theta_mm, mm_total_vs_naive=round(total_nv, 1),
        features=FEATURES, ks_thresholds=r(ev["ks_thresholds"]), ks_evals=ev["ks_evals"],
        events=ev["events"], versions=ev["versions"],
        s=dict(
            extra_t=r(roll(tr["ll"] - fr["ll"], 300)),
            extra_f=r(roll(sc["ll"] - fr["ll"], 300)),
            ll_t=r(roll(tr["ll"], 120)), ll_f=r(roll(fr["ll"], 120)), ll_o=r(roll(sc["ll"], 120)),
            surprise=r(tr["minute_mean"]),
            raw_surprise=r(tr["raw_minute_mean"]) if "raw_minute_mean" in tr else r(tr["minute_mean"]),
            model_wrong=r(tr["model_wrong"], 0),
            input_alarm=r(tr["input_alarm"], 0),
            low_trust=r(tr["low_trust"], 2),
            version=r(tr["version"], 0),
            w_calm=r(tr["w_calm"], 3),
            w_stressed=r(tr["w_stressed"], 3),
            w_adapted=r(tr["w_adapted"], 3),
            w_defensive=r(tr["w_defensive"], 3),
            cum_mm_vs_frozen=r(cum_fr, 1),
            cum_mm_vs_naive=r(cum_nv, 1),
            pt=[r(tr[c], 3) for c in ("p_down", "p_flat", "p_up")],
            pf=[r(fr[c], 3) for c in ("p_down", "p_flat", "p_up")],
            y=r(tr["y_last"], 0), mid=r(tr["mid"], 1),
        ),
    )


def build_synth_v4(ep_name: str, title: str, cfg: dict, stressed: Champion) -> dict:
    if ep_name == "transient_spike":
        ep = build_dev_transient_spike(cfg, spike_s=600)
    else:
        ep = build(ep_name, cfg=cfg, **EPISODES[ep_name])
    fwd = episode_fwd_bps(ep, cfg)
    spr = ep.X[:, FEATURES.index("spread_bps")]
    bp = f"results/models/lgbm_{ep.champion_day}.txt"
    b = lgb.Booster(model_file=bp)
    thr, tau_s, _, prior, _ = calibrate(ep.champion_day, b, cfg)
    v4c = calibrate_v4(ep.champion_day, b, cfg)
    sp = cfg["split"]
    _, va, _ = time_split(load_features("tardis", ep.champion_day), tuple(sp["fracs"]), sp["purge_ms"])
    Xv, _ = xy(va)
    theta_mm = calibrate_trading_thresholds(b.predict(Xv))["theta_mm"]

    log_fr = simulate(ep.X, ep.y, Champion(lgb.Booster(model_file=bp), train_prior=prior),
                      thr, tau_s, cfg, Policy("frozen", "frozen"))
    log_tr = simulate(ep.X, ep.y, Champion(lgb.Booster(model_file=bp), train_prior=prior),
                      thr, tau_s, cfg, Policy.v4_hedge("triage_v4_combined"),
                      v4_calib=v4c, stressed_head=stressed)
    n = len(log_tr.P)
    ll_fr = per_second(row_log_loss(ep.y[:n], log_fr.P.astype(np.float64)))
    ll_tr = per_second(row_log_loss(ep.y[:n], log_tr.P.astype(np.float64)))
    ll_or = per_second(row_log_loss(ep.y[:n], ep.oracle_P[:n].astype(np.float64)))
    roll = lambda a, w: pd.Series(a).rolling(w, min_periods=w // 2).mean().to_numpy()  # noqa: E731
    last = np.arange(len(ll_tr)) * RPS + RPS - 1

    lt_tr_s = per_second(log_tr.low_trust.astype(float))
    lt_fr_s = per_second(log_fr.low_trust.astype(float))
    cum_fr, cum_nv, total_nv = _cum_mm_saved_series(
        log_tr.P[last, 0], log_tr.P[last, 2], lt_tr_s,
        log_fr.P[last, 0], log_fr.P[last, 2], lt_fr_s,
        fwd[last], spr[last], theta_mm, ep.t0_s,
    )
    return dict(
        id=ep_name, is_real=False, title=title, note=ep.note,
        t0=ep.t0_s, warm=ep.warm_s, n=len(ll_tr),
        tau=float(tau_s), theta_mm=float(theta_mm), mm_total_vs_naive=round(total_nv, 1),
        features=FEATURES, ks_thresholds=r(thr), ks_evals=log_tr.ks_evals,
        events=log_tr.events, versions=log_tr.versions,
        s=dict(
            extra_t=r(roll(ll_tr - ll_or, 300)),
            extra_f=r(roll(ll_fr - ll_or, 300)),
            ll_t=r(roll(ll_tr, 120)), ll_f=r(roll(ll_fr, 120)), ll_o=r(roll(ll_or, 120)),
            surprise=r(log_tr.sec["minute_mean"]),
            raw_surprise=r(log_tr.sec["raw_minute_mean"]),
            model_wrong=r(log_tr.sec["model_wrong"], 0),
            input_alarm=r(log_tr.sec["input_alarm"], 0),
            low_trust=r(lt_tr_s, 2),
            version=r(per_second(log_tr.version_idx.astype(float)), 0),
            w_calm=r(log_tr.sec["w_calm"], 3),
            w_stressed=r(log_tr.sec["w_stressed"], 3),
            w_adapted=r(log_tr.sec["w_adapted"], 3),
            w_defensive=r(log_tr.sec["w_defensive"], 3),
            cum_mm_vs_frozen=r(cum_fr, 1),
            cum_mm_vs_naive=r(cum_nv, 1),
            pt=[r(log_tr.P[last, k], 3) for k in range(3)],
            pf=[r(log_fr.P[last, k], 3) for k in range(3)],
            y=r(ep.y[last], 0), mid=r(ep.mid[last], 1),
        ),
    )


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    # Remove broken/obsolete concept_shuffle.html link if present
    obsolete = OUT / "concept_shuffle.html"
    if obsolete.exists():
        obsolete.unlink()

    tpl = TEMPLATE.read_text(encoding="utf-8")
    cfg = yaml.safe_load(open("config/default.yaml", encoding="utf-8"))
    stressed, sdays = ensure_stressed_head("2026-08-01", cfg, source="tardis", exclude_days=DEV_DAYS)
    assert stressed is not None and all(d < "2026-08-01" for d in sdays)

    real_items: list[dict] = []
    for dash_id, log_name, _, _, title in REAL_SPECS:
        item = build_real_from_logs(dash_id, log_name, title)
        if item is not None:
            real_items.append(item)

    synth_items: list[dict] = [build_synth_v4(ep_name, title, cfg, stressed) for ep_name, title in SYNTH_SPECS]
    items = real_items + synth_items

    nav = [dict(id=d["id"], title=d["title"]) for d in items]
    for data in items:
        data["nav"] = nav
        html = tpl.replace("/*__DATA__*/null", json.dumps(data, separators=(",", ":")))
        out_p = OUT / f"{data['id']}.html"
        out_p.write_text(html, encoding="utf-8")
        print(f"{out_p}  ({len(html) / 1e6:.2f} MB)", flush=True)

    real_links = "\n".join(f'<li><a href="{d["id"]}.html">{d["title"]}</a></li>' for d in real_items)
    synth_links = "\n".join(f'<li><a href="{d["id"]}.html">{d["title"]}</a></li>' for d in synth_items)
    (OUT / "index.html").write_text(
        "<!doctype html><meta charset=utf-8><title>TRIAGE v4 Finals Replay Dashboard</title>"
        "<style>body{font:16px system-ui;margin:40px;max-width:780px;line-height:1.65;color:#111;background:#f9f9f7}"
        "h1{margin-bottom:4px}h2{margin-top:24px;font-size:18px;color:#2a78d6}"
        "p.sub{color:#555;margin-top:0}a{color:#1c5cab;text-decoration:none}a:hover{text-decoration:underline}</style>"
        "<h1>TRIAGE v4 — Finals Replay Dashboard</h1>"
        "<p class=sub>Self-contained offline HTML replays (no server or internet needed). "
        "Each replay shows Fixed-Share 4-head expert weights (Calm / Stressed / Adapted / Defensive), "
        "calibrated vs raw booster surprise, feature-family KS heatmaps, and cumulative passive "
        "Market-Maker adverse-selection bps saved vs frozen.</p>"
        f"<h2>Real Binance BTCUSDT Perpetual Events</h2><ul>{real_links}</ul>"
        f"<h2>Synthetic Regime Shifts &amp; Transient Rollback</h2><ul>{synth_links}</ul>",
        encoding="utf-8",
    )
    print(f"Updated {OUT / 'index.html'} with {len(items)} self-contained v4 replays.")


if __name__ == "__main__":
    main()

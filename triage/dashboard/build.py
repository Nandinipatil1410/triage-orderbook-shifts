"""Build the TRIAGE v4 offline replay terminal and Aurora Obsidian showcase (zero external CDNs).

    python -m triage.dashboard.build             # simulate -> results/dashboard/<episode>.html + index.html
    python -m triage.dashboard.build --restyle   # re-render pages from their embedded data (no simulation)

Generates 12 self-contained HTML replays (7 Real macro shocks across Binance & Bybit +
5 Controlled regime shifts including Unseen Dec-1 concept inversion & transient rollback)
plus an animated showcase landing page (Dark default + Light projector theme via L key).
Templates: template.html (replay terminal) and index_template.html (showcase).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import yaml

from triage.adapt import Champion
from triage.data import load_features, time_split, xy
from triage.experts import ensure_stressed_head
from triage.experiments.injected import per_second
from triage.experiments.real_event_bybit_dec import ensure_bybit_model
from triage.experiments.trading_eval import calibrate_trading_thresholds
from triage.experiments.v4_dev_batch2 import DEV_DAYS, build_dev_transient_spike, episode_fwd_bps
from triage.experiments.v4_sacred_eval import _real_stream_full, _tardis_fwd_bps
from triage.features import FEATURES
from triage.models import row_log_loss
from triage.shifts import PRE_S, WARM_S, build, calibrate, calibrate_v4
from triage.stream import RPS, Policy, simulate

OUT = Path("results/dashboard")
SACRED_LOGS = Path("results/v4/sacred/binance_logs")
TEMPLATE = Path(__file__).with_name("template.html")
INDEX_TEMPLATE = Path(__file__).with_name("index_template.html")

REAL_BINANCE_SPECS = [
    ("real_cpi_2026-12-10_fresh", "cpi_2026-12-10_champ1201",
     "Binance US CPI (10 Dec · Fresh 9d)",
     "US CPI release (13:30 UTC)", "lgbm_2026-12-01 (9d)", True),
    ("real_fomc_2026-12-09_fresh", "fomc_2026-12-09_champ1201",
     "Binance FOMC (9 Dec · Fresh 8d)",
     "FOMC decision (19:00 UTC)", "lgbm_2026-12-01 (8d)", False),
    ("real_fomc_2026-12-09", "fomc_2026-12-09",
     "Binance FOMC (9 Dec · 38d champ)",
     "FOMC decision (19:00 UTC)", "lgbm_2026-11-01 (38d)", False),
    ("real_cpi_2026-12-10", "cpi_2026-12-10",
     "Binance US CPI (10 Dec · 39d champ)",
     "US CPI release (13:30 UTC)", "lgbm_2026-11-01 (39d)", False),
    ("real_cpi_2026-11-10", "cpi_2026-11-10",
     "Binance US CPI (10 Nov · 9d champ)",
     "US CPI release (13:30 UTC)", "lgbm_2026-11-01 (9d)", False),
    ("real_crash_2026-12-03", "crash_2026-12-03",
     "Binance Crash Day 1 (3 Dec · 700 bps)",
     "Crash onset (09:00 UTC)", "lgbm_2026-11-01 (32d)", False),
]

SYNTH_SPECS = [
    ("unseen_invert", "concept_invert", "2026-12-01", None,
     "Unseen concept inversion (Dec 1)", "Concept inversion t0", "lgbm_2026-12-01"),
    ("concept_invert", "concept_invert", "2026-10-01", None,
     "Concept inversion (Oct 1 dev)", "Concept inversion t0", "lgbm_2026-10-01"),
    ("covariate_splice", "covariate_splice", "2026-08-01", "2026-09-01",
     "Covariate splice (quiet -> busy)", "Regime splice t0", "lgbm_2026-08-01"),
    ("prior_shift", "prior_shift", "2026-10-01", None,
     "Class-prior shift (3x flat band)", "Prior shift t0", "lgbm_2026-10-01"),
    ("transient_spike", "transient_spike", "2026-08-01", "2026-09-01",
     "Transient 10m shock & Calm rollback", "10m volatility spike t0", "lgbm_2026-08-01"),
]


def r(a, nd=4):
    arr = np.asarray(a, dtype=float)
    return [None if not np.isfinite(v) else round(float(v), nd) for v in arr]


def _mm_series(
    p_down_tr: np.ndarray, p_up_tr: np.ndarray, lt_tr: np.ndarray,
    p_down_fr: np.ndarray, p_up_fr: np.ndarray, lt_fr: np.ndarray,
    fwd_bps: np.ndarray, spread_bps: np.ndarray, theta_mm: float, t0: int,
) -> dict:
    """Strictly causal post-t0 passive Market-Maker adverse-selection & uptime series."""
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

    side_q = (tr_q_bid.astype(np.float64) + tr_q_ask.astype(np.float64)) * 0.5
    up_cum = np.full(n, np.nan, dtype=np.float64)
    if n > t0:
        c_q = np.cumsum(side_q[t0:])
        denom = np.arange(1, n - t0 + 1, dtype=np.float64)
        up_cum[t0:] = c_q / denom
        up_cum[:t0] = float(side_q[:t0].mean()) if t0 > 0 else 1.0
    final_up = float(side_q[t0:].mean()) if n > t0 else 1.0
    return dict(
        cum_fr=cum_fr,
        cum_nv=cum_nv,
        uptime_cum=up_cum,
        bid_loss=bid_loss,
        ask_loss=ask_loss,
        total_vs_fr=float(cum_fr[-1]) if n > 0 else 0.0,
        total_vs_nv=float(cum_nv[-1]) if n > 0 else 0.0,
        final_uptime=final_up,
    )


def _build_audit_and_pins(
    events: list[dict],
    t0: int,
    warm: int,
    t0_label: str,
    tau: float,
    w_calm: np.ndarray,
    w_stressed: np.ndarray,
    w_adapted: np.ndarray,
    w_defensive: np.ndarray,
    low_trust: np.ndarray,
) -> tuple[list[dict], list[dict]]:
    """Build crisp, executive decision-log entries (hiding blocked GUARD/REJ/pre-KS noise by default)."""
    audit: list[dict] = []
    pins: list[dict] = []

    audit.append(dict(s=int(t0), tag="Shock", cls="shock", msg=t0_label, blocked=False))

    seen = {"input_alarm": set(), "model_wrong": set()}
    for e in events:
        k = e.get("kind")
        if k in seen:
            seen[k].add(int(e["second"]))

    for e in events:
        s = int(e["second"])
        if s < warm:
            continue
        k = e.get("kind")
        if k in seen and (s - 60) in seen[k]:
            continue
        if k == "input_alarm":
            nf = e.get("n_families", e.get("n_features", 0))
            unit = "feature families" if ("n_families" in e or nf <= 5) else "features"
            audit.append(dict(s=s, tag="KS", cls="rej", msg=f"Input shift ({nf} {unit} > thresh)", blocked=True))
        elif k == "model_wrong":
            mm = e.get("minute_mean")
            extra = " (L1 anesthesia)" if e.get("l1_anesthesia") else ""
            if mm is not None and mm > tau:
                msg = f"Surprise {mm:.3f} > tau {tau:.3f}{extra}"
            elif mm is not None:
                msg = f"Raw/skill alert (cal {mm:.3f} masked; tau {tau:.3f})"
            else:
                msg = f"Model-wrong alert{extra}"
            audit.append(dict(s=s, tag="Model", cls="trust", msg=msg, blocked=(s < t0)))
        elif k == "l1_reject":
            c_ho = e.get("ll_champion_ho")
            n_ho = e.get("ll_candidate_ho")
            msg = (f"L1+ guard blocked recal ({c_ho:.3f} vs {n_ho:.3f})"
                   if (c_ho is not None and n_ho is not None) else "L1+ holdout guard blocked recal")
            audit.append(dict(s=s, tag="Guard", cls="rej", msg=msg, blocked=True))
        elif k == "promote":
            lv = int(e.get("level", 1))
            ver = e.get("version", "")
            if lv == 1:
                T_val = e.get("T", 1.0)
                esc = " -> escalating" if e.get("l1_anesthesia") else ""
                audit.append(dict(s=s, tag="L1+", cls="ok", msg=f"Recalibrated T={T_val:.2f}{esc} ({ver})", blocked=(s < t0)))
                pins.append(dict(s=s, level=1, kind="promote", label="L1+"))
            else:
                llc = e.get("ll_champion")
                lln = e.get("ll_candidate")
                pct = ((lln - llc) / max(llc, 1e-6) * 100.0) if (llc is not None and lln is not None) else 0.0
                msg = (f"Promoted {ver}: shadow LL {llc:.3f} -> {lln:.3f} ({pct:+.1f}%)"
                       if (llc is not None and lln is not None) else f"Promoted L{lv} ({ver})")
                audit.append(dict(s=s, tag=f"L{lv}", cls="ok", msg=msg, blocked=False))
                pins.append(dict(s=s, level=lv, kind="promote", label=f"L{lv}"))
        elif k == "reject":
            lv = int(e.get("level", 2))
            llc = e.get("ll_champion")
            lln = e.get("ll_candidate")
            rd = e.get("max_recall_drop")
            msg = (f"Gate rejected L{lv} (LL {llc:.3f} -> {lln:.3f}, rec drop {rd:.2f})"
                   if (llc is not None and lln is not None and rd is not None) else f"Shadow gate rejected L{lv}")
            audit.append(dict(s=s, tag="Gate rej", cls="rej", msg=msg, blocked=True))
            pins.append(dict(s=s, level=lv, kind="reject", label=f"xL{lv}"))
        elif k == "l3_budget_exhausted":
            audit.append(dict(s=s, tag="Cap", cls="rej", msg="L3 skipped: hourly budget reached", blocked=True))

    # Fast-path Fixed-Share Hedge regime transitions (executive milestones, well-spaced cooldowns)
    n = len(w_calm)
    last_ts = {"stressed": -999, "defensive": -999, "adapted": -999, "calm": -999, "trust": -999}
    was_calm_low = False
    for s in range(max(warm + 5, t0), n):
        prev_s = max(warm, s - 60)
        if w_calm[s] < 0.35:
            was_calm_low = True

        if w_stressed[s] >= 0.50 and w_stressed[prev_s] < 0.30 and (s - last_ts["stressed"] >= 480):
            audit.append(dict(
                s=s, tag="Hedge", cls="hedge", blocked=False,
                msg=f"Stressed head {int(round(w_stressed[prev_s]*100))}% -> {int(round(w_stressed[s]*100))}%",
            ))
            last_ts["stressed"] = s

        if w_defensive[s] >= 0.45 and w_defensive[prev_s] < 0.25 and (s - last_ts["defensive"] >= 480):
            audit.append(dict(
                s=s, tag="Hedge", cls="trust", blocked=False,
                msg=f"Defensive shield {int(round(w_defensive[prev_s]*100))}% -> {int(round(w_defensive[s]*100))}%",
            ))
            last_ts["defensive"] = s

        if s >= t0 + 60 and w_adapted[s] >= 0.55 and w_adapted[prev_s] < 0.35 and (s - last_ts["adapted"] >= 480):
            audit.append(dict(
                s=s, tag="Adapt", cls="ok", blocked=False,
                msg=f"Adapted head {int(round(w_adapted[prev_s]*100))}% -> {int(round(w_adapted[s]*100))}%",
            ))
            last_ts["adapted"] = s

        if s >= t0 + 120 and was_calm_low and w_calm[s] >= 0.55 and w_calm[prev_s] < 0.38 and (s - last_ts["calm"] >= 480):
            audit.append(dict(
                s=s, tag="Calm", cls="calm", blocked=False,
                msg=f"Calm anchor restored ({int(round(w_calm[s]*100))}%)",
            ))
            last_ts["calm"] = s
            was_calm_low = False

        if low_trust[s] > 0.5 and low_trust[s - 1] <= 0.5 and (s - last_ts["trust"] >= 600):
            audit.append(dict(
                s=s, tag="Trust", cls="trust", blocked=False,
                msg=f"Low-trust guard active (def {int(round(w_defensive[s]*100))}%)",
            ))
            last_ts["trust"] = s

    audit.sort(key=lambda x: x["s"])
    pins.sort(key=lambda x: x["s"])
    return audit, pins


def build_real_binance_from_logs(
    dash_id: str, log_name: str, short_title: str, t0_label: str, champ_label: str, is_primary: bool,
) -> dict | None:
    d = SACRED_LOGS / log_name
    if not (d / "triage_v4_combined_events.json").exists():
        print(f"SKIP {dash_id}: missing {d}")
        return None
    tr = pd.read_feather(d / "triage_v4_combined_seconds.feather")
    fr = pd.read_feather(d / "frozen_seconds.feather")
    sc = pd.read_feather(d / "scheduled_seconds.feather")
    ev = json.loads((d / "triage_v4_combined_events.json").read_text(encoding="utf-8"))
    t0 = int(ev["t0_s"])
    warm = int(ev["warm_s"])
    theta_mm = float(ev["theta_mm"])
    roll = lambda s, w: pd.Series(s).rolling(w, min_periods=w // 2).mean().to_numpy()  # noqa: E731

    ll_tr = tr["ll"].to_numpy(np.float64)
    ll_fr = fr["ll"].to_numpy(np.float64)
    ll_sc = sc["ll"].to_numpy(np.float64)
    w_c = tr["w_calm"].to_numpy(np.float64)
    w_s = tr["w_stressed"].to_numpy(np.float64)
    w_a = tr["w_adapted"].to_numpy(np.float64)
    w_d = tr["w_defensive"].to_numpy(np.float64)
    lt_tr = tr["low_trust"].to_numpy(np.float64)
    lt_fr = fr["low_trust"].to_numpy(np.float64)

    mm = _mm_series(
        tr["p_down"].to_numpy(), tr["p_up"].to_numpy(), lt_tr,
        fr["p_down"].to_numpy(), fr["p_up"].to_numpy(), lt_fr,
        tr["fwd_bps"].to_numpy(), tr["spread_bps"].to_numpy(), theta_mm, t0,
    )
    audit, pins = _build_audit_and_pins(ev["events"], t0, warm, t0_label, float(ev["tau"]), w_c, w_s, w_a, w_d, lt_tr)

    summary = dict(
        v4_10m_vs_fr=round(float((ll_tr[t0:t0 + 600] - ll_fr[t0:t0 + 600]).mean()), 4),
        v4_60m_vs_fr=round(float((ll_tr[t0:] - ll_fr[t0:]).mean()), 4),
        v4_ll10=round(float(ll_tr[t0:t0 + 600].mean()), 4),
        fr_ll10=round(float(ll_fr[t0:t0 + 600].mean()), 4),
        v4_ll60=round(float(ll_tr[t0:].mean()), 4),
        fr_ll60=round(float(ll_fr[t0:].mean()), 4),
        mm_saved_vs_fr=round(mm["total_vs_fr"], 1),
        mm_saved_vs_nv=round(mm["total_vs_nv"], 1),
        mm_uptime=round(mm["final_uptime"], 4),
    )

    return dict(
        id=dash_id, group="Real macro shocks", is_real=True, is_primary=is_primary,
        short_title=short_title, title=short_title, champ_label=champ_label,
        t0_label=t0_label, note=ev["note"],
        t0=t0, warm=warm, n=len(tr),
        tau=float(ev["tau"]), theta_mm=theta_mm,
        summary=summary, audit=audit, pins=pins,
        s=dict(
            extra_t=r(roll(ll_tr - ll_fr, 300)),
            extra_f=r(roll(ll_sc - ll_fr, 300)),
            ll_t=r(roll(ll_tr, 120)),
            ll_f=r(roll(ll_fr, 120)),
            ll_o=r(roll(ll_sc, 120)),
            surprise=r(tr["minute_mean"]),
            raw_surprise=r(tr["raw_minute_mean"]) if "raw_minute_mean" in tr else r(tr["minute_mean"]),
            low_trust=r(lt_tr, 2),
            w_calm=r(w_c, 3),
            w_stressed=r(w_s, 3),
            w_adapted=r(w_a, 3),
            w_defensive=r(w_d, 3),
            cum_mm_vs_frozen=r(mm["cum_fr"], 1),
            cum_mm_vs_naive=r(mm["cum_nv"], 1),
            mm_uptime_cum=r(mm["uptime_cum"], 3),
            mm_bl=r(mm["bid_loss"], 2),
            mm_al=r(mm["ask_loss"], 2),
            low_trust_fr=r(lt_fr, 2),
            mid=r(tr["mid"].to_numpy(np.float64), 1),
            pt=[r(tr["p_down"].to_numpy(), 3), r(tr["p_flat"].to_numpy(), 3), r(tr["p_up"].to_numpy(), 3)],
            pf=[r(fr["p_down"].to_numpy(), 3), r(fr["p_flat"].to_numpy(), 3), r(fr["p_up"].to_numpy(), 3)],
        ),
    )


def build_bybit_fresh_1d(cfg: dict) -> dict | None:
    """Bybit Dec 10 US CPI with realistic fresh 1-day-old champion (frozen v4 config, zero tuning)."""
    mp = ensure_bybit_model("2026-12-09", cfg)
    data, err = _real_stream_full("bybit", "2026-12-10", pd.Timestamp("2026-12-10 13:30:00"))
    if err:
        print(f"SKIP real_bybit_cpi_2026-12-10_1d: {err}")
        return None
    X, y, mid, fwd, _ = data
    spr = X[:, FEATURES.index("spread_bps")]
    b = lgb.Booster(model_file=str(mp))
    thr, tau_s, _, prior, _ = calibrate("2026-12-09", b, cfg, source="bybit")
    v4c = calibrate_v4("2026-12-09", b, cfg, source="bybit")
    sp = cfg["split"]
    _, va, _ = time_split(load_features("bybit", "2026-12-09"), tuple(sp["fracs"]), sp["purge_ms"])
    Xv, _ = xy(va)
    theta_mm = calibrate_trading_thresholds(b.predict(Xv))["theta_mm"]
    stressed, sdays = ensure_stressed_head("2026-12-09", cfg, source="tardis", exclude_days=DEV_DAYS)
    assert stressed is not None and all(d < "2026-12-09" for d in sdays)

    log_fr = simulate(X, y, Champion(lgb.Booster(model_file=str(mp)), train_prior=prior),
                      thr, tau_s, cfg, Policy("frozen", "frozen"))
    log_sc = simulate(X, y, Champion(lgb.Booster(model_file=str(mp)), train_prior=prior),
                      thr, tau_s, cfg, Policy("scheduled", "scheduled"))
    log_tr = simulate(X, y, Champion(lgb.Booster(model_file=str(mp)), train_prior=prior),
                      thr, tau_s, cfg, Policy.v4_hedge("triage_v4_combined"),
                      v4_calib=v4c, stressed_head=stressed)

    n = len(log_tr.P)
    t0 = WARM_S + PRE_S
    ll_fr = per_second(row_log_loss(y[:n], log_fr.P.astype(np.float64)))
    ll_sc = per_second(row_log_loss(y[:n], log_sc.P.astype(np.float64)))
    ll_tr = per_second(row_log_loss(y[:n], log_tr.P.astype(np.float64)))
    roll = lambda a, w: pd.Series(a).rolling(w, min_periods=w // 2).mean().to_numpy()  # noqa: E731
    last = np.arange(len(ll_tr)) * RPS + RPS - 1

    w_c = log_tr.sec["w_calm"]
    w_s = log_tr.sec["w_stressed"]
    w_a = log_tr.sec["w_adapted"]
    w_d = log_tr.sec["w_defensive"]
    lt_tr = per_second(log_tr.low_trust.astype(float))
    lt_fr = per_second(log_fr.low_trust.astype(float))

    mm = _mm_series(
        log_tr.P[last, 0], log_tr.P[last, 2], lt_tr,
        log_fr.P[last, 0], log_fr.P[last, 2], lt_fr,
        fwd[last], spr[last], theta_mm, t0,
    )
    t0_label = "US CPI release (Bybit 13:30 UTC)"
    audit, pins = _build_audit_and_pins(log_tr.events, t0, WARM_S, t0_label, float(tau_s), w_c, w_s, w_a, w_d, lt_tr)

    summary = dict(
        v4_10m_vs_fr=round(float((ll_tr[t0:t0 + 600] - ll_fr[t0:t0 + 600]).mean()), 4),
        v4_60m_vs_fr=round(float((ll_tr[t0:] - ll_fr[t0:]).mean()), 4),
        v4_ll10=round(float(ll_tr[t0:t0 + 600].mean()), 4),
        fr_ll10=round(float(ll_fr[t0:t0 + 600].mean()), 4),
        v4_ll60=round(float(ll_tr[t0:].mean()), 4),
        fr_ll60=round(float(ll_fr[t0:].mean()), 4),
        mm_saved_vs_fr=round(mm["total_vs_fr"], 1),
        mm_saved_vs_nv=round(mm["total_vs_nv"], 1),
        mm_uptime=round(mm["final_uptime"], 4),
    )

    return dict(
        id="real_bybit_cpi_2026-12-10_1d", group="Real macro shocks", is_real=True, is_primary=True,
        short_title="Bybit US CPI (10 Dec · Fresh 1d)",
        title="Bybit US CPI (10 Dec · Fresh 1d)",
        champ_label="bybit_2026-12-09 (1d)",
        t0_label=t0_label,
        note="Bybit BTCUSDT perpetual US CPI release (10 Dec 2026 13:30 UTC · fresh 1d champion)",
        t0=t0, warm=WARM_S, n=len(ll_tr),
        tau=float(tau_s), theta_mm=float(theta_mm),
        summary=summary, audit=audit, pins=pins,
        s=dict(
            extra_t=r(roll(ll_tr - ll_fr, 300)),
            extra_f=r(roll(ll_sc - ll_fr, 300)),
            ll_t=r(roll(ll_tr, 120)),
            ll_f=r(roll(ll_fr, 120)),
            ll_o=r(roll(ll_sc, 120)),
            surprise=r(log_tr.sec["minute_mean"]),
            raw_surprise=r(log_tr.sec["raw_minute_mean"]),
            low_trust=r(lt_tr, 2),
            w_calm=r(w_c, 3),
            w_stressed=r(w_s, 3),
            w_adapted=r(w_a, 3),
            w_defensive=r(w_d, 3),
            cum_mm_vs_frozen=r(mm["cum_fr"], 1),
            cum_mm_vs_naive=r(mm["cum_nv"], 1),
            mm_uptime_cum=r(mm["uptime_cum"], 3),
            mm_bl=r(mm["bid_loss"], 2),
            mm_al=r(mm["ask_loss"], 2),
            low_trust_fr=r(lt_fr, 2),
            mid=r(mid[last], 1),
            pt=[r(log_tr.P[last, 0], 3), r(log_tr.P[last, 1], 3), r(log_tr.P[last, 2], 3)],
            pf=[r(log_fr.P[last, 0], 3), r(log_fr.P[last, 1], 3), r(log_fr.P[last, 2], 3)],
        ),
    )


def build_synth_v4(
    dash_id: str, kind: str, day_a: str, day_b: str | None,
    short_title: str, t0_label: str, champ_label: str, cfg: dict,
) -> dict:
    if kind == "transient_spike":
        ep = build_dev_transient_spike(cfg, spike_s=600)
        fwd = episode_fwd_bps(ep, cfg)
        target_day = "2026-08-01"
    else:
        ep = build(kind, day_a, cfg, day_b)
        fwd = _tardis_fwd_bps(kind, day_a, day_b, ep.t0_s, len(ep.y), cfg)
        target_day = min(day_a, day_b) if day_b else day_a

    spr = ep.X[:, FEATURES.index("spread_bps")]
    bp = f"results/models/lgbm_{ep.champion_day}.txt"
    b = lgb.Booster(model_file=bp)
    thr, tau_s, _, prior, _ = calibrate(ep.champion_day, b, cfg)
    v4c = calibrate_v4(ep.champion_day, b, cfg)
    sp = cfg["split"]
    _, va, _ = time_split(load_features("tardis", ep.champion_day), tuple(sp["fracs"]), sp["purge_ms"])
    Xv, _ = xy(va)
    theta_mm = calibrate_trading_thresholds(b.predict(Xv))["theta_mm"]
    stressed, sdays = ensure_stressed_head(target_day, cfg, source="tardis", exclude_days=DEV_DAYS)
    assert stressed is not None and all(d < target_day for d in sdays)

    log_fr = simulate(ep.X, ep.y, Champion(lgb.Booster(model_file=bp), train_prior=prior),
                      thr, tau_s, cfg, Policy("frozen", "frozen"))
    log_tr = simulate(ep.X, ep.y, Champion(lgb.Booster(model_file=bp), train_prior=prior),
                      thr, tau_s, cfg, Policy.v4_hedge("triage_v4_combined"),
                      v4_calib=v4c, stressed_head=stressed)

    n = len(log_tr.P)
    t0 = ep.t0_s
    ll_fr = per_second(row_log_loss(ep.y[:n], log_fr.P.astype(np.float64)))
    ll_tr = per_second(row_log_loss(ep.y[:n], log_tr.P.astype(np.float64)))
    ll_or = per_second(row_log_loss(ep.y[:n], ep.oracle_P[:n].astype(np.float64)))
    roll = lambda a, w: pd.Series(a).rolling(w, min_periods=w // 2).mean().to_numpy()  # noqa: E731
    last = np.arange(len(ll_tr)) * RPS + RPS - 1

    w_c = log_tr.sec["w_calm"]
    w_s = log_tr.sec["w_stressed"]
    w_a = log_tr.sec["w_adapted"]
    w_d = log_tr.sec["w_defensive"]
    lt_tr = per_second(log_tr.low_trust.astype(float))
    lt_fr = per_second(log_fr.low_trust.astype(float))

    mm = _mm_series(
        log_tr.P[last, 0], log_tr.P[last, 2], lt_tr,
        log_fr.P[last, 0], log_fr.P[last, 2], lt_fr,
        fwd[last], spr[last], theta_mm, t0,
    )
    audit, pins = _build_audit_and_pins(log_tr.events, t0, ep.warm_s, t0_label, float(tau_s), w_c, w_s, w_a, w_d, lt_tr)

    ex_tr = ll_tr - ll_or
    ex_fr = ll_fr - ll_or
    summary = dict(
        v4_ex10=round(float(ex_tr[t0:t0 + 600].mean()), 4),
        fr_ex10=round(float(ex_fr[t0:t0 + 600].mean()), 4),
        v4_ex60=round(float(ex_tr[t0:].mean()), 4),
        fr_ex60=round(float(ex_fr[t0:].mean()), 4),
        mm_saved_vs_fr=round(mm["total_vs_fr"], 1),
        mm_saved_vs_nv=round(mm["total_vs_nv"], 1),
        mm_uptime=round(mm["final_uptime"], 4),
    )

    return dict(
        id=dash_id, group="Controlled regime shifts", is_real=False, is_primary=True,
        short_title=short_title, title=short_title, champ_label=champ_label,
        t0_label=t0_label, note=ep.note,
        t0=t0, warm=ep.warm_s, n=len(ll_tr),
        tau=float(tau_s), theta_mm=float(theta_mm),
        summary=summary, audit=audit, pins=pins,
        s=dict(
            extra_t=r(roll(ex_tr, 300)),
            extra_f=r(roll(ex_fr, 300)),
            ll_t=r(roll(ll_tr, 120)),
            ll_f=r(roll(ll_fr, 120)),
            ll_o=r(roll(ll_or, 120)),
            surprise=r(log_tr.sec["minute_mean"]),
            raw_surprise=r(log_tr.sec["raw_minute_mean"]),
            low_trust=r(lt_tr, 2),
            w_calm=r(w_c, 3),
            w_stressed=r(w_s, 3),
            w_adapted=r(w_a, 3),
            w_defensive=r(w_d, 3),
            cum_mm_vs_frozen=r(mm["cum_fr"], 1),
            cum_mm_vs_naive=r(mm["cum_nv"], 1),
            mm_uptime_cum=r(mm["uptime_cum"], 3),
            mm_bl=r(mm["bid_loss"], 2),
            mm_al=r(mm["ask_loss"], 2),
            low_trust_fr=r(lt_fr, 2),
            mid=r(ep.mid[last], 1) if ep.mid is not None else [None] * len(ll_tr),
            pt=[r(log_tr.P[last, 0], 3), r(log_tr.P[last, 1], 3), r(log_tr.P[last, 2], 3)],
            pf=[r(log_fr.P[last, 0], 3), r(log_fr.P[last, 1], 3), r(log_fr.P[last, 2], 3)],
        ),
    )


def _signed(v: float, spec: str) -> str:
    """Format a number with a typographic minus sign for display."""
    return format(v, spec).replace("-", "−")


def _mini_spark_svg(d: dict, w: int = 116, h: int = 28, detailed: bool = False, uid: str = "s") -> str:
    """Render an offline inline SVG sparkline from an episode's real TRIAGE v4 vs Frozen trajectory.

    The TRIAGE path carries pathLength=1 so the showcase can draw it in with a dash-offset transition.
    """
    s = d["s"]
    start = int(d["warm"])
    n = int(d["n"])
    t0 = int(d["t0"])
    is_real = bool(d["is_real"])
    tri_raw = s["extra_t"]
    ref_raw = [0.0] * n if is_real else s["extra_f"]

    k = 96 if detailed else 60
    idxs = np.linspace(start, n - 1, k).astype(int)
    vals_t = [tri_raw[i] for i in idxs]
    vals_r = [ref_raw[i] for i in idxs]
    finite = [v for v in (vals_t + vals_r) if v is not None and np.isfinite(v)]
    if not finite:
        return f'<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}"></svg>'

    lo = min(min(finite), 0.0)
    hi = max(max(finite), 0.01)
    span = (hi - lo) or 0.05
    lo -= span * 0.12
    hi += span * (0.22 if detailed else 0.14)
    pad_x = 4.0 if detailed else 2.0
    pad_y = 6.0 if detailed else 3.0

    def fx(idx_val: float) -> float:
        return pad_x + (idx_val - start) / max(n - 1 - start, 1) * (w - 2 * pad_x)

    def fy(val: float) -> float:
        return h - pad_y - (val - lo) / (hi - lo) * (h - 2 * pad_y)

    t_pts, r_pts = [], []
    for i, vt, vr in zip(idxs, vals_t, vals_r):
        xx = fx(float(i))
        if vt is not None and np.isfinite(vt):
            t_pts.append((xx, fy(float(vt)), float(vt), float(vr) if (vr is not None and np.isfinite(vr)) else None))
        if vr is not None and np.isfinite(vr):
            r_pts.append((xx, fy(float(vr))))

    def to_path(pts):
        if not pts:
            return ""
        return "M" + "L".join(f"{px:.1f},{py:.1f}" for px, py in pts)

    # Error-savings ribbon wherever tri < ref
    rib_paths = []
    seg = []
    for xx, yt, vt, vr in t_pts:
        if vr is not None and vt < vr:
            seg.append((xx, fy(vr), yt))
        else:
            if len(seg) >= 2:
                top_s = "M" + "L".join(f"{p[0]:.1f},{p[1]:.1f}" for p in seg)
                bot_s = "L" + "L".join(f"{p[0]:.1f},{p[2]:.1f}" for p in reversed(seg))
                rib_paths.append(top_s + bot_s + "Z")
            seg = []
    if len(seg) >= 2:
        top_s = "M" + "L".join(f"{p[0]:.1f},{p[1]:.1f}" for p in seg)
        bot_s = "L" + "L".join(f"{p[0]:.1f},{p[2]:.1f}" for p in reversed(seg))
        rib_paths.append(top_s + bot_s + "Z")

    x_t0 = fx(float(t0))
    y_zero = fy(0.0)
    tri_d = to_path([(p[0], p[1]) for p in t_pts])
    ref_d = to_path(r_pts)
    gid = f"sg-{uid}"
    defs = (
        f'<defs><linearGradient id="{gid}" gradientUnits="userSpaceOnUse" x1="0" y1="0" x2="{w}" y2="0">'
        f'<stop offset="0" style="stop-color:var(--triage)"/>'
        f'<stop offset="1" style="stop-color:var(--cyan)"/></linearGradient></defs>'
    )
    ribs = "".join(f'<path class="rib" d="{rp}" fill="var(--triage)" fill-opacity="0.18"/>' for rp in rib_paths)

    extra = ""
    if detailed:
        extra = (
            f'<rect x="{x_t0:.1f}" y="2" width="{max(2.0, fx(float(min(n - 1, t0 + 600))) - x_t0):.1f}" '
            f'height="{h - 4}" fill="var(--stressed)" fill-opacity="0.07"/>'
            f'<line x1="{pad_x}" x2="{w - pad_x}" y1="{y_zero:.1f}" y2="{y_zero:.1f}" '
            f'stroke="var(--border-strong)" stroke-width="0.9"/>'
            f'<text x="{x_t0 + 5:.1f}" y="12" fill="var(--stressed-ink)" '
            f'style="font:700 9.5px/1 Cascadia Mono,Consolas,monospace;letter-spacing:.06em">t0</text>'
        )
    end_dot = ""
    glow = ""
    if t_pts:
        ex, ey = t_pts[-1][0], t_pts[-1][1]
        end_dot = f'<circle class="end" cx="{ex:.1f}" cy="{ey:.1f}" r="{3.2 if detailed else 2.2}" fill="var(--cyan)"/>'
        if detailed:
            glow = (f'<path class="ref" d="{tri_d}" fill="none" stroke="var(--triage)" stroke-width="7" '
                    f'stroke-opacity="0.10" stroke-linejoin="round" stroke-linecap="round"/>')

    return (
        f'<svg class="spark-svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
        f'preserveAspectRatio="none" aria-hidden="true">'
        f'{defs}{extra}'
        f'<line x1="{x_t0:.1f}" x2="{x_t0:.1f}" y1="2" y2="{h - 2}" '
        f'stroke="var(--stressed)" stroke-width="1.1" stroke-dasharray="2.5 2" opacity="0.85"/>'
        f'{ribs}'
        f'<path class="ref" d="{ref_d}" fill="none" stroke="var(--frozen)" '
        f'stroke-width="{1.25 if detailed else 1.0}" stroke-dasharray="3 2.5"/>'
        f'{glow}'
        f'<path class="tri" pathLength="1" d="{tri_d}" fill="none" stroke="url(#{gid})" '
        f'stroke-width="{2.2 if detailed else 1.6}" stroke-linejoin="round" stroke-linecap="round"/>'
        f'{end_dot}'
        f'</svg>'
    )


def _hero_preview_payload(d: dict, tab_label: str, caption: str) -> dict:
    """Compact ~120-point real-data trajectory payload for the interactive Hero live monitor."""
    s = d["s"]
    start = int(d["warm"])
    n = int(d["n"])
    t0 = int(d["t0"])
    is_real = bool(d["is_real"])
    sm = d["summary"]

    # 15s smoothing on weights so hero regime waves flow cleanly
    ws_arr = []
    for k in ("w_calm", "w_stressed", "w_adapted", "w_defensive"):
        a = np.asarray([0.0 if v is None else float(v) for v in s[k]], dtype=np.float64)
        ws_arr.append(pd.Series(a).rolling(15, min_periods=1).mean().to_numpy())
    tot = np.maximum(ws_arr[0] + ws_arr[1] + ws_arr[2] + ws_arr[3], 1e-9)
    ws_arr = [a / tot for a in ws_arr]

    m = 120
    idxs = np.linspace(start, n - 1, m).astype(int)
    tri_raw = s["extra_t"]
    ref_raw = [0.0] * n if is_real else s["extra_f"]
    mm_raw = s["cum_mm_vs_frozen"]

    def pick(arr, nd=4):
        out = []
        for i in idxs:
            v = arr[i]
            out.append(None if (v is None or not np.isfinite(v)) else round(float(v), nd))
        return out

    t0_frac = (t0 - start) / max(n - 1 - start, 1) * (m - 1)
    pins = []
    for p in d.get("pins", []):
        if p.get("kind") == "promote" and p.get("level", 1) >= 2:
            pf = (p["s"] - start) / max(n - 1 - start, 1) * (m - 1)
            pins.append(dict(idx=round(pf, 1), label=p["label"]))

    if is_real:
        stat10 = f'{sm["v4_10m_vs_fr"]:+.4f} vs fr'
        stat60 = f'{sm["v4_60m_vs_fr"]:+.4f} vs fr'
    else:
        r10 = (1.0 - sm["v4_ex10"] / sm["fr_ex10"]) * 100.0 if sm["fr_ex10"] > 1e-6 else 0.0
        r60 = (1.0 - sm["v4_ex60"] / sm["fr_ex60"]) * 100.0 if sm["fr_ex60"] > 1e-6 else 0.0
        stat10 = f'{-r10:+.0f}% extra LL'
        stat60 = f'{-r60:+.0f}% extra LL'

    return dict(
        id=d["id"],
        tab=tab_label,
        title=d["short_title"],
        caption=caption,
        is_real=is_real,
        t0_short="CPI t0" if is_real else "Invert t0",
        t0_idx=round(t0_frac, 2),
        t=[int(i - t0) for i in idxs],
        tri=pick(tri_raw, 4),
        ref=pick(ref_raw, 4),
        wc=pick(ws_arr[0], 3),
        ws=pick(ws_arr[1], 3),
        wa=pick(ws_arr[2], 3),
        wd=pick(ws_arr[3], 3),
        mm=pick(mm_raw, 1),
        pins=pins,
        stat10=stat10,
        stat60=stat60,
        mm_total=f'{sm["mm_saved_vs_fr"]:+.1f} bps',
        uptime=f'{sm["mm_uptime"] * 100:.1f}%',
    )


def _render_index(items: list[dict]) -> str:
    """Render the Aurora Obsidian showcase landing page (100% offline, zero CDNs)."""
    by_id = {d["id"]: d for d in items}
    spot1 = by_id.get("real_cpi_2026-12-10_fresh", items[0])
    spot2 = by_id.get("unseen_invert", by_id.get("concept_invert", items[-1]))

    primary_items = [d for d in items if d.get("is_primary", True)]
    stress_items = [d for d in items if not d.get("is_primary", True)]

    def fmt_rows(subset: list[dict]) -> str:
        out = []
        for k, d in enumerate(subset):
            sm = d["summary"]
            if d["is_real"]:
                v10 = sm["v4_10m_vs_fr"]
                c10 = (f'<span class="{"pos" if v10 <= 0 else "neg"}">{_signed(v10, "+.4f")}</span>'
                       f'<span class="dim">vs frozen</span>')
            else:
                red10 = (1.0 - sm["v4_ex10"] / sm["fr_ex10"]) * 100.0 if sm["fr_ex10"] > 1e-6 else 0.0
                c10 = (f'<span class="{"pos" if red10 >= 0 else "neg"}">{_signed(-red10, "+.0f")}%</span>'
                       f'<span class="dim">extra LL</span>')
            mm_v = sm["mm_saved_vs_fr"]
            mm_cls = "pos" if mm_v >= 0 else "neg"
            up_pct = sm["mm_uptime"] * 100.0
            spark = _mini_spark_svg(d, w=132, h=30, detailed=False, uid=f'{d["id"]}-row')
            tag = '<span class="tag real">Real</span>' if d["is_real"] else '<span class="tag ctrl">Controlled</span>'
            out.append(
                f'<tr style="--k:{k}" data-href="{d["id"]}.html">'
                f'<td class="ep"><a href="{d["id"]}.html"><span class="ep-t">{d["short_title"]}</span>{tag}</a>'
                f'<div class="ep-sub mono">{d["champ_label"]}</div></td>'
                f'<td class="spark-cell">{spark}</td>'
                f'<td class="mono">{c10}</td>'
                f'<td class="mono"><span class="{mm_cls}">{_signed(mm_v, "+.1f")} bps</span>'
                f'<span class="dim">{up_pct:.0f}% uptime</span></td>'
                f'<td class="go"><a class="row-link" href="{d["id"]}.html">Replay <span class="arr">&rarr;</span></a></td>'
                f'</tr>'
            )
        return "\n".join(out)

    s1 = spot1["summary"]
    s2 = spot2["summary"]
    s2_red10 = (1.0 - s2["v4_ex10"] / s2["fr_ex10"]) * 100.0 if s2.get("fr_ex10", 0) > 1e-6 else 0.0
    s2_red60 = (1.0 - s2["v4_ex60"] / s2["fr_ex60"]) * 100.0 if s2.get("fr_ex60", 0) > 1e-6 else 0.0

    spark1 = _mini_spark_svg(spot1, w=480, h=120, detailed=True, uid=f'{spot1["id"]}-feat')
    spark2 = _mini_spark_svg(spot2, w=480, h=120, detailed=True, uid=f'{spot2["id"]}-feat')
    cls = lambda ok: "pos" if ok else "neg"  # noqa: E731

    demo_cards = f"""
    <article class="demo card spot gb reveal" style="--d:0">
      <div class="demo-head">
        <span class="demo-num mono">01</span>
        <span class="demo-kicker mono">Real macro shock</span>
        <span class="demo-tag mono">{spot1["champ_label"]}</span>
      </div>
      <div>
        <h3 class="disp">{spot1["short_title"]}</h3>
        <p>Fixed-Share Hedge rotates to the pre-event Stressed head within seconds of the 13:30 UTC CPI release, avoiding toxic fills while scheduled retraining and ARF degrade.</p>
      </div>
      <div class="demo-chart">
        {spark1}
        <div class="demo-leg"><span><i class="lg-tri"></i>TRIAGE v4 &minus; frozen (5m)</span><span><i class="lg-ref"></i>Frozen baseline</span><span><i class="lg-rib"></i>Error saved</span><span><i class="lg-t0"></i>Release t0</span></div>
      </div>
      <div class="demo-foot">
        <div class="ds">
          <div>
            <div class="ds-lbl">First-10m vs frozen</div>
            <div class="ds-val disp {cls(s1["v4_10m_vs_fr"] <= 0)}">{_signed(s1["v4_10m_vs_fr"], "+.4f")}</div>
          </div>
          <div>
            <div class="ds-lbl">MM adverse selection</div>
            <div class="ds-val disp {cls(s1["mm_saved_vs_fr"] >= 0)}">{_signed(s1["mm_saved_vs_fr"], "+.1f")} <small>bps</small></div>
          </div>
        </div>
        <a class="cta" href="{spot1["id"]}.html">Open replay <span class="arr">&rarr;</span></a>
      </div>
    </article>

    <article class="demo alt card spot gb reveal" style="--d:1">
      <div class="demo-head">
        <span class="demo-num mono">02</span>
        <span class="demo-kicker mono">Novel structural shift</span>
        <span class="demo-tag mono">{spot2["champ_label"]}</span>
      </div>
      <div>
        <h3 class="disp">{spot2["short_title"]}</h3>
        <p>Defensive shielding protects the first 10 minutes while raw-surprise anti-anesthesia escalates through the fair shadow gate to L2/L3, lifting MM efficiency from 0.70x to 1.42x.</p>
      </div>
      <div class="demo-chart">
        {spark2}
        <div class="demo-leg"><span><i class="lg-tri"></i>TRIAGE v4 extra LL</span><span><i class="lg-ref"></i>Frozen extra LL</span><span><i class="lg-rib"></i>Error saved</span><span><i class="lg-t0"></i>Shift t0</span></div>
      </div>
      <div class="demo-foot">
        <div class="ds">
          <div>
            <div class="ds-lbl">10m / 60m error cut</div>
            <div class="ds-val disp {cls(s2_red10 >= 0)}">{_signed(-s2_red10, "+.0f")}% <small>/</small> {_signed(-s2_red60, "+.0f")}%</div>
          </div>
          <div>
            <div class="ds-lbl">MM adverse selection</div>
            <div class="ds-val disp {cls(s2["mm_saved_vs_fr"] >= 0)}">{_signed(s2["mm_saved_vs_fr"], "+.1f")} <small>bps</small></div>
          </div>
        </div>
        <a class="cta" href="{spot2["id"]}.html">Open replay <span class="arr">&rarr;</span></a>
      </div>
    </article>"""

    hero_payload = [
        _hero_preview_payload(spot1, "US CPI · Dec 10", "Real Binance CPI release"),
        _hero_preview_payload(spot2, "Concept Flip · Dec 1", "Unseen structural flip"),
    ]

    html = INDEX_TEMPLATE.read_text(encoding="utf-8")
    html = html.replace("/*__SPOT1_ID__*/", spot1["id"])
    html = html.replace("/*__SPOT2_ID__*/", spot2["id"])
    html = html.replace("/*__DEMO_CARDS__*/", demo_cards)
    html = html.replace("/*__N_ALL__*/", str(len(items)))
    html = html.replace("/*__N_PRIM__*/", str(len(primary_items)))
    html = html.replace("/*__PRIM_ROWS__*/", fmt_rows(primary_items))
    html = html.replace("/*__N_STRESS__*/", str(len(stress_items)))
    html = html.replace("/*__STRESS_ROWS__*/", fmt_rows(stress_items))
    html = html.replace("/*__HERO_JSON__*/[]", json.dumps(hero_payload, separators=(",", ":")))
    return html


def _load_built_items() -> list[dict]:
    """Recover the episode payloads embedded in already-built replay pages (no re-simulation)."""
    found: dict[str, dict] = {}
    for p in sorted(OUT.glob("*.html")):
        if p.name == "index.html":
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.startswith("const D = ") and line.endswith(";"):
                data = json.loads(line[len("const D = "):-1])
                found[data["id"]] = data
                break
    if not found:
        raise SystemExit(f"No built replays found in {OUT}; run the full build first.")
    order = [e["id"] for e in next(iter(found.values())).get("nav", [])]
    items = [found[i] for i in order if i in found]
    items += [d for k, d in found.items() if k not in order]
    return items


def _write_site(items: list[dict]) -> None:
    """Write every replay page plus the showcase index from episode payloads."""
    tpl = TEMPLATE.read_text(encoding="utf-8")
    nav = [dict(id=d["id"], group=d["group"], short_title=d["short_title"], title=d["title"]) for d in items]
    for data in items:
        data["nav"] = nav
        html = tpl.replace("/*__DATA__*/null", json.dumps(data, separators=(",", ":")))
        out_p = OUT / f"{data['id']}.html"
        out_p.write_text(html, encoding="utf-8")
        vis_ev = sum(1 for e in data["audit"] if not e["blocked"])
        print(f"  {out_p.name:36s} ({len(html) / 1e3:6.1f} KB)  key_events={vis_ev:2d} (total={len(data['audit']):2d})", flush=True)

    index_html = _render_index(items)
    (OUT / "index.html").write_text(index_html, encoding="utf-8")
    print(f"Built {OUT / 'index.html'} with {len(items)} self-contained v4 replays.")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Build the TRIAGE offline replay dashboard.")
    ap.add_argument(
        "--restyle", action="store_true",
        help="re-render from the data already embedded in results/dashboard/*.html (skips all simulation)",
    )
    args = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)

    if args.restyle:
        _write_site(_load_built_items())
        return

    obsolete = OUT / "concept_shuffle.html"
    if obsolete.exists():
        obsolete.unlink()

    cfg = yaml.safe_load(open("config/default.yaml", encoding="utf-8"))

    real_items: list[dict] = []
    cpi_fresh = build_real_binance_from_logs(*REAL_BINANCE_SPECS[0])
    if cpi_fresh is not None:
        real_items.append(cpi_fresh)

    bybit_1d = build_bybit_fresh_1d(cfg)
    if bybit_1d is not None:
        real_items.append(bybit_1d)

    for spec in REAL_BINANCE_SPECS[1:]:
        item = build_real_binance_from_logs(*spec)
        if item is not None:
            real_items.append(item)

    synth_items: list[dict] = [build_synth_v4(*spec, cfg=cfg) for spec in SYNTH_SPECS]
    _write_site(real_items + synth_items)


if __name__ == "__main__":
    main()

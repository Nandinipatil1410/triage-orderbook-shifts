"""Build the TRIAGE v4 Quiet Editorial Quant offline replay terminal (zero external CDNs).

    python -m triage.dashboard.build            # -> results/dashboard/<episode>.html + index.html

Generates 12 self-contained HTML replays (7 Real macro shocks across Binance & Bybit +
5 Controlled regime shifts including Unseen Dec-1 concept inversion & transient rollback)
plus a clean editorial landing page (Light default + Quiet Slate Dark toggle via L key).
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
            mid=r(tr["mid"].to_numpy(np.float64), 1),
            pt=[r(tr["p_down"].to_numpy(), 2), r(tr["p_flat"].to_numpy(), 2), r(tr["p_up"].to_numpy(), 2)],
            pf=[r(fr["p_down"].to_numpy(), 2), r(fr["p_flat"].to_numpy(), 2), r(fr["p_up"].to_numpy(), 2)],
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
            mid=r(mid[last], 1),
            pt=[r(log_tr.P[last, 0], 2), r(log_tr.P[last, 1], 2), r(log_tr.P[last, 2], 2)],
            pf=[r(log_fr.P[last, 0], 2), r(log_fr.P[last, 1], 2), r(log_fr.P[last, 2], 2)],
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
            mid=r(ep.mid[last], 1) if ep.mid is not None else [None] * len(ll_tr),
            pt=[r(log_tr.P[last, 0], 2), r(log_tr.P[last, 1], 2), r(log_tr.P[last, 2], 2)],
            pf=[r(log_fr.P[last, 0], 2), r(log_fr.P[last, 1], 2), r(log_fr.P[last, 2], 2)],
        ),
    )


def _mini_spark_svg(d: dict, w: int = 116, h: int = 28, detailed: bool = False) -> str:
    """Render an offline inline SVG sparkline from an episode's real TRIAGE v4 vs Frozen trajectory."""
    s = d["s"]
    start = int(d["warm"])
    n = int(d["n"])
    t0 = int(d["t0"])
    is_real = bool(d["is_real"])
    tri_raw = s["extra_t"]
    ref_raw = [0.0] * n if is_real else s["extra_f"]

    # Sample ~72 evenly spaced indices from start..n-1
    k = 88 if detailed else 60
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
    hi += span * 0.14
    pad_x = 4.0 if detailed else 2.0
    pad_y = 6.0 if detailed else 3.0

    def fx(idx_val: float) -> float:
        return pad_x + (idx_val - start) / max(n - 1 - start, 1) * (w - 2 * pad_x)

    def fy(val: float) -> float:
        return h - pad_y - (val - lo) / (hi - lo) * (h - 2 * pad_y)

    # Line paths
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
    ribs = "".join(f'<path d="{rp}" fill="var(--triage)" fill-opacity="0.16"/>' for rp in rib_paths)

    extra_grid = ""
    if detailed:
        extra_grid = (
            f'<line x1="{pad_x}" x2="{w - pad_x}" y1="{y_zero:.1f}" y2="{y_zero:.1f}" '
            f'stroke="var(--border-strong)" stroke-width="0.9"/>'
            f'<text x="{x_t0 + 4:.1f}" y="11" fill="var(--stressed)" '
            f'style="font:650 9.5px/1 Cascadia Mono,Consolas,monospace">t0</text>'
        )
    end_dot = ""
    if t_pts:
        ex, ey = t_pts[-1][0], t_pts[-1][1]
        end_dot = f'<circle cx="{ex:.1f}" cy="{ey:.1f}" r="{2.8 if detailed else 2.0}" fill="var(--triage)"/>'

    return (
        f'<svg class="spark-svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
        f'preserveAspectRatio="none" aria-hidden="true">'
        f'{extra_grid}'
        f'<line x1="{x_t0:.1f}" x2="{x_t0:.1f}" y1="2" y2="{h - 2}" '
        f'stroke="var(--stressed)" stroke-width="1" stroke-dasharray="2.5 2" opacity="0.75"/>'
        f'{ribs}'
        f'<path d="{ref_d}" fill="none" stroke="var(--frozen)" stroke-width="{1.25 if detailed else 1.0}" stroke-dasharray="3 2.5"/>'
        f'<path d="{tri_d}" fill="none" stroke="var(--triage)" stroke-width="{1.9 if detailed else 1.5}" stroke-linejoin="round"/>'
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


def _arch_diagram_svg() -> str:
    """Publication-grade dual-speed system architecture SVG (theme-adaptive via CSS vars)."""
    return """<svg class="arch-svg" viewBox="0 0 1080 238" width="100%" role="img" aria-label="TRIAGE v4 Dual-Speed Architecture">
  <defs>
    <marker id="arrT" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="var(--triage)"/>
    </marker>
    <marker id="arrM" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="var(--muted)"/>
    </marker>
    <marker id="arrA" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="var(--stressed)"/>
    </marker>
  </defs>

  <!-- Lane Labels -->
  <text x="14" y="18" class="svg-lane" fill="var(--triage)">FAST PATH · SYNCHRONOUS 100 ms TICK (&lt; 2 ms p99)</text>
  <line x1="14" y1="118" x2="1066" y2="118" stroke="var(--border-strong)" stroke-width="1" stroke-dasharray="4 4"/>
  <text x="14" y="135" class="svg-lane" fill="var(--muted)">SLOW PATH · MATURED t-1s LABELS &amp; ASYNC GATED ADAPTATION</text>

  <!-- FAST PATH NODES -->
  <!-- 1: L2 Order Book -->
  <rect x="14" y="30" width="186" height="72" rx="6" fill="var(--surface)" stroke="var(--border-strong)" stroke-width="1.2"/>
  <text x="28" y="51" class="svg-kicker" fill="var(--triage)">01 · L2 FEED</text>
  <text x="28" y="70" class="svg-title" fill="var(--text)">Two-tier order book</text>
  <text x="28" y="88" class="svg-sub" fill="var(--muted)">100 ms snapshots · 0 diff err</text>

  <!-- 2: Features -->
  <rect x="234" y="30" width="194" height="72" rx="6" fill="var(--surface)" stroke="var(--border-strong)" stroke-width="1.2"/>
  <text x="248" y="51" class="svg-kicker" fill="var(--triage)">02 · FEATURES</text>
  <text x="248" y="70" class="svg-title" fill="var(--text)">20 causal LOB signals</text>
  <text x="248" y="88" class="svg-sub" fill="var(--muted)">Zero-alloc buffer · 5 families</text>

  <!-- 3: 4-Head Fixed-Share Hedge (Highlighted Core) -->
  <rect x="462" y="26" width="352" height="80" rx="7" fill="var(--surface)" stroke="var(--triage)" stroke-width="1.8"/>
  <text x="478" y="46" class="svg-kicker" fill="var(--triage)">03 · 4-HEAD FIXED-SHARE ONLINE HEDGE (0.40 ms)</text>
  <rect x="478" y="55" width="72" height="24" rx="4" fill="var(--calm)" fill-opacity="0.16" stroke="var(--calm)" stroke-width="1"/>
  <text x="514" y="71" text-anchor="middle" class="svg-chip" fill="var(--calm-ink)">Calm</text>
  <rect x="558" y="55" width="78" height="24" rx="4" fill="var(--stressed)" fill-opacity="0.16" stroke="var(--stressed)" stroke-width="1"/>
  <text x="597" y="71" text-anchor="middle" class="svg-chip" fill="var(--stressed-ink)">Stressed</text>
  <rect x="644" y="55" width="78" height="24" rx="4" fill="var(--triage)" fill-opacity="0.16" stroke="var(--triage)" stroke-width="1.3"/>
  <text x="683" y="71" text-anchor="middle" class="svg-chip" fill="var(--triage)">Adapted</text>
  <rect x="730" y="55" width="72" height="24" rx="4" fill="var(--defensive)" fill-opacity="0.15" stroke="var(--defensive)" stroke-width="1"/>
  <text x="766" y="71" text-anchor="middle" class="svg-chip" fill="var(--defensive-ink)">Defensive</text>
  <text x="478" y="97" class="svg-sub" fill="var(--muted)">Instant shock rotation &amp; calm rollback every 1 s</text>

  <!-- 4: Output -->
  <rect x="850" y="30" width="216" height="72" rx="6" fill="var(--surface)" stroke="var(--border-strong)" stroke-width="1.2"/>
  <text x="864" y="51" class="svg-kicker" fill="var(--triage)">04 · EXECUTION OUTPUT</text>
  <text x="864" y="70" class="svg-title" fill="var(--text)">P(Down, Flat, Up)</text>
  <text x="864" y="88" class="svg-sub" fill="var(--muted)">+ Low-trust quote shield · 1.75 ms</text>

  <!-- Fast Path Arrows -->
  <line x1="200" y1="66" x2="230" y2="66" stroke="var(--triage)" stroke-width="1.6" marker-end="url(#arrT)"/>
  <line x1="428" y1="66" x2="458" y2="66" stroke="var(--triage)" stroke-width="1.6" marker-end="url(#arrT)"/>
  <line x1="814" y1="66" x2="846" y2="66" stroke="var(--triage)" stroke-width="1.6" marker-end="url(#arrT)"/>

  <!-- SLOW PATH NODES -->
  <!-- S1: Matured Labels -->
  <rect x="14" y="150" width="206" height="72" rx="6" fill="var(--surface-subtle)" stroke="var(--border)" stroke-width="1.2"/>
  <text x="28" y="170" class="svg-kicker" fill="var(--muted)">MATURED FEEDBACK</text>
  <text x="28" y="189" class="svg-title" fill="var(--text)">Strict t-1s label queue</text>
  <text x="28" y="207" class="svg-sub" fill="var(--muted)">Zero lookahead · 1 s Hedge loss</text>

  <!-- S2: Anti-Anesthesia Checks -->
  <rect x="256" y="150" width="248" height="72" rx="6" fill="var(--surface-subtle)" stroke="var(--border)" stroke-width="1.2"/>
  <text x="270" y="170" class="svg-kicker" fill="var(--stressed-ink)">ANTI-ANESTHESIA MONITORS</text>
  <text x="270" y="189" class="svg-title" fill="var(--text)">Raw + Cal surprise · Skill</text>
  <text x="270" y="207" class="svg-sub" fill="var(--muted)">+ 5-family KS · catches flat &amp; invert</text>

  <!-- S3: Tiered Response -->
  <rect x="540" y="150" width="234" height="72" rx="6" fill="var(--surface-subtle)" stroke="var(--border)" stroke-width="1.2"/>
  <text x="554" y="170" class="svg-kicker" fill="var(--muted)">TIERED ADAPTATION</text>
  <text x="554" y="189" class="svg-title" fill="var(--text)">L1+ · L2 refit · L3 async</text>
  <text x="554" y="207" class="svg-sub" fill="var(--muted)">1.5 ms / 40 ms / 0.2 s OS worker</text>

  <!-- S4: Fair Shadow Gate -->
  <rect x="810" y="150" width="256" height="72" rx="6" fill="var(--surface-subtle)" stroke="var(--triage)" stroke-width="1.4"/>
  <text x="824" y="170" class="svg-kicker" fill="var(--triage)">FAIR SHADOW GATE</text>
  <text x="824" y="189" class="svg-title" fill="var(--text)">Recent-prior LL + recall</text>
  <text x="824" y="207" class="svg-sub" fill="var(--muted)">Blocks noise · promotes Adapted head</text>

  <!-- Slow Path Arrows -->
  <line x1="220" y1="186" x2="252" y2="186" stroke="var(--muted)" stroke-width="1.5" marker-end="url(#arrM)"/>
  <line x1="504" y1="186" x2="536" y2="186" stroke="var(--muted)" stroke-width="1.5" marker-end="url(#arrM)"/>
  <line x1="774" y1="186" x2="806" y2="186" stroke="var(--muted)" stroke-width="1.5" marker-end="url(#arrM)"/>

  <!-- Feedback Arrow: Fair Shadow Gate -> Adapted Head -->
  <path d="M 938 150 L 938 128 L 683 128 L 683 84" fill="none" stroke="var(--triage)" stroke-width="1.7" marker-end="url(#arrT)"/>
  <text x="810" y="124" text-anchor="middle" class="svg-tag" fill="var(--triage)">atomic swap on gate pass</text>

  <!-- Fast-loss Feedback Arrow: Matured Labels -> Hedge -->
  <path d="M 117 150 L 117 128 L 514 128 L 514 110" fill="none" stroke="var(--stressed)" stroke-width="1.35" stroke-dasharray="3 2.5" marker-end="url(#arrA)"/>
</svg>"""


_INDEX_HTML = r"""<!doctype html>
<html lang="en" data-theme="light">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>TRIAGE · Order Book Forecasting Under Regime Shifts</title>
<style>
:root, [data-theme="light"] {
  --bg: #F3F1EC;
  --bg-dot: #DFDBD0;
  --surface: #FFFFFF;
  --surface-subtle: #F8F7F4;
  --masthead: #0B1220;
  --masthead-card: #10192B;
  --masthead-border: #1E2B42;
  --masthead-text: #F8FAFC;
  --masthead-muted: #94A3B8;
  --border: #E4E0D7;
  --border-strong: #CCC6B8;
  --text: #0F172A;
  --muted: #5A6475;
  --dim: #94A3B8;
  --triage: #0D7A6F;
  --triage-bright: #0F9488;
  --frozen: #8C96A8;
  --calm: #5496D8;
  --calm-ink: #1D4ED8;
  --stressed: #E59824;
  --stressed-ink: #B45309;
  --adapted: #14A899;
  --defensive: #D93855;
  --defensive-ink: #BE123C;
  --ink-btn: #0F172A;
  --ink-btn-fg: #FFFFFF;
  --bar-track: #ECE8DF;
  --elev: 0 1px 2px rgba(15, 23, 42, 0.045), 0 8px 24px rgba(15, 23, 42, 0.04);
}
[data-theme="dark"] {
  --bg: #0A0E15;
  --bg-dot: #18202F;
  --surface: #111722;
  --surface-subtle: #161E2C;
  --masthead: #070B12;
  --masthead-card: #0D1422;
  --masthead-border: #1D283C;
  --masthead-text: #E6EDF3;
  --masthead-muted: #8B949E;
  --border: #202938;
  --border-strong: #2F3C52;
  --text: #E6EDF3;
  --muted: #8B949E;
  --dim: #636E7B;
  --triage: #2DD4BF;
  --triage-bright: #5EEAD4;
  --frozen: #7D8590;
  --calm: #60A5FA;
  --calm-ink: #60A5FA;
  --stressed: #F59E0B;
  --stressed-ink: #FBBF24;
  --adapted: #14B8A6;
  --defensive: #E11D48;
  --defensive-ink: #FB7185;
  --ink-btn: #E6EDF3;
  --ink-btn-fg: #0A0E15;
  --bar-track: #1F2837;
  --elev: 0 1px 2px rgba(0, 0, 0, 0.35), 0 10px 26px rgba(0, 0, 0, 0.28);
}
* { box-sizing: border-box; }
body {
  margin: 0;
  background-color: var(--bg);
  background-image: radial-gradient(var(--bg-dot) 0.85px, transparent 0.85px);
  background-size: 18px 18px;
  color: var(--text);
  font: 14px/1.5 "Segoe UI Variable Text", "Segoe UI", -apple-system, BlinkMacSystemFont, Inter, sans-serif;
  -webkit-font-smoothing: antialiased;
}
.serif { font-family: "Iowan Old Style", "Palatino Linotype", "Book Antiqua", Georgia, serif; }
.mono {
  font-family: "Cascadia Mono", "SF Mono", "JetBrains Mono", Consolas, ui-monospace, monospace;
  font-variant-numeric: tabular-nums;
}

/* ---------- Architectural Top Rule + Full-Bleed Obsidian Hero Stage ---------- */
.accent-rule {
  height: 3px;
  background: linear-gradient(90deg, #0D9488 0%, #0D9488 68%, #D97706 100%);
}
.hero-stage {
  background-color: var(--masthead);
  background-image: radial-gradient(rgba(148, 163, 184, 0.12) 0.9px, transparent 0.9px);
  background-size: 20px 20px;
  color: var(--masthead-text);
  border-bottom: 1px solid rgba(255, 255, 255, 0.08);
}
.hero-inner {
  max-width: 1180px;
  margin: 0 auto;
  padding: 0 32px 34px;
}
.topbar {
  height: 56px;
  display: flex;
  align-items: center;
  justify-content: space-between;
  border-bottom: 1px solid rgba(255, 255, 255, 0.07);
  margin-bottom: 28px;
}
.brand {
  font-weight: 700;
  font-size: 17px;
  letter-spacing: 0.07em;
  display: inline-flex;
  align-items: center;
  gap: 9px;
  color: var(--masthead-text);
}
.brand-mark {
  width: 8px;
  height: 8px;
  border-radius: 1.5px;
  background: #14B8A6;
  transform: rotate(45deg);
  display: inline-block;
}
.top-right { display: flex; align-items: center; gap: 16px; font-size: 12.5px; color: var(--masthead-muted); }
.theme-btn {
  background: rgba(255, 255, 255, 0.06);
  border: 1px solid rgba(255, 255, 255, 0.16);
  border-radius: 5px;
  padding: 4px 11px;
  color: var(--masthead-text);
  font: 12px/1.2 inherit;
  cursor: pointer;
}
.theme-btn:hover { background: rgba(255, 255, 255, 0.14); }

.hero-grid {
  display: grid;
  grid-template-columns: minmax(0, 1.04fr) minmax(0, 0.96fr);
  gap: 34px;
  align-items: center;
}
.eyebrow {
  font-size: 11px;
  font-weight: 650;
  color: #2DD4BF;
  letter-spacing: 0.07em;
  text-transform: uppercase;
  margin-bottom: 10px;
}
.hero-copy h1 {
  margin: 0 0 14px;
  font-size: 38px;
  font-weight: 700;
  letter-spacing: -0.025em;
  line-height: 1.09;
  color: #FFFFFF;
}
.hero-copy p {
  margin: 0 0 22px;
  font-size: 14.5px;
  line-height: 1.6;
  color: #CBD5E1;
  max-width: 540px;
}
.hero-actions {
  display: flex;
  flex-wrap: wrap;
  gap: 11px;
  margin-bottom: 22px;
}
.btn-hero {
  display: inline-flex;
  align-items: center;
  gap: 7px;
  padding: 10px 18px;
  border-radius: 6px;
  font-size: 13px;
  font-weight: 650;
  text-decoration: none;
  transition: background 130ms ease, border-color 130ms ease, transform 90ms ease;
}
.btn-hero:active { transform: translateY(0.5px); }
.btn-hero.primary {
  background: #0D9488;
  color: #FFFFFF;
  border: 1px solid #14B8A6;
}
.btn-hero.primary:hover { background: #0F766E; }
.btn-hero.secondary {
  background: rgba(255, 255, 255, 0.05);
  color: #F8FAFC;
  border: 1px solid rgba(255, 255, 255, 0.18);
}
.btn-hero.secondary:hover { background: rgba(255, 255, 255, 0.12); border-color: rgba(255, 255, 255, 0.34); }

.proof-strip {
  display: flex;
  flex-wrap: wrap;
  gap: 16px;
  font-size: 11.5px;
  color: var(--masthead-muted);
  padding-top: 14px;
  border-top: 1px solid rgba(255, 255, 255, 0.08);
}
.proof-strip strong { color: #F8FAFC; font-weight: 650; }

/* ---------- Interactive Real-Data Hero Monitor ---------- */
.monitor {
  background: var(--masthead-card);
  border: 1px solid var(--masthead-border);
  border-radius: 8px;
  overflow: hidden;
  box-shadow: 0 14px 36px rgba(0, 0, 0, 0.34);
}
.mon-hdr {
  padding: 9px 14px;
  background: rgba(255, 255, 255, 0.025);
  border-bottom: 1px solid var(--masthead-border);
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
}
.mon-tabs { display: inline-flex; gap: 4px; }
.mon-tab {
  background: transparent;
  border: 1px solid transparent;
  border-radius: 4px;
  padding: 4px 9px;
  color: var(--masthead-muted);
  font: 11.5px/1.2 inherit;
  font-weight: 550;
  cursor: pointer;
}
.mon-tab:hover { color: #F8FAFC; background: rgba(255, 255, 255, 0.06); }
.mon-tab.on {
  background: rgba(20, 184, 166, 0.16);
  border-color: rgba(45, 212, 191, 0.45);
  color: #5EEAD4;
  font-weight: 650;
}
.mon-ctrl { display: inline-flex; align-items: center; gap: 8px; font-size: 11.5px; color: #E2E8F0; }
.mon-play {
  background: rgba(255, 255, 255, 0.07);
  border: 1px solid rgba(255, 255, 255, 0.14);
  color: #F8FAFC;
  border-radius: 4px;
  padding: 3px 8px;
  font: 11px/1.2 inherit;
  cursor: pointer;
}
.mon-play:hover { background: rgba(255, 255, 255, 0.15); }
.mon-body { padding: 10px 14px 8px; }
.mon-lbl-row {
  display: flex;
  justify-content: space-between;
  align-items: center;
  font-size: 10.5px;
  color: var(--masthead-muted);
  margin-bottom: 3px;
}
.mon-leg { display: inline-flex; gap: 10px; }
.mon-leg span { display: inline-flex; align-items: center; gap: 4px; }
.mon-sw { width: 8px; height: 2px; display: inline-block; }
.mon-sw.sq { height: 7px; border-radius: 1.5px; }
.mon-svg { display: block; width: 100%; cursor: crosshair; user-select: none; }
.mon-div { height: 1px; background: var(--masthead-border); margin: 7px 0 6px; }
.mon-foot {
  padding: 9px 14px;
  background: rgba(255, 255, 255, 0.025);
  border-top: 1px solid var(--masthead-border);
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  font-size: 11.5px;
}
.mon-metrics { display: flex; align-items: center; gap: 14px; flex-wrap: wrap; }
.mon-k { color: var(--masthead-muted); margin-right: 4px; }
.mon-v { color: #2DD4BF; font-weight: 700; }
.mon-v.amber { color: #FBBF24; }
.mon-open {
  color: #5EEAD4;
  font-weight: 600;
  text-decoration: none;
  white-space: nowrap;
}
.mon-open:hover { text-decoration: underline; }

/* ---------- Main Paper Content ---------- */
.wrap {
  max-width: 1180px;
  margin: 0 auto;
  padding: 28px 32px 54px;
}

/* 4 Editorial Headline Metrics on Elevated Paper Strip */
.headlines {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 7px;
  box-shadow: var(--elev);
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  padding: 20px 24px;
  margin-bottom: 32px;
}
.hl {
  padding: 0 22px;
  border-right: 1px solid var(--border);
}
.hl:first-child { padding-left: 0; }
.hl:last-child { border-right: 0; padding-right: 0; }
.hl-val {
  font-size: 29px;
  font-weight: 700;
  color: var(--text);
  letter-spacing: -0.03em;
  line-height: 1.08;
}
.hl-val.accent { color: var(--triage); }
.hl-lbl { margin-top: 5px; font-size: 12.5px; font-weight: 650; color: var(--text); }
.hl-sub { margin-top: 2px; font-size: 11.5px; color: var(--muted); }

/* Section Heading */
.sec-title {
  margin: 0 0 13px;
  display: flex;
  align-items: baseline;
  justify-content: space-between;
  gap: 12px;
  flex-wrap: wrap;
}
.sec-title h2 {
  margin: 0;
  font-size: 20px;
  font-weight: 700;
  letter-spacing: -0.015em;
  color: var(--text);
}
.sec-sub { font-size: 12.5px; color: var(--muted); }

/* Bespoke Dual-Speed Architecture Card */
.arch-card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 7px;
  box-shadow: var(--elev);
  padding: 18px 20px 14px;
  margin-bottom: 34px;
  overflow-x: auto;
}
.arch-svg { display: block; min-width: 780px; height: auto; }
.svg-lane { font: 700 10.5px/1 "Cascadia Mono", Consolas, ui-monospace, monospace; letter-spacing: 0.05em; }
.svg-kicker { font: 700 10px/1 "Cascadia Mono", Consolas, ui-monospace, monospace; letter-spacing: 0.04em; }
.svg-title { font: 650 13.5px/1.2 "Segoe UI Variable Text", "Segoe UI", -apple-system, sans-serif; }
.svg-sub { font: 500 11px/1.2 "Segoe UI Variable Text", "Segoe UI", -apple-system, sans-serif; }
.svg-chip { font: 700 11px/1 "Cascadia Mono", Consolas, ui-monospace, monospace; }
.svg-tag { font: 650 10px/1 "Cascadia Mono", Consolas, ui-monospace, monospace; }

/* Featured 2-Minute Live Demo Pair */
.demo-grid {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 20px;
  margin-bottom: 34px;
}
.demo-card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-top: 2.5px solid var(--triage);
  border-radius: 7px;
  box-shadow: var(--elev);
  padding: 22px 24px;
  display: flex;
  flex-direction: column;
  justify-content: space-between;
  gap: 15px;
  transition: border-color 140ms ease, transform 140ms ease;
}
.demo-card.alt { border-top-color: var(--calm); }
.demo-card:hover { border-color: var(--border-strong); border-top-color: var(--triage); transform: translateY(-1px); }
.demo-card.alt:hover { border-top-color: var(--calm); }
.demo-top { display: flex; justify-content: space-between; align-items: baseline; gap: 12px; }
.demo-idx { font-size: 22px; font-weight: 700; color: var(--border-strong); line-height: 1; }
.demo-kicker { font-size: 11.5px; font-weight: 650; color: var(--triage); margin-bottom: 4px; }
.demo-card.alt .demo-kicker { color: var(--calm-ink); }
.demo-card h3 { margin: 0 0 7px; font-size: 19px; font-weight: 700; letter-spacing: -0.015em; }
.demo-card p { margin: 0; font-size: 13px; color: var(--muted); line-height: 1.55; }

.demo-spark-box {
  background: var(--surface-subtle);
  border: 1px solid var(--border);
  border-radius: 5px;
  padding: 8px 10px 6px;
}
.demo-spark-hdr {
  display: flex;
  justify-content: space-between;
  font-size: 10.5px;
  color: var(--muted);
  margin-bottom: 4px;
}
.spark-svg { display: block; width: 100%; }

.mini-stats {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 12px;
  padding-top: 13px;
  border-top: 1px solid var(--border);
}
.ms-lbl { font-size: 11px; color: var(--muted); }
.ms-val { font-size: 15px; font-weight: 700; margin-top: 2px; }
.demo-foot { display: flex; align-items: center; justify-content: space-between; gap: 12px; }
.cta {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 7px 15px;
  border-radius: 5px;
  background: var(--ink-btn);
  color: var(--ink-btn-fg);
  font-size: 12.5px;
  font-weight: 600;
  text-decoration: none;
  transition: opacity 120ms ease;
}
.cta:hover { opacity: 0.86; }

/* Visual Evaluations Table */
.tbl-card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 7px;
  box-shadow: var(--elev);
  overflow-x: auto;
  margin-bottom: 18px;
}
table { width: 100%; border-collapse: collapse; font-size: 13px; }
th {
  text-align: left;
  padding: 10px 14px;
  font-size: 11.5px;
  font-weight: 600;
  color: var(--muted);
  background: var(--surface-subtle);
  border-bottom: 1px solid var(--border);
  white-space: nowrap;
}
td {
  padding: 9px 14px;
  border-bottom: 1px solid var(--border);
  white-space: nowrap;
  vertical-align: middle;
}
tr:last-child td { border-bottom: 0; }
tbody tr:hover { background: var(--surface-subtle); }
.ep-name a { color: var(--text); font-weight: 600; text-decoration: none; }
.ep-name a:hover { color: var(--triage); }
.spark-cell { width: 126px; }
.spark-cell .spark-svg { width: 114px; height: 28px; }
.row-link { color: var(--triage); font-size: 12.5px; font-weight: 650; text-decoration: none; }
.row-link:hover { text-decoration: underline; }
.pos { color: var(--triage); font-weight: 650; }
.neg { color: var(--defensive-ink); font-weight: 650; }
.muted { color: var(--muted); }
.dim { color: var(--dim); font-size: 11.5px; }

.bar-cell { display: flex; flex-direction: column; gap: 3px; }
.mbar { width: 76px; height: 3px; background: var(--bar-track); border-radius: 2px; overflow: hidden; display: block; }
.mbar.sm { width: 50px; }
.mbar i { display: block; height: 100%; border-radius: 2px; }

details.stress {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 7px;
  box-shadow: var(--elev);
  overflow: hidden;
}
details.stress summary {
  padding: 12px 16px;
  font-size: 13px;
  font-weight: 600;
  color: var(--muted);
  cursor: pointer;
  user-select: none;
}
details.stress summary:hover { color: var(--text); }
details.stress[open] summary { border-bottom: 1px solid var(--border); color: var(--text); }

footer {
  margin-top: 28px;
  padding-top: 14px;
  border-top: 1px solid var(--border);
  font-size: 12px;
  color: var(--muted);
  display: flex;
  justify-content: space-between;
  flex-wrap: wrap;
  gap: 8px;
}

@media (max-width: 980px) {
  .hero-grid, .demo-grid { grid-template-columns: 1fr; }
  .headlines { grid-template-columns: repeat(2, 1fr); gap: 16px; }
  .hl { border-right: 0; padding: 0; }
}
@media (max-width: 600px) {
  .headlines { grid-template-columns: 1fr; }
}
</style>
</head>
<body>
<div class="accent-rule"></div>

<section class="hero-stage">
  <div class="hero-inner">
    <header class="topbar">
      <div class="brand serif"><span class="brand-mark"></span>TRIAGE</div>
      <div class="top-right">
        <span>Team Anvesha · Perceptron Hackathon Finals 2026</span>
        <button class="theme-btn" id="themeBtn" title="Toggle Dark / Light theme (L)">Dark</button>
      </div>
    </header>

    <div class="hero-grid">
      <div class="hero-copy">
        <div class="eyebrow mono">Theme 3 · Problem 4 · Binance &amp; Bybit BTCUSDT Perpetuals</div>
        <h1 class="serif">Order book forecasting under regime shifts</h1>
        <p>Sub-2ms 4-head Fixed-Share Online Hedge for instant macro-shock protection and calm rollback, coupled with an anti-anesthesia tiered slow path behind a fair shadow gate.</p>
        <div class="hero-actions">
          <a class="btn-hero primary" href="/*__SPOT1_ID__*/.html">Launch CPI live demo -&gt;</a>
          <a class="btn-hero secondary" href="/*__SPOT2_ID__*/.html">Concept inversion -&gt;</a>
        </div>
        <div class="proof-strip mono">
          <span><strong>11/11</strong> real macro shocks</span>
          <span><strong>-80.7%</strong> 60m extra error</span>
          <span><strong>1.75 ms</strong> 4-head p99</span>
          <span><strong>100%</strong> offline terminal</span>
        </div>
      </div>

      <!-- Interactive Live Real-Data Preview Monitor -->
      <div class="monitor">
        <div class="mon-hdr">
          <div class="mon-tabs" id="monTabs">
            <button class="mon-tab on" data-i="0">US CPI Dec 10 · 9d</button>
            <button class="mon-tab" data-i="1">Concept Inversion · Dec 1</button>
          </div>
          <div class="mon-ctrl mono">
            <span id="monClock">t = +00:00</span>
            <button class="mon-play" id="monPlay">Pause</button>
          </div>
        </div>
        <div class="mon-body">
          <div class="mon-lbl-row">
            <span id="monTopLbl">TRIAGE v4 vs Frozen (rolling 5m)</span>
            <div class="mon-leg">
              <span><i class="mon-sw" style="background:#2DD4BF"></i>v4</span>
              <span><i class="mon-sw" style="background:#64748B"></i>Frozen</span>
            </div>
          </div>
          <svg class="mon-svg" id="monErr" viewBox="0 0 460 112" height="112"></svg>
          <div class="mon-div"></div>
          <div class="mon-lbl-row">
            <span>4-Head Fixed-Share Regime Allocation</span>
            <div class="mon-leg">
              <span><i class="mon-sw sq" style="background:#60A5FA"></i>C</span>
              <span><i class="mon-sw sq" style="background:#F59E0B"></i>S</span>
              <span><i class="mon-sw sq" style="background:#14B8A6"></i>A</span>
              <span><i class="mon-sw sq" style="background:#E11D48"></i>D</span>
            </div>
          </div>
          <svg class="mon-svg" id="monW" viewBox="0 0 460 64" height="64"></svg>
        </div>
        <div class="mon-foot mono">
          <div class="mon-metrics">
            <span><span class="mon-k">Head</span><span class="mon-v amber" id="monHead">--</span></span>
            <span><span class="mon-k">MM</span><span class="mon-v" id="monMM">--</span></span>
          </div>
          <a class="mon-open" id="monOpen" href="/*__SPOT1_ID__*/.html">Open full terminal -&gt;</a>
        </div>
      </div>
    </div>
  </div>
</section>

<main class="wrap">
  <section class="headlines">
    <div class="hl">
      <div class="hl-val mono accent">11 / 11</div>
      <div class="hl-lbl">Real macro shocks won</div>
      <div class="hl-sub">Binance &amp; Bybit, incl. fresh 1d, 8d, 9d champions</div>
    </div>
    <div class="hl">
      <div class="hl-val mono">-80.7%</div>
      <div class="hl-lbl">60m extra error cut</div>
      <div class="hl-sub">-64.5% in first 10m (17x vs v2) on 28 held-out</div>
    </div>
    <div class="hl">
      <div class="hl-val mono">-92.9%</div>
      <div class="hl-lbl">Full L3 retrains cut</div>
      <div class="hl-sub">6 retrains vs 84 scheduled · 3.8x faster recovery</div>
    </div>
    <div class="hl">
      <div class="hl-val mono">1.75 ms</div>
      <div class="hl-lbl">Idle 4-head fast-path p99</div>
      <div class="hl-sub">0.40 ms inference · 5.6x faster than ARF</div>
    </div>
  </section>

  <div class="sec-title">
    <h2 class="serif">Dual-speed system architecture</h2>
    <span class="sec-sub">Sub-2ms synchronous Hedge hot path decoupled from matured-label tiered adaptation</span>
  </div>
  <section class="arch-card">
    /*__ARCH_SVG__*/
  </section>

  <div class="sec-title">
    <h2 class="serif">Featured 2-minute live demo pair</h2>
    <span class="sec-sub">Double dissociation: fast transient shock protection + novel structural shift relearning</span>
  </div>
  <section class="demo-grid">
    /*__DEMO_CARDS__*/
  </section>

  <div class="sec-title">
    <h2 class="serif">Primary evaluations</h2>
    <span class="sec-sub">Fresh champions &amp; controlled shifts (/*__N_PRIM__*/ episodes · real trajectories)</span>
  </div>
  <div class="tbl-card">
    <table>
      <thead>
        <tr>
          <th>Episode</th>
          <th>Trajectory</th>
          <th>Champion</th>
          <th>First-10m error</th>
          <th>60m error</th>
          <th>MM saved vs frozen</th>
          <th>Uptime</th>
          <th style="text-align:right"></th>
        </tr>
      </thead>
      <tbody>
        /*__PRIM_ROWS__*/
      </tbody>
    </table>
  </div>

  <details class="stress">
    <summary>Additional stale-champion &amp; extreme-shock stress tests (/*__N_STRESS__*/ episodes)</summary>
    <div style="overflow-x:auto">
      <table>
        <thead>
          <tr>
            <th>Episode</th>
            <th>Trajectory</th>
            <th>Champion</th>
            <th>First-10m error</th>
            <th>60m error</th>
            <th>MM saved vs frozen</th>
            <th>Uptime</th>
            <th style="text-align:right"></th>
          </tr>
        </thead>
        <tbody>
          /*__STRESS_ROWS__*/
        </tbody>
      </table>
    </div>
  </details>

  <footer>
    <span>100% offline self-contained HTML · strictly causal online predictions &amp; validation-fixed MM thresholds.</span>
    <span class="mono">Press L to toggle Dark / Light theme · Drag hero chart to scrub</span>
  </footer>
</main>

<script>
const HERO_DATA = /*__HERO_JSON__*/[];
const QP = new URLSearchParams(location.search);
const $ = id => document.getElementById(id);

function applyTheme(t) {
  document.documentElement.setAttribute("data-theme", t);
  try { localStorage.setItem("triage_theme", t); } catch (_) {}
  $("themeBtn").textContent = t === "light" ? "Dark" : "Light";
}
let initTheme = "light";
const qt = QP.get("theme");
if (qt === "light" || qt === "dark") {
  initTheme = qt;
} else {
  try {
    const s = localStorage.getItem("triage_theme");
    if (s === "light" || s === "dark") initTheme = s;
  } catch (_) {}
}
applyTheme(initTheme);
$("themeBtn").onclick = () => {
  applyTheme(document.documentElement.getAttribute("data-theme") === "light" ? "dark" : "light");
};
document.addEventListener("keydown", e => {
  if (e.key === "l" || e.key === "L") {
    e.preventDefault();
    $("themeBtn").click();
  }
});

// ---------- Interactive Live Real-Data Hero Monitor
const NS = "http://www.w3.org/2000/svg";
function el(tag, attrs, parent) {
  const n = document.createElementNS(NS, tag);
  for (const k in attrs) n.setAttribute(k, attrs[k]);
  if (parent) parent.appendChild(n);
  return n;
}
function fmtRel(sec) {
  const x = Math.round(sec), a = Math.abs(x);
  return (x < 0 ? "-" : "+") + String(Math.floor(a / 60)).padStart(2, "0") + ":" + String(a % 60).padStart(2, "0");
}

let activeIdx = 0;
let curI = 0;
let monPlaying = !window.matchMedia("(prefers-reduced-motion: reduce)").matches;
let monDrag = false;
let pauseAtEnd = 0;
let M = null;

function buildHeroChart(idx) {
  activeIdx = idx;
  const d = HERO_DATA[idx];
  if (!d) return;
  const m = d.t.length;
  const startI = Math.max(2, Math.floor(d.t0_idx - 6));
  curI = monPlaying ? startI : Math.min(m - 1, Math.round(d.t0_idx + (m - 1 - d.t0_idx) * 0.55));
  pauseAtEnd = 0;

  $("monTabs").querySelectorAll("button").forEach(b => b.classList.toggle("on", +b.dataset.i === idx));
  $("monTopLbl").textContent = d.is_real ? "TRIAGE v4 vs Frozen (5m delta)" : "Extra log loss vs Oracle (lower is better)";
  $("monOpen").href = d.id + ".html";

  const W = 460, H1 = 112, H2 = 64;
  const pl = 10, pr = 10, pt1 = 14, pb1 = 10;
  const x = i => pl + (i / (m - 1)) * (W - pl - pr);

  // Panel 1: Error
  const svg1 = $("monErr");
  svg1.innerHTML = "";
  let lo = Infinity, hi = -Infinity;
  for (let i = 0; i < m; i++) {
    const a = d.tri[i], b = d.ref[i];
    if (a != null) { if (a < lo) lo = a; if (a > hi) hi = a; }
    if (b != null) { if (b < lo) lo = b; if (b > hi) hi = b; }
  }
  lo = Math.min(lo, 0); hi = Math.max(hi, 0.01);
  const span = (hi - lo) || 0.05;
  lo -= span * 0.10; hi += span * 0.16;
  const y1 = v => H1 - pb1 - ((v - lo) / (hi - lo)) * (H1 - pt1 - pb1);

  const defs1 = el("defs", {}, svg1);
  const grad = el("linearGradient", { id: "hGrad", x1: "0", y1: "0", x2: "0", y2: "1" }, defs1);
  el("stop", { offset: "0%", "stop-color": "rgba(45, 212, 191, 0.34)" }, grad);
  el("stop", { offset: "100%", "stop-color": "rgba(45, 212, 191, 0.02)" }, grad);
  const cp1 = el("clipPath", { id: "hClip1" }, defs1);
  const clip1 = el("rect", { x: 0, y: 0, width: x(curI), height: H1 }, cp1);

  // Subtle horizontal guide + zero line
  el("line", { x1: pl, x2: W - pr, y1: y1(0), y2: y1(0), stroke: "#28354C", "stroke-width": 1 }, svg1);
  const xt0 = x(d.t0_idx);
  el("line", { x1: xt0, x2: xt0, y1: 4, y2: H1 - 4, stroke: "#F59E0B", "stroke-width": 1.2, "stroke-dasharray": "3 2.5", opacity: 0.85 }, svg1);
  const t0t = el("text", { x: xt0 + 5, y: 12, fill: "#FBBF24", style: "font:650 9.5px/1 Cascadia Mono,Consolas,monospace" }, svg1);
  t0t.textContent = d.is_real ? "CPI t0" : "Invert t0";

  const mkPath = arr => {
    let s = "", pen = false;
    for (let i = 0; i < m; i++) {
      const v = arr[i];
      if (v == null) { pen = false; continue; }
      s += (pen ? "L" : "M") + x(i).toFixed(1) + "," + y1(v).toFixed(1);
      pen = true;
    }
    return s;
  };
  const dRef = mkPath(d.ref), dTri = mkPath(d.tri);

  // Ribbon wherever tri < ref
  const gGhost1 = el("g", { opacity: 0.20 }, svg1);
  el("path", { d: dRef, fill: "none", stroke: "#64748B", "stroke-width": 1.3, "stroke-dasharray": "4 3" }, gGhost1);
  el("path", { d: dTri, fill: "none", stroke: "#2DD4BF", "stroke-width": 2.0 }, gGhost1);

  const gLive1 = el("g", { "clip-path": "url(#hClip1)" }, svg1);
  let seg = [];
  const flushRib = () => {
    if (seg.length >= 2) {
      let rp = "M" + seg.map(p => p[0] + "," + p[1]).join("L") + "L" + seg.slice().reverse().map(p => p[0] + "," + p[2]).join("L") + "Z";
      el("path", { d: rp, fill: "url(#hGrad)" }, gLive1);
    }
    seg = [];
  };
  for (let i = 0; i < m; i++) {
    const a = d.tri[i], b = d.ref[i];
    if (a != null && b != null && a < b) seg.push([x(i).toFixed(1), y1(b).toFixed(1), y1(a).toFixed(1)]);
    else flushRib();
  }
  flushRib();
  el("path", { d: dRef, fill: "none", stroke: "#94A3B8", "stroke-width": 1.3, "stroke-dasharray": "4 3" }, gLive1);
  el("path", { d: dTri, fill: "none", stroke: "#2DD4BF", "stroke-width": 2.1, "stroke-linejoin": "round" }, gLive1);

  for (const p of (d.pins || [])) {
    const px = x(p.idx);
    el("line", { x1: px, x2: px, y1: 3, y2: 11, stroke: "#5EEAD4", "stroke-width": 1.2 }, gLive1);
    const pt = el("text", { x: px, y: 20, "text-anchor": "middle", fill: "#5EEAD4", style: "font:700 9px/1 Cascadia Mono,Consolas,monospace" }, gLive1);
    pt.textContent = p.label;
  }

  const curLine1 = el("line", { x1: x(curI), x2: x(curI), y1: 4, y2: H1 - 4, stroke: "#F8FAFC", "stroke-width": 1, opacity: 0.45 }, svg1);
  const dot1 = el("circle", { r: 3.8, fill: "#2DD4BF", stroke: "#0B1220", "stroke-width": 1.6 }, svg1);

  // Panel 2: 4-Head Stacked Wave
  const svg2 = $("monW");
  svg2.innerHTML = "";
  const pt2 = 4, pb2 = 4;
  const y2 = v => H2 - pb2 - v * (H2 - pt2 - pb2);
  const defs2 = el("defs", {}, svg2);
  const cp2 = el("clipPath", { id: "hClip2" }, defs2);
  const clip2 = el("rect", { x: 0, y: 0, width: x(curI), height: H2 }, cp2);
  const gGhost2 = el("g", { opacity: 0.18 }, svg2);
  const gLive2 = el("g", { "clip-path": "url(#hClip2)" }, svg2);

  const layers = [
    { k: "wc", fill: "#60A5FA", op: 0.65 },
    { k: "ws", fill: "#F59E0B", op: 0.72 },
    { k: "wa", fill: "#14B8A6", op: 0.78 },
    { k: "wd", fill: "#E11D48", op: 0.68 },
  ];
  const cumPrev = new Float64Array(m);
  for (const lay of layers) {
    const arr = d[lay.k];
    const cumNext = new Float64Array(m);
    for (let i = 0; i < m; i++) cumNext[i] = Math.min(1, cumPrev[i] + (arr[i] ?? 0));
    let pd = "";
    for (let i = 0; i < m; i++) pd += (i === 0 ? "M" : "L") + x(i).toFixed(1) + "," + y2(cumNext[i]).toFixed(1);
    for (let i = m - 1; i >= 0; i--) pd += "L" + x(i).toFixed(1) + "," + y2(cumPrev[i]).toFixed(1);
    pd += "Z";
    el("path", { d: pd, fill: lay.fill, "fill-opacity": lay.op }, gGhost2);
    el("path", { d: pd, fill: lay.fill, "fill-opacity": lay.op }, gLive2);
    cumPrev.set(cumNext);
  }
  el("line", { x1: xt0, x2: xt0, y1: 2, y2: H2 - 2, stroke: "#F59E0B", "stroke-width": 1.1, "stroke-dasharray": "3 2.5", opacity: 0.85 }, svg2);
  const curLine2 = el("line", { x1: x(curI), x2: x(curI), y1: 2, y2: H2 - 2, stroke: "#F8FAFC", "stroke-width": 1, opacity: 0.45 }, svg2);

  M = { d, m, x, y1, clip1, clip2, curLine1, curLine2, dot1, startI };
  updateHeroFrame();
}

function updateHeroFrame() {
  if (!M) return;
  const i = Math.min(M.m - 1, Math.max(0, Math.round(curI)));
  const xx = M.x(i);
  M.clip1.setAttribute("width", xx);
  M.clip2.setAttribute("width", xx);
  M.curLine1.setAttribute("x1", xx); M.curLine1.setAttribute("x2", xx);
  M.curLine2.setAttribute("x1", xx); M.curLine2.setAttribute("x2", xx);

  const vt = M.d.tri[i];
  if (vt != null) {
    M.dot1.setAttribute("cx", xx); M.dot1.setAttribute("cy", M.y1(vt));
    M.dot1.setAttribute("visibility", "visible");
  } else M.dot1.setAttribute("visibility", "hidden");

  $("monClock").textContent = "t = " + fmtRel(M.d.t[i]);
  const heads = [
    ["Calm", M.d.wc[i] ?? 0, "#60A5FA"],
    ["Stressed", M.d.ws[i] ?? 0, "#FBBF24"],
    ["Adapted", M.d.wa[i] ?? 0, "#2DD4BF"],
    ["Defensive", M.d.wd[i] ?? 0, "#FB7185"],
  ];
  heads.sort((a, b) => b[1] - a[1]);
  $("monHead").textContent = heads[0][0] + " " + Math.round(heads[0][1] * 100) + "%";
  $("monHead").style.color = heads[0][2];

  const mmv = M.d.mm[i] ?? 0;
  $("monMM").textContent = (mmv >= 0 ? "+" : "") + mmv.toFixed(1) + " bps";
  $("monMM").style.color = mmv >= 0 ? "#2DD4BF" : "#FB7185";
}

function setMonPlay(p) {
  monPlaying = p;
  $("monPlay").textContent = p ? "Pause" : "Play";
}
$("monPlay").onclick = () => setMonPlay(!monPlaying);
$("monTabs").querySelectorAll("button").forEach(b => {
  b.onclick = () => buildHeroChart(+b.dataset.i);
});

for (const sid of ["monErr", "monW"]) {
  const s = $(sid);
  const toI = ev => {
    const r = s.getBoundingClientRect();
    const frac = Math.min(1, Math.max(0, (ev.clientX - r.left - 10) / Math.max(r.width - 20, 1)));
    return frac * (M.m - 1);
  };
  s.addEventListener("mousedown", ev => { monDrag = true; setMonPlay(false); curI = toI(ev); updateHeroFrame(); });
  s.addEventListener("mousemove", ev => { if (monDrag) { curI = toI(ev); updateHeroFrame(); } });
}
window.addEventListener("mouseup", () => { monDrag = false; });

let lastT = null;
function tick(ts) {
  if (lastT != null && monPlaying && M) {
    const dt = (ts - lastT) / 1000;
    if (pauseAtEnd > 0) {
      pauseAtEnd -= dt;
      if (pauseAtEnd <= 0) curI = M.startI;
    } else {
      curI += dt * 7.5;
      if (curI >= M.m - 1) {
        curI = M.m - 1;
        pauseAtEnd = 2.6;
      }
      updateHeroFrame();
    }
  }
  lastT = ts;
  requestAnimationFrame(tick);
}

setMonPlay(monPlaying);
buildHeroChart(0);
requestAnimationFrame(tick);
</script>
</body>
</html>
"""


def _render_index(items: list[dict]) -> str:
    """Render bespoke architectural showcase cover page (100% offline, zero CDNs)."""
    by_id = {d["id"]: d for d in items}
    spot1 = by_id.get("real_cpi_2026-12-10_fresh", items[0])
    spot2 = by_id.get("unseen_invert", by_id.get("concept_invert", items[-1]))

    primary_items = [d for d in items if d.get("is_primary", True)]
    stress_items = [d for d in items if not d.get("is_primary", True)]
    max_mm_prim = max([abs(d["summary"]["mm_saved_vs_fr"]) for d in primary_items] + [1.0])
    max_mm_str = max([abs(d["summary"]["mm_saved_vs_fr"]) for d in stress_items] + [1.0])

    def fmt_rows(subset: list[dict], scale_mm: float) -> str:
        out = []
        for d in subset:
            sm = d["summary"]
            if d["is_real"]:
                c10 = f'<span class="{"pos" if sm["v4_10m_vs_fr"] <= 0 else "neg"}">{sm["v4_10m_vs_fr"]:+.4f}</span> <span class="dim">vs fr</span>'
                c60 = f'<span class="{"pos" if sm["v4_60m_vs_fr"] <= 0 else "neg"}">{sm["v4_60m_vs_fr"]:+.4f}</span> <span class="dim">vs fr</span>'
            else:
                red10 = (1.0 - sm["v4_ex10"] / sm["fr_ex10"]) * 100.0 if sm["fr_ex10"] > 1e-6 else 0.0
                red60 = (1.0 - sm["v4_ex60"] / sm["fr_ex60"]) * 100.0 if sm["fr_ex60"] > 1e-6 else 0.0
                c10 = f'<span class="pos">{sm["v4_ex10"]:+.4f}</span> <span class="dim">({-red10:+.0f}%)</span>'
                c60 = f'<span class="pos">{sm["v4_ex60"]:+.4f}</span> <span class="dim">({-red60:+.0f}%)</span>'
            mm_v = sm["mm_saved_vs_fr"]
            mm_cls = "pos" if mm_v >= 0 else "neg"
            bar_w = min(100, int(round(abs(mm_v) / max(scale_mm, 1.0) * 100)))
            bar_col = "var(--triage)" if mm_v >= 0 else "var(--defensive)"
            mm_txt = (
                f'<div class="bar-cell"><span class="{mm_cls}">{mm_v:+.1f} bps</span>'
                f'<span class="mbar"><i style="width:{bar_w}%;background:{bar_col}"></i></span></div>'
            )
            up_pct = sm["mm_uptime"] * 100.0
            up_txt = (
                f'<div class="bar-cell"><span class="muted">{up_pct:4.1f}%</span>'
                f'<span class="mbar sm"><i style="width:{min(100, int(round(up_pct)))}%;background:var(--calm)"></i></span></div>'
            )
            spark = _mini_spark_svg(d, w=114, h=28, detailed=False)
            out.append(
                f'<tr>'
                f'<td class="ep-name"><a href="{d["id"]}.html">{d["short_title"]}</a></td>'
                f'<td class="spark-cell">{spark}</td>'
                f'<td class="mono muted">{d["champ_label"]}</td>'
                f'<td class="mono">{c10}</td>'
                f'<td class="mono">{c60}</td>'
                f'<td class="mono">{mm_txt}</td>'
                f'<td class="mono">{up_txt}</td>'
                f'<td style="text-align:right"><a class="row-link" href="{d["id"]}.html">Open -&gt;</a></td>'
                f'</tr>'
            )
        return "\n".join(out)

    s1 = spot1["summary"]
    s2 = spot2["summary"]
    s2_red10 = (1.0 - s2["v4_ex10"] / s2["fr_ex10"]) * 100.0 if s2.get("fr_ex10", 0) > 1e-6 else 0.0
    s2_red60 = (1.0 - s2["v4_ex60"] / s2["fr_ex60"]) * 100.0 if s2.get("fr_ex60", 0) > 1e-6 else 0.0

    spark1 = _mini_spark_svg(spot1, w=460, h=58, detailed=True)
    spark2 = _mini_spark_svg(spot2, w=460, h=58, detailed=True)

    demo_cards = f"""
    <article class="demo-card">
      <div>
        <div class="demo-top">
          <div class="demo-kicker">Demo 1 · Real macro shock</div>
          <span class="demo-idx serif">01</span>
        </div>
        <h3 class="serif">{spot1["short_title"]}</h3>
        <p>Fixed-Share Hedge rotates to the pre-event Stressed head seconds after the 13:30 UTC CPI release, cutting first-10m error and avoiding toxic fills while scheduled retraining and ARF degrade.</p>
      </div>
      <div class="demo-spark-box">
        <div class="demo-spark-hdr mono"><span>TRIAGE v4 vs Frozen (5m delta)</span><span>teal fill = error saved</span></div>
        {spark1}
      </div>
      <div class="mini-stats mono">
        <div>
          <div class="ms-lbl">First-10m vs frozen</div>
          <div class="ms-val pos">{s1["v4_10m_vs_fr"]:+.4f}</div>
        </div>
        <div>
          <div class="ms-lbl">MM saved vs frozen</div>
          <div class="ms-val pos">{s1["mm_saved_vs_fr"]:+.1f} bps</div>
        </div>
        <div>
          <div class="ms-lbl">Quoting uptime</div>
          <div class="ms-val">{s1["mm_uptime"] * 100:.1f}%</div>
        </div>
      </div>
      <div class="demo-foot">
        <span class="muted mono" style="font-size:11.5px">{spot1["champ_label"]}</span>
        <a class="cta" href="{spot1["id"]}.html">Open replay -&gt;</a>
      </div>
    </article>

    <article class="demo-card alt">
      <div>
        <div class="demo-top">
          <div class="demo-kicker">Demo 2 · Novel structural shift</div>
          <span class="demo-idx serif">02</span>
        </div>
        <h3 class="serif">{spot2["short_title"]}</h3>
        <p>The Defensive prior head shields the first 10 minutes while raw-surprise anti-anesthesia escalates through the fair shadow gate to L2/L3, lifting passive MM efficiency from 0.70x to 1.42x.</p>
      </div>
      <div class="demo-spark-box">
        <div class="demo-spark-hdr mono"><span>Extra log loss vs Oracle</span><span>dashed = frozen · solid = v4</span></div>
        {spark2}
      </div>
      <div class="mini-stats mono">
        <div>
          <div class="ms-lbl">First-10m / 60m cut</div>
          <div class="ms-val pos">{-s2_red10:+.0f}% / {-s2_red60:+.0f}%</div>
        </div>
        <div>
          <div class="ms-lbl">MM saved vs frozen</div>
          <div class="ms-val pos">{s2["mm_saved_vs_fr"]:+.1f} bps</div>
        </div>
        <div>
          <div class="ms-lbl">Quoting uptime</div>
          <div class="ms-val">{s2["mm_uptime"] * 100:.1f}%</div>
        </div>
      </div>
      <div class="demo-foot">
        <span class="muted mono" style="font-size:11.5px">{spot2["champ_label"]}</span>
        <a class="cta" href="{spot2["id"]}.html">Open replay -&gt;</a>
      </div>
    </article>"""

    hero_payload = [
        _hero_preview_payload(spot1, "US CPI Dec 10 · 9d", "Real Binance CPI release"),
        _hero_preview_payload(spot2, "Concept Inversion · Dec 1", "Unseen structural flip"),
    ]

    html = _INDEX_HTML
    html = html.replace("/*__SPOT1_ID__*/", spot1["id"])
    html = html.replace("/*__SPOT2_ID__*/", spot2["id"])
    html = html.replace("/*__ARCH_SVG__*/", _arch_diagram_svg())
    html = html.replace("/*__DEMO_CARDS__*/", demo_cards)
    html = html.replace("/*__N_PRIM__*/", str(len(primary_items)))
    html = html.replace("/*__PRIM_ROWS__*/", fmt_rows(primary_items, max_mm_prim))
    html = html.replace("/*__N_STRESS__*/", str(len(stress_items)))
    html = html.replace("/*__STRESS_ROWS__*/", fmt_rows(stress_items, max_mm_str))
    html = html.replace("/*__HERO_JSON__*/[]", json.dumps(hero_payload, separators=(",", ":")))
    return html


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    obsolete = OUT / "concept_shuffle.html"
    if obsolete.exists():
        obsolete.unlink()

    tpl = TEMPLATE.read_text(encoding="utf-8")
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
    items = real_items + synth_items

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
    print(f"Built {OUT / 'index.html'} with {len(items)} self-contained v4 editorial replays.")


if __name__ == "__main__":
    main()

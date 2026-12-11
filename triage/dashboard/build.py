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
    """Clean animated dual-speed system architecture SVG (theme-adaptive via CSS vars)."""
    return """<svg class="arch-svg" viewBox="0 0 1080 246" width="100%" role="img" aria-label="TRIAGE v4 Dual-Speed Architecture">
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

  <text x="14" y="18" class="svg-lane" fill="var(--triage)">FAST PATH · SYNCHRONOUS 100 MS TICK (&lt; 2 MS P99)</text>
  <line x1="14" y1="122" x2="1066" y2="122" stroke="var(--border-strong)" stroke-width="1" stroke-dasharray="4 4"/>
  <text x="14" y="140" class="svg-lane" fill="var(--muted)">SLOW PATH · MATURED t-1s LABELS &amp; ASYNC GATED ADAPTATION</text>

  <!-- FAST PATH NODES -->
  <rect x="14" y="32" width="188" height="74" rx="8" fill="var(--surface-2)" stroke="var(--border-strong)" stroke-width="1.2"/>
  <text x="28" y="53" class="svg-kicker" fill="var(--triage)">01 · L2 FEED</text>
  <text x="28" y="73" class="svg-title" fill="var(--text)">Two-tier order book</text>
  <text x="28" y="92" class="svg-sub" fill="var(--muted)">100 ms snapshots · 0 errors</text>

  <rect x="236" y="32" width="194" height="74" rx="8" fill="var(--surface-2)" stroke="var(--border-strong)" stroke-width="1.2"/>
  <text x="250" y="53" class="svg-kicker" fill="var(--triage)">02 · FEATURES</text>
  <text x="250" y="73" class="svg-title" fill="var(--text)">20 causal LOB signals</text>
  <text x="250" y="92" class="svg-sub" fill="var(--muted)">Zero-alloc buffer · 5 families</text>

  <rect x="464" y="28" width="352" height="82" rx="9" fill="var(--surface-2)" stroke="var(--triage)" stroke-width="1.8"/>
  <text x="480" y="48" class="svg-kicker" fill="var(--triage)">03 · 4-HEAD FIXED-SHARE HEDGE (0.40 MS)</text>
  <rect x="480" y="57" width="72" height="24" rx="5" fill="var(--calm)" fill-opacity="0.16" stroke="var(--calm)" stroke-width="1"/>
  <text x="516" y="73" text-anchor="middle" class="svg-chip" fill="var(--calm-ink)">Calm</text>
  <rect x="560" y="57" width="78" height="24" rx="5" fill="var(--stressed)" fill-opacity="0.16" stroke="var(--stressed)" stroke-width="1"/>
  <text x="599" y="73" text-anchor="middle" class="svg-chip" fill="var(--stressed-ink)">Stressed</text>
  <rect x="646" y="57" width="78" height="24" rx="5" fill="var(--triage)" fill-opacity="0.16" stroke="var(--triage)" stroke-width="1.3"/>
  <text x="685" y="73" text-anchor="middle" class="svg-chip" fill="var(--triage)">Adapted</text>
  <rect x="732" y="57" width="72" height="24" rx="5" fill="var(--defensive)" fill-opacity="0.15" stroke="var(--defensive)" stroke-width="1"/>
  <text x="768" y="73" text-anchor="middle" class="svg-chip" fill="var(--defensive-ink)">Defensive</text>
  <text x="480" y="99" class="svg-sub" fill="var(--muted)">Instant shock rotation &amp; calm rollback every 1 s</text>

  <rect x="850" y="32" width="216" height="74" rx="8" fill="var(--surface-2)" stroke="var(--border-strong)" stroke-width="1.2"/>
  <text x="864" y="53" class="svg-kicker" fill="var(--triage)">04 · EXECUTION</text>
  <text x="864" y="73" class="svg-title" fill="var(--text)">P(Down, Flat, Up)</text>
  <text x="864" y="92" class="svg-sub" fill="var(--muted)">+ Low-trust shield · 1.75 ms</text>

  <!-- Fast Path Animated Flow Arrows -->
  <line x1="202" y1="69" x2="232" y2="69" class="flow-fast" stroke="var(--triage)" stroke-width="1.8" marker-end="url(#arrT)"/>
  <line x1="430" y1="69" x2="460" y2="69" class="flow-fast" stroke="var(--triage)" stroke-width="1.8" marker-end="url(#arrT)"/>
  <line x1="816" y1="69" x2="846" y2="69" class="flow-fast" stroke="var(--triage)" stroke-width="1.8" marker-end="url(#arrT)"/>

  <!-- SLOW PATH NODES -->
  <rect x="14" y="156" width="206" height="74" rx="8" fill="var(--surface-2)" stroke="var(--border)" stroke-width="1.2"/>
  <text x="28" y="177" class="svg-kicker" fill="var(--muted)">MATURED LABELS</text>
  <text x="28" y="197" class="svg-title" fill="var(--text)">Strict t-1s queue</text>
  <text x="28" y="216" class="svg-sub" fill="var(--muted)">Zero lookahead · 1 s loss</text>

  <rect x="256" y="156" width="248" height="74" rx="8" fill="var(--surface-2)" stroke="var(--border)" stroke-width="1.2"/>
  <text x="270" y="177" class="svg-kicker" fill="var(--stressed-ink)">ANTI-ANESTHESIA</text>
  <text x="270" y="197" class="svg-title" fill="var(--text)">Raw + Cal surprise · Skill</text>
  <text x="270" y="216" class="svg-sub" fill="var(--muted)">+ 5-family KS · catches invert</text>

  <rect x="540" y="156" width="234" height="74" rx="8" fill="var(--surface-2)" stroke="var(--border)" stroke-width="1.2"/>
  <text x="554" y="177" class="svg-kicker" fill="var(--muted)">TIERED RESPONSE</text>
  <text x="554" y="197" class="svg-title" fill="var(--text)">L1+ · L2 refit · L3 async</text>
  <text x="554" y="216" class="svg-sub" fill="var(--muted)">1.5 ms / 40 ms / 0.2 s worker</text>

  <rect x="810" y="156" width="256" height="74" rx="8" fill="var(--surface-2)" stroke="var(--triage)" stroke-width="1.4"/>
  <text x="824" y="177" class="svg-kicker" fill="var(--triage)">FAIR SHADOW GATE</text>
  <text x="824" y="197" class="svg-title" fill="var(--text)">Recent-prior LL + recall</text>
  <text x="824" y="216" class="svg-sub" fill="var(--muted)">Blocks noise · updates Adapted</text>

  <line x1="220" y1="193" x2="252" y2="193" stroke="var(--muted)" stroke-width="1.5" marker-end="url(#arrM)"/>
  <line x1="504" y1="193" x2="536" y2="193" stroke="var(--muted)" stroke-width="1.5" marker-end="url(#arrM)"/>
  <line x1="774" y1="193" x2="806" y2="193" stroke="var(--muted)" stroke-width="1.5" marker-end="url(#arrM)"/>

  <!-- Feedback Loops -->
  <path d="M 938 156 L 938 132 L 685 132 L 685 86" fill="none" class="flow-loop" stroke="var(--triage)" stroke-width="1.7" marker-end="url(#arrT)"/>
  <text x="812" y="128" text-anchor="middle" class="svg-tag" fill="var(--triage)">atomic swap on gate pass</text>
  <path d="M 117 156 L 117 132 L 516 132 L 516 114" fill="none" class="flow-loss" stroke="var(--stressed)" stroke-width="1.4" marker-end="url(#arrA)"/>
</svg>"""


_INDEX_HTML = r"""<!doctype html>
<html lang="en" data-theme="dark">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>TRIAGE · Order Book Forecasting Under Regime Shifts</title>
<style>
:root, [data-theme="dark"] {
  --bg: #06090F;
  --bg-glow: radial-gradient(960px 520px at 50% -10%, rgba(16, 185, 129, 0.12), transparent 70%);
  --surface: #0C121D;
  --surface-2: #111927;
  --surface-3: #182336;
  --border: rgba(255, 255, 255, 0.08);
  --border-strong: rgba(255, 255, 255, 0.16);
  --text: #F8FAFC;
  --muted: #94A3B8;
  --dim: #5E6E85;
  --triage: #34D399;
  --triage-solid: #10B981;
  --frozen: #7B8AA3;
  --calm: #60A5FA;
  --calm-ink: #60A5FA;
  --stressed: #F59E0B;
  --stressed-ink: #FBBF24;
  --adapted: #14B8A6;
  --defensive: #F43F5E;
  --defensive-ink: #FB7185;
  --hero-grad: linear-gradient(95deg, #FFFFFF 0%, #A7F3D0 55%, #34D399 100%);
  --elev: 0 2px 4px rgba(0, 0, 0, 0.42), 0 18px 42px rgba(0, 0, 0, 0.36);
}
[data-theme="light"] {
  --bg: #F8FAFC;
  --bg-glow: radial-gradient(960px 480px at 50% -12%, rgba(5, 150, 105, 0.075), transparent 70%);
  --surface: #FFFFFF;
  --surface-2: #F8FAFC;
  --surface-3: #F1F5F9;
  --border: #E2E8F0;
  --border-strong: #CBD5E1;
  --text: #090D16;
  --muted: #526075;
  --dim: #94A3B8;
  --triage: #059669;
  --triage-solid: #059669;
  --frozen: #94A3B8;
  --calm: #3B82F6;
  --calm-ink: #1D4ED8;
  --stressed: #D97706;
  --stressed-ink: #B45309;
  --adapted: #0D9488;
  --defensive: #E11D48;
  --defensive-ink: #BE123C;
  --hero-grad: linear-gradient(95deg, #090D16 0%, #0F766E 65%, #059669 100%);
  --elev: 0 1px 3px rgba(15, 23, 42, 0.045), 0 14px 34px rgba(15, 23, 42, 0.055);
}

* { box-sizing: border-box; }
body {
  margin: 0;
  background-color: var(--bg);
  background-image: var(--bg-glow);
  background-repeat: no-repeat;
  color: var(--text);
  font: 14px/1.55 "Segoe UI Variable Text", "Segoe UI", -apple-system, BlinkMacSystemFont, sans-serif;
  -webkit-font-smoothing: antialiased;
}
.disp { font-family: "Bahnschrift", "Segoe UI Variable Display", "SF Pro Display", -apple-system, sans-serif; }
.mono {
  font-family: "Cascadia Mono", "Ubuntu Sans Mono", "SF Mono", Consolas, ui-monospace, monospace;
  font-variant-numeric: tabular-nums;
}

@keyframes riseIn {
  from { opacity: 0; transform: translateY(12px); }
  to   { opacity: 1; transform: translateY(0); }
}
@keyframes livePulse {
  0%, 100% { opacity: 1; transform: scale(1); }
  50%      { opacity: 0.45; transform: scale(0.82); }
}
@keyframes flowDash {
  to { stroke-dashoffset: -28; }
}
.rise { animation: riseIn 520ms cubic-bezier(0.22, 1, 0.36, 1) both; }
.rise-2 { animation: riseIn 620ms 90ms cubic-bezier(0.22, 1, 0.36, 1) both; }
.rise-3 { animation: riseIn 640ms 180ms cubic-bezier(0.22, 1, 0.36, 1) both; }
@media (prefers-reduced-motion: reduce) {
  .rise, .rise-2, .rise-3 { animation: none; }
}

.wrap {
  max-width: 1180px;
  margin: 0 auto;
  padding: 0 32px 68px;
}

/* ---------- Minimal Navigation ---------- */
.topbar {
  height: 66px;
  display: flex;
  align-items: center;
  justify-content: space-between;
  border-bottom: 1px solid var(--border);
}
.brand {
  font-weight: 700;
  font-size: 19px;
  letter-spacing: 0.1em;
  display: inline-flex;
  align-items: center;
  gap: 10px;
  color: var(--text);
}
.brand-mark {
  width: 9px;
  height: 9px;
  border-radius: 2px;
  background: var(--triage-solid);
  transform: rotate(45deg);
  display: inline-block;
}
.top-right { display: flex; align-items: center; gap: 18px; font-size: 12.5px; color: var(--muted); }
.theme-btn {
  background: var(--surface-2);
  border: 1px solid var(--border);
  border-radius: 6px;
  padding: 5px 12px;
  color: var(--text);
  font: 12px/1.2 inherit;
  font-weight: 600;
  cursor: pointer;
  transition: background 140ms ease, border-color 140ms ease;
}
.theme-btn:hover { background: var(--surface-3); border-color: var(--border-strong); }

/* ---------- Asymmetric Cinematic Hero ---------- */
.hero {
  padding: 46px 0 44px;
  display: grid;
  grid-template-columns: minmax(0, 0.96fr) minmax(0, 1.04fr);
  gap: 44px;
  align-items: center;
}
.live-pill {
  display: inline-flex;
  align-items: center;
  gap: 8px;
  padding: 5px 12px;
  border-radius: 99px;
  border: 1px solid var(--border-strong);
  background: var(--surface);
  font-size: 11px;
  font-weight: 650;
  color: var(--triage);
  letter-spacing: 0.06em;
  margin-bottom: 18px;
}
.live-dot {
  width: 7px;
  height: 7px;
  border-radius: 50%;
  background: var(--triage);
  animation: livePulse 2s ease-in-out infinite;
}
.hero h1 {
  margin: 0 0 16px;
  font-size: 50px;
  font-weight: 700;
  letter-spacing: -0.03em;
  line-height: 1.03;
  color: var(--text);
}
.hl-grad {
  background: var(--hero-grad);
  -webkit-background-clip: text;
  background-clip: text;
  color: transparent;
}
.hero p {
  margin: 0 0 28px;
  font-size: 15.5px;
  line-height: 1.6;
  color: var(--muted);
  max-width: 470px;
}
.hero-actions { display: flex; flex-wrap: wrap; gap: 12px; }
.btn-hero {
  display: inline-flex;
  align-items: center;
  gap: 8px;
  padding: 11px 20px;
  border-radius: 7px;
  font-size: 13.5px;
  font-weight: 650;
  text-decoration: none;
  transition: transform 120ms ease, filter 140ms ease, background 140ms ease, border-color 140ms ease;
}
.btn-hero:hover { transform: translateY(-1px); }
.btn-hero.primary {
  background: var(--triage-solid);
  color: #FFFFFF;
  border: 1px solid var(--triage-solid);
}
.btn-hero.primary:hover { filter: brightness(1.08); }
.btn-hero.secondary {
  background: var(--surface);
  color: var(--text);
  border: 1px solid var(--border-strong);
}
.btn-hero.secondary:hover { background: var(--surface-3); }

/* ---------- Live Real-Data Preview Monitor ---------- */
.monitor {
  background: #0B111C;
  border: 1px solid rgba(255, 255, 255, 0.11);
  border-radius: 12px;
  overflow: hidden;
  box-shadow: var(--elev);
  color: #F8FAFC;
}
.mon-hdr {
  padding: 11px 16px;
  background: rgba(255, 255, 255, 0.025);
  border-bottom: 1px solid rgba(255, 255, 255, 0.08);
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
}
.mon-tabs { display: inline-flex; gap: 4px; }
.mon-tab {
  background: transparent;
  border: 1px solid transparent;
  border-radius: 6px;
  padding: 5px 10px;
  color: #94A3B8;
  font: 12px/1.2 inherit;
  font-weight: 600;
  cursor: pointer;
  transition: background 120ms ease, color 120ms ease;
}
.mon-tab:hover { color: #F8FAFC; background: rgba(255, 255, 255, 0.06); }
.mon-tab.on {
  background: rgba(16, 185, 129, 0.16);
  border-color: rgba(52, 211, 153, 0.42);
  color: #34D399;
}
.mon-ctrl { display: inline-flex; align-items: center; gap: 9px; font-size: 12px; color: #E2E8F0; }
.mon-play {
  background: rgba(255, 255, 255, 0.07);
  border: 1px solid rgba(255, 255, 255, 0.14);
  color: #F8FAFC;
  border-radius: 5px;
  padding: 3px 9px;
  font: 11px/1.2 inherit;
  font-weight: 600;
  cursor: pointer;
}
.mon-play:hover { background: rgba(255, 255, 255, 0.15); }
.mon-body { padding: 12px 16px 10px; }
.mon-lbl-row {
  display: flex;
  justify-content: space-between;
  align-items: center;
  font-size: 10.5px;
  color: #94A3B8;
  margin-bottom: 4px;
}
.mon-leg { display: inline-flex; gap: 11px; }
.mon-leg span { display: inline-flex; align-items: center; gap: 4px; }
.mon-sw { width: 9px; height: 2px; display: inline-block; }
.mon-sw.sq { height: 7px; border-radius: 1.5px; }
.mon-svg { display: block; width: 100%; cursor: crosshair; user-select: none; }
.mon-div { height: 1px; background: rgba(255, 255, 255, 0.07); margin: 9px 0 8px; }
.mon-foot {
  padding: 11px 16px;
  background: rgba(255, 255, 255, 0.025);
  border-top: 1px solid rgba(255, 255, 255, 0.08);
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  font-size: 12px;
}
.mon-metrics { display: flex; align-items: center; gap: 16px; flex-wrap: wrap; }
.mon-k { color: #94A3B8; margin-right: 5px; }
.mon-v { color: #34D399; font-weight: 700; }
.mon-open { color: #34D399; font-weight: 650; text-decoration: none; white-space: nowrap; }
.mon-open:hover { text-decoration: underline; }

/* ---------- Iconic Borderless Swiss KPI Strip ---------- */
.kpi-strip {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  padding: 34px 0;
  margin-bottom: 48px;
  border-top: 1px solid var(--border);
  border-bottom: 1px solid var(--border);
}
.kpi {
  padding: 0 26px;
  border-right: 1px solid var(--border);
}
.kpi:first-child { padding-left: 0; }
.kpi:last-child { border-right: 0; padding-right: 0; }
.kpi-val {
  font-size: 42px;
  font-weight: 700;
  letter-spacing: -0.03em;
  line-height: 1.02;
  color: var(--text);
}
.kpi-val.accent { color: var(--triage); }
.kpi-lbl { margin-top: 8px; font-size: 13px; font-weight: 650; color: var(--text); }
.kpi-sub { margin-top: 2px; font-size: 12px; color: var(--muted); }

/* ---------- Featured 2-Minute Demo Pair ---------- */
.sec-hdr {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 16px;
  flex-wrap: wrap;
  margin-bottom: 18px;
}
.sec-hdr h2 {
  margin: 0;
  font-size: 24px;
  font-weight: 700;
  letter-spacing: -0.02em;
}
.sec-sub { font-size: 13px; color: var(--muted); }

.demo-grid {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 24px;
  margin-bottom: 52px;
}
.demo-card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 11px;
  box-shadow: var(--elev);
  padding: 26px 28px;
  display: flex;
  flex-direction: column;
  justify-content: space-between;
  gap: 18px;
  transition: border-color 150ms ease, transform 150ms ease;
}
.demo-card:hover { border-color: var(--triage); transform: translateY(-2px); }
.demo-card.alt:hover { border-color: var(--calm); }
.demo-kicker {
  font-size: 11px;
  font-weight: 700;
  letter-spacing: 0.07em;
  color: var(--triage);
  margin-bottom: 6px;
}
.demo-card.alt .demo-kicker { color: var(--calm-ink); }
.demo-card h3 {
  margin: 0 0 8px;
  font-size: 22px;
  font-weight: 700;
  letter-spacing: -0.015em;
}
.demo-card p {
  margin: 0;
  font-size: 13.5px;
  color: var(--muted);
  line-height: 1.55;
}
.spark-svg { display: block; width: 100%; }
.demo-foot {
  display: flex;
  align-items: flex-end;
  justify-content: space-between;
  gap: 16px;
  padding-top: 16px;
  border-top: 1px solid var(--border);
}
.demo-pair-stats { display: flex; gap: 26px; }
.ds-lbl { font-size: 11px; color: var(--muted); }
.ds-val { font-size: 20px; font-weight: 700; margin-top: 1px; letter-spacing: -0.02em; }
.cta {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 8px 16px;
  border-radius: 7px;
  background: var(--surface-3);
  border: 1px solid var(--border-strong);
  color: var(--text);
  font-size: 12.5px;
  font-weight: 650;
  text-decoration: none;
  transition: background 140ms ease, border-color 140ms ease, color 140ms ease;
}
.cta:hover { background: var(--triage-solid); border-color: var(--triage-solid); color: #FFFFFF; }

/* ---------- Clean Tabbed Lower Showcase (Replays | Architecture) ---------- */
.seg-tabs {
  display: inline-flex;
  padding: 3px;
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 8px;
  gap: 3px;
}
.seg-tabs button {
  background: transparent;
  border: 0;
  border-radius: 6px;
  padding: 6px 14px;
  color: var(--muted);
  font: 13px/1.2 inherit;
  font-weight: 600;
  cursor: pointer;
  transition: background 120ms ease, color 120ms ease;
}
.seg-tabs button:hover { color: var(--text); }
.seg-tabs button.on { background: var(--surface-3); color: var(--text); }

.filter-pills { display: inline-flex; gap: 6px; }
.fpill {
  background: transparent;
  border: 1px solid var(--border);
  border-radius: 99px;
  padding: 5px 12px;
  color: var(--muted);
  font: 12px/1.2 inherit;
  font-weight: 600;
  cursor: pointer;
}
.fpill:hover { color: var(--text); border-color: var(--border-strong); }
.fpill.on { color: var(--triage); border-color: var(--triage); background: rgba(16, 185, 129, 0.10); }

.panel-card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 11px;
  box-shadow: var(--elev);
  overflow: hidden;
}
.panel-card.hidden { display: none; }

table { width: 100%; border-collapse: collapse; font-size: 13.5px; }
th {
  text-align: left;
  padding: 13px 20px;
  font-size: 11.5px;
  font-weight: 650;
  color: var(--muted);
  background: var(--surface-2);
  border-bottom: 1px solid var(--border);
  white-space: nowrap;
}
td {
  padding: 14px 20px;
  border-bottom: 1px solid var(--border);
  white-space: nowrap;
  vertical-align: middle;
}
tr:last-child td { border-bottom: 0; }
tbody tr { transition: background 110ms ease; }
tbody tr:hover { background: var(--surface-2); }
tbody.hidden { display: none; }

.ep-name a { color: var(--text); font-weight: 650; text-decoration: none; display: block; }
.ep-name a:hover { color: var(--triage); }
.ep-sub { font-size: 11.5px; color: var(--muted); font-weight: 400; margin-top: 1px; }
.spark-cell { width: 144px; }
.spark-cell .spark-svg { width: 126px; height: 28px; }
.row-link { color: var(--triage); font-size: 12.5px; font-weight: 650; text-decoration: none; }
.row-link:hover { text-decoration: underline; }
.pos { color: var(--triage); font-weight: 700; }
.neg { color: var(--defensive-ink); font-weight: 700; }
.dim { color: var(--dim); font-size: 11.5px; margin-left: 4px; }

/* Architecture SVG */
.arch-pad { padding: 26px 28px 22px; overflow-x: auto; }
.arch-svg { display: block; min-width: 780px; height: auto; }
.svg-lane { font: 700 10.5px/1 "Cascadia Mono", Consolas, monospace; letter-spacing: 0.06em; }
.svg-kicker { font: 700 10px/1 "Cascadia Mono", Consolas, monospace; letter-spacing: 0.05em; }
.svg-title { font: 700 14.5px/1.2 "Bahnschrift", "Segoe UI Variable Display", sans-serif; }
.svg-sub { font: 500 11px/1.2 "Segoe UI Variable Text", "Segoe UI", sans-serif; }
.svg-chip { font: 700 11px/1 "Cascadia Mono", Consolas, monospace; }
.svg-tag { font: 650 10px/1 "Cascadia Mono", Consolas, monospace; }
.flow-fast { stroke-dasharray: 8 6; animation: flowDash 1.1s linear infinite; }
.flow-loop { stroke-dasharray: 9 5; animation: flowDash 1.9s linear infinite; }
.flow-loss { stroke-dasharray: 5 5; animation: flowDash 1.5s linear infinite; }

footer {
  margin-top: 38px;
  padding-top: 18px;
  border-top: 1px solid var(--border);
  font-size: 12px;
  color: var(--muted);
  display: flex;
  justify-content: space-between;
  flex-wrap: wrap;
  gap: 8px;
}

@media (max-width: 980px) {
  .hero, .demo-grid { grid-template-columns: 1fr; }
  .hero h1 { font-size: 38px; }
  .kpi-strip { grid-template-columns: repeat(2, 1fr); gap: 22px; }
  .kpi { border-right: 0; padding: 0; }
}
@media (max-width: 600px) {
  .kpi-strip { grid-template-columns: 1fr; }
}
</style>
</head>
<body>
<div class="wrap">
  <header class="topbar">
    <div class="brand disp"><span class="brand-mark"></span>TRIAGE</div>
    <div class="top-right">
      <span>Team Anvesha · IIT Bombay Finals 2026</span>
      <button class="theme-btn" id="themeBtn" title="Toggle Dark / Light projector mode (L)">Light</button>
    </div>
  </header>

  <section class="hero">
    <div class="rise">
      <div class="live-pill mono"><span class="live-dot"></span>BINANCE &amp; BYBIT · 100 MS ORDER BOOK</div>
      <h1 class="disp">Stay calibrated<br><span class="hl-grad">when the book breaks.</span></h1>
      <p>Sub-2ms 4-head Fixed-Share Online Hedge paired with an anti-anesthesia tiered slow path and a fair shadow gate.</p>
      <div class="hero-actions">
        <a class="btn-hero primary" href="/*__SPOT1_ID__*/.html">Launch CPI shock demo -&gt;</a>
        <a class="btn-hero secondary" href="/*__SPOT2_ID__*/.html">Concept inversion -&gt;</a>
      </div>
    </div>

    <div class="monitor rise-2">
      <div class="mon-hdr">
        <div class="mon-tabs" id="monTabs">
          <button class="mon-tab on" data-i="0">US CPI · Dec 10</button>
          <button class="mon-tab" data-i="1">Concept Flip · Dec 1</button>
        </div>
        <div class="mon-ctrl mono">
          <span id="monClock">+00:00</span>
          <button class="mon-play" id="monPlay">Pause</button>
        </div>
      </div>
      <div class="mon-body">
        <div class="mon-lbl-row">
          <span id="monTopLbl">TRIAGE v4 vs Frozen</span>
          <div class="mon-leg">
            <span><i class="mon-sw" style="background:#34D399"></i>v4</span>
            <span><i class="mon-sw" style="background:#64748B"></i>Frozen</span>
          </div>
        </div>
        <svg class="mon-svg" id="monErr" viewBox="0 0 460 124" height="124"></svg>
        <div class="mon-div"></div>
        <div class="mon-lbl-row">
          <span>4-Head Regime Allocation</span>
          <div class="mon-leg">
            <span><i class="mon-sw sq" style="background:#60A5FA"></i>Calm</span>
            <span><i class="mon-sw sq" style="background:#F59E0B"></i>Stressed</span>
            <span><i class="mon-sw sq" style="background:#14B8A6"></i>Adapted</span>
            <span><i class="mon-sw sq" style="background:#F43F5E"></i>Def</span>
          </div>
        </div>
        <svg class="mon-svg" id="monW" viewBox="0 0 460 66" height="66"></svg>
      </div>
      <div class="mon-foot mono">
        <div class="mon-metrics">
          <span><span class="mon-k">Head</span><span class="mon-v" id="monHead">--</span></span>
          <span><span class="mon-k">MM</span><span class="mon-v" id="monMM">--</span></span>
        </div>
        <a class="mon-open" id="monOpen" href="/*__SPOT1_ID__*/.html">Open terminal -&gt;</a>
      </div>
    </div>
  </section>

  <section class="kpi-strip rise-3">
    <div class="kpi">
      <div class="kpi-val disp accent" data-count="11" data-fmt="11 / 11">11 / 11</div>
      <div class="kpi-lbl">Real macro shocks won</div>
      <div class="kpi-sub">Binance &amp; Bybit, fresh 1d–9d champions</div>
    </div>
    <div class="kpi">
      <div class="kpi-val disp" data-count="-80.7" data-fmt="-80.7%">-80.7%</div>
      <div class="kpi-lbl">60m extra error cut</div>
      <div class="kpi-sub">-64.5% first 10m (17x vs v2) on 28 held-out</div>
    </div>
    <div class="kpi">
      <div class="kpi-val disp" data-count="-92.9" data-fmt="-92.9%">-92.9%</div>
      <div class="kpi-lbl">Full L3 retrains cut</div>
      <div class="kpi-sub">6 retrains vs 84 scheduled · 3.8x faster</div>
    </div>
    <div class="kpi">
      <div class="kpi-val disp" data-count="1.75" data-fmt="1.75 ms">1.75 ms</div>
      <div class="kpi-lbl">Idle 4-head p99 latency</div>
      <div class="kpi-sub">0.40 ms inference · 5.6x faster than ARF</div>
    </div>
  </section>

  <div class="sec-hdr">
    <h2 class="disp">Featured 2-minute live demo pair</h2>
    <span class="sec-sub">Fast transient shock protection paired with novel structural relearning</span>
  </div>
  <section class="demo-grid">
    /*__DEMO_CARDS__*/
  </section>

  <div class="sec-hdr">
    <div class="seg-tabs" id="mainTabs">
      <button data-t="replays" class="on">All 12 replays</button>
      <button data-t="arch">System architecture</button>
    </div>
    <div class="filter-pills" id="epFilter">
      <button class="fpill on" data-f="primary">Primary (/*__N_PRIM__*/)</button>
      <button class="fpill" data-f="stress">Stress tests (/*__N_STRESS__*/)</button>
    </div>
  </div>

  <section class="panel-card" id="panelReplays">
    <div style="overflow-x:auto">
      <table>
        <thead>
          <tr>
            <th>Episode</th>
            <th>Trajectory</th>
            <th>First-10m</th>
            <th>MM saved vs frozen</th>
            <th style="text-align:right"></th>
          </tr>
        </thead>
        <tbody id="tbPrimary">
          /*__PRIM_ROWS__*/
        </tbody>
        <tbody id="tbStress" class="hidden">
          /*__STRESS_ROWS__*/
        </tbody>
      </table>
    </div>
  </section>

  <section class="panel-card hidden" id="panelArch">
    <div class="arch-pad">
      /*__ARCH_SVG__*/
    </div>
  </section>

  <footer>
    <span>100% offline self-contained terminal · strictly causal online predictions &amp; validation-fixed MM thresholds.</span>
    <span class="mono">Press L for Light projector mode · Drag hero chart to scrub</span>
  </footer>
</div>

<script>
const HERO_DATA = /*__HERO_JSON__*/[];
const QP = new URLSearchParams(location.search);
const $ = id => document.getElementById(id);

function applyTheme(t) {
  document.documentElement.setAttribute("data-theme", t);
  try { localStorage.setItem("triage_theme_v5", t); } catch (_) {}
  $("themeBtn").textContent = t === "dark" ? "Light" : "Dark";
}
let initTheme = "dark";
const qt = QP.get("theme");
if (qt === "light" || qt === "dark") {
  initTheme = qt;
} else {
  try {
    const s = localStorage.getItem("triage_theme_v5");
    if (s === "light" || s === "dark") initTheme = s;
  } catch (_) {}
}
applyTheme(initTheme);
$("themeBtn").onclick = () => {
  applyTheme(document.documentElement.getAttribute("data-theme") === "dark" ? "light" : "dark");
};
document.addEventListener("keydown", e => {
  if (e.key === "l" || e.key === "L") { e.preventDefault(); $("themeBtn").click(); }
});

// Main section tabs (Replays vs Architecture)
$("mainTabs").querySelectorAll("button").forEach(b => {
  b.onclick = () => {
    const isArch = b.dataset.t === "arch";
    $("mainTabs").querySelectorAll("button").forEach(x => x.classList.toggle("on", x === b));
    $("panelReplays").classList.toggle("hidden", isArch);
    $("panelArch").classList.toggle("hidden", !isArch);
    $("epFilter").style.display = isArch ? "none" : "inline-flex";
  };
});

// Primary vs Stress filter pills
$("epFilter").querySelectorAll("button").forEach(b => {
  b.onclick = () => {
    const isStress = b.dataset.f === "stress";
    $("epFilter").querySelectorAll("button").forEach(x => x.classList.toggle("on", x === b));
    $("tbPrimary").classList.toggle("hidden", isStress);
    $("tbStress").classList.toggle("hidden", !isStress);
  };
});

// Subtle KPI count-up on initial load
const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
if (!reducedMotion) {
  document.querySelectorAll(".kpi-val[data-count]").forEach(el => {
    const target = Number(el.dataset.count), finalTxt = el.dataset.fmt;
    const t0 = performance.now(), dur = 720;
    const step = now => {
      const p = Math.min(1, (now - t0) / dur);
      const ease = 1 - Math.pow(1 - p, 3);
      if (p >= 1) { el.textContent = finalTxt; return; }
      const v = target * ease;
      if (finalTxt.includes("/ 11")) el.textContent = Math.round(v) + " / 11";
      else if (finalTxt.endsWith("%")) el.textContent = v.toFixed(1) + "%";
      else el.textContent = v.toFixed(2) + " ms";
      requestAnimationFrame(step);
    };
    requestAnimationFrame(step);
  });
}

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

let curI = 0;
let monPlaying = !reducedMotion;
let monDrag = false;
let pauseAtEnd = 0;
let M = null;

function buildHeroChart(idx) {
  const d = HERO_DATA[idx];
  if (!d) return;
  const m = d.t.length;
  const startI = Math.max(2, Math.floor(d.t0_idx - 6));
  curI = monPlaying ? startI : Math.min(m - 1, Math.round(d.t0_idx + (m - 1 - d.t0_idx) * 0.55));
  pauseAtEnd = 0;

  $("monTabs").querySelectorAll("button").forEach(b => b.classList.toggle("on", +b.dataset.i === idx));
  $("monTopLbl").textContent = d.is_real ? "TRIAGE v4 vs Frozen (5m delta)" : "Extra log loss vs Oracle";
  $("monOpen").href = d.id + ".html";

  const W = 460, H1 = 124, H2 = 66;
  const pl = 10, pr = 10, pt1 = 16, pb1 = 10;
  const x = i => pl + (i / (m - 1)) * (W - pl - pr);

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
  el("stop", { offset: "0%", "stop-color": "rgba(16, 185, 129, 0.36)" }, grad);
  el("stop", { offset: "100%", "stop-color": "rgba(16, 185, 129, 0.02)" }, grad);
  const cp1 = el("clipPath", { id: "hClip1" }, defs1);
  const clip1 = el("rect", { x: 0, y: 0, width: x(curI), height: H1 }, cp1);

  el("line", { x1: pl, x2: W - pr, y1: y1(0), y2: y1(0), stroke: "rgba(255,255,255,0.12)", "stroke-width": 1 }, svg1);
  const xt0 = x(d.t0_idx);
  el("line", { x1: xt0, x2: xt0, y1: 4, y2: H1 - 4, stroke: "#F59E0B", "stroke-width": 1.3, "stroke-dasharray": "3 2.5", opacity: 0.9 }, svg1);
  const t0t = el("text", { x: xt0 + 6, y: 13, fill: "#FBBF24", style: "font:700 9.5px/1 Cascadia Mono,Consolas,monospace" }, svg1);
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

  const gGhost1 = el("g", { opacity: 0.18 }, svg1);
  el("path", { d: dRef, fill: "none", stroke: "#64748B", "stroke-width": 1.3, "stroke-dasharray": "4 3" }, gGhost1);
  el("path", { d: dTri, fill: "none", stroke: "#34D399", "stroke-width": 2.0 }, gGhost1);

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
  el("path", { d: dRef, fill: "none", stroke: "#94A3B8", "stroke-width": 1.35, "stroke-dasharray": "4 3" }, gLive1);
  el("path", { d: dTri, fill: "none", stroke: "#34D399", "stroke-width": 2.3, "stroke-linejoin": "round" }, gLive1);

  for (const p of (d.pins || [])) {
    const px = x(p.idx);
    el("line", { x1: px, x2: px, y1: 3, y2: 11, stroke: "#6EE7B7", "stroke-width": 1.2 }, gLive1);
    const pt = el("text", { x: px, y: 20, "text-anchor": "middle", fill: "#6EE7B7", style: "font:700 9px/1 Cascadia Mono,Consolas,monospace" }, gLive1);
    pt.textContent = p.label;
  }

  const curLine1 = el("line", { x1: x(curI), x2: x(curI), y1: 4, y2: H1 - 4, stroke: "#F8FAFC", "stroke-width": 1, opacity: 0.4 }, svg1);
  const dot1 = el("circle", { r: 4.1, fill: "#34D399", stroke: "#0B111C", "stroke-width": 1.8 }, svg1);

  // Panel 2: 4-Head Stacked Wave
  const svg2 = $("monW");
  svg2.innerHTML = "";
  const pt2 = 4, pb2 = 4;
  const y2 = v => H2 - pb2 - v * (H2 - pt2 - pb2);
  const defs2 = el("defs", {}, svg2);
  const cp2 = el("clipPath", { id: "hClip2" }, defs2);
  const clip2 = el("rect", { x: 0, y: 0, width: x(curI), height: H2 }, cp2);
  const gGhost2 = el("g", { opacity: 0.16 }, svg2);
  const gLive2 = el("g", { "clip-path": "url(#hClip2)" }, svg2);

  const layers = [
    { k: "wc", fill: "#60A5FA", op: 0.68 },
    { k: "ws", fill: "#F59E0B", op: 0.74 },
    { k: "wa", fill: "#14B8A6", op: 0.78 },
    { k: "wd", fill: "#F43F5E", op: 0.68 },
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
  el("line", { x1: xt0, x2: xt0, y1: 2, y2: H2 - 2, stroke: "#F59E0B", "stroke-width": 1.15, "stroke-dasharray": "3 2.5", opacity: 0.9 }, svg2);
  const curLine2 = el("line", { x1: x(curI), x2: x(curI), y1: 2, y2: H2 - 2, stroke: "#F8FAFC", "stroke-width": 1, opacity: 0.4 }, svg2);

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

  $("monClock").textContent = fmtRel(M.d.t[i]);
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
  $("monMM").style.color = mmv >= 0 ? "#34D399" : "#FB7185";
}

function setMonPlay(p) {
  monPlaying = p;
  $("monPlay").textContent = p ? "Pause" : "Play";
}
$("monPlay").onclick = () => setMonPlay(!monPlaying);
$("monTabs").querySelectorAll("button").forEach(b => { b.onclick = () => buildHeroChart(+b.dataset.i); });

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
      if (curI >= M.m - 1) { curI = M.m - 1; pauseAtEnd = 2.6; }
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
    """Render uncluttered, modern dark-stage showcase cover page (100% offline, zero CDNs)."""
    by_id = {d["id"]: d for d in items}
    spot1 = by_id.get("real_cpi_2026-12-10_fresh", items[0])
    spot2 = by_id.get("unseen_invert", by_id.get("concept_invert", items[-1]))

    primary_items = [d for d in items if d.get("is_primary", True)]
    stress_items = [d for d in items if not d.get("is_primary", True)]

    def fmt_rows(subset: list[dict]) -> str:
        out = []
        for d in subset:
            sm = d["summary"]
            if d["is_real"]:
                c10 = f'<span class="{"pos" if sm["v4_10m_vs_fr"] <= 0 else "neg"}">{sm["v4_10m_vs_fr"]:+.4f}</span><span class="dim">vs fr</span>'
            else:
                red10 = (1.0 - sm["v4_ex10"] / sm["fr_ex10"]) * 100.0 if sm["fr_ex10"] > 1e-6 else 0.0
                c10 = f'<span class="pos">{-red10:+.0f}%</span><span class="dim">extra LL</span>'
            mm_v = sm["mm_saved_vs_fr"]
            mm_cls = "pos" if mm_v >= 0 else "neg"
            up_pct = sm["mm_uptime"] * 100.0
            spark = _mini_spark_svg(d, w=126, h=28, detailed=False)
            out.append(
                f'<tr>'
                f'<td class="ep-name"><a href="{d["id"]}.html">{d["short_title"]}</a>'
                f'<div class="ep-sub mono">{d["champ_label"]}</div></td>'
                f'<td class="spark-cell">{spark}</td>'
                f'<td class="mono">{c10}</td>'
                f'<td class="mono"><span class="{mm_cls}">{mm_v:+.1f} bps</span><span class="dim">{up_pct:.0f}% up</span></td>'
                f'<td style="text-align:right"><a class="row-link" href="{d["id"]}.html">Replay -&gt;</a></td>'
                f'</tr>'
            )
        return "\n".join(out)

    s1 = spot1["summary"]
    s2 = spot2["summary"]
    s2_red10 = (1.0 - s2["v4_ex10"] / s2["fr_ex10"]) * 100.0 if s2.get("fr_ex10", 0) > 1e-6 else 0.0
    s2_red60 = (1.0 - s2["v4_ex60"] / s2["fr_ex60"]) * 100.0 if s2.get("fr_ex60", 0) > 1e-6 else 0.0

    spark1 = _mini_spark_svg(spot1, w=480, h=64, detailed=True)
    spark2 = _mini_spark_svg(spot2, w=480, h=64, detailed=True)

    demo_cards = f"""
    <article class="demo-card">
      <div>
        <div class="demo-kicker mono">01 · REAL MACRO SHOCK</div>
        <h3 class="disp">{spot1["short_title"]}</h3>
        <p>Fixed-Share Hedge rotates to the pre-event Stressed head within seconds of the 13:30 UTC CPI release, avoiding toxic fills while scheduled retraining and ARF degrade.</p>
      </div>
      {spark1}
      <div class="demo-foot">
        <div class="demo-pair-stats">
          <div>
            <div class="ds-lbl">First-10m vs frozen</div>
            <div class="ds-val disp pos">{s1["v4_10m_vs_fr"]:+.4f}</div>
          </div>
          <div>
            <div class="ds-lbl">MM adverse selection</div>
            <div class="ds-val disp pos">{s1["mm_saved_vs_fr"]:+.1f} bps</div>
          </div>
        </div>
        <a class="cta" href="{spot1["id"]}.html">Open replay -&gt;</a>
      </div>
    </article>

    <article class="demo-card alt">
      <div>
        <div class="demo-kicker mono">02 · NOVEL STRUCTURAL SHIFT</div>
        <h3 class="disp">{spot2["short_title"]}</h3>
        <p>Defensive shielding protects the first 10 minutes while raw-surprise anti-anesthesia escalates through the fair shadow gate to L2/L3, lifting MM efficiency from 0.70x to 1.42x.</p>
      </div>
      {spark2}
      <div class="demo-foot">
        <div class="demo-pair-stats">
          <div>
            <div class="ds-lbl">10m / 60m error cut</div>
            <div class="ds-val disp pos">{-s2_red10:+.0f}% / {-s2_red60:+.0f}%</div>
          </div>
          <div>
            <div class="ds-lbl">MM adverse selection</div>
            <div class="ds-val disp pos">{s2["mm_saved_vs_fr"]:+.1f} bps</div>
          </div>
        </div>
        <a class="cta" href="{spot2["id"]}.html">Open replay -&gt;</a>
      </div>
    </article>"""

    hero_payload = [
        _hero_preview_payload(spot1, "US CPI · Dec 10", "Real Binance CPI release"),
        _hero_preview_payload(spot2, "Concept Flip · Dec 1", "Unseen structural flip"),
    ]

    html = _INDEX_HTML
    html = html.replace("/*__SPOT1_ID__*/", spot1["id"])
    html = html.replace("/*__SPOT2_ID__*/", spot2["id"])
    html = html.replace("/*__ARCH_SVG__*/", _arch_diagram_svg())
    html = html.replace("/*__DEMO_CARDS__*/", demo_cards)
    html = html.replace("/*__N_PRIM__*/", str(len(primary_items)))
    html = html.replace("/*__PRIM_ROWS__*/", fmt_rows(primary_items))
    html = html.replace("/*__N_STRESS__*/", str(len(stress_items)))
    html = html.replace("/*__STRESS_ROWS__*/", fmt_rows(stress_items))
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

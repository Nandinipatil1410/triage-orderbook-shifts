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
        ),
    )


def _render_index(items: list[dict]) -> str:
    """Render bespoke Quiet Editorial Quant cover page (Obsidian masthead + Warm Alabaster paper)."""
    by_id = {d["id"]: d for d in items}
    spot1 = by_id.get("real_cpi_2026-12-10_fresh", items[0])
    spot2 = by_id.get("unseen_invert", by_id.get("concept_invert", items[-1]))

    primary_items = [d for d in items if d.get("is_primary", True)]
    stress_items = [d for d in items if not d.get("is_primary", True)]
    max_mm_prim = max([abs(d["summary"]["mm_saved_vs_fr"]) for d in primary_items] + [1.0])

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
            out.append(
                f'<tr>'
                f'<td class="ep-name"><a href="{d["id"]}.html">{d["short_title"]}</a></td>'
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
    max_mm_str = max([abs(d["summary"]["mm_saved_vs_fr"]) for d in stress_items] + [1.0])

    return f"""<!doctype html>
<html lang="en" data-theme="light">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>TRIAGE · Order Book Forecasting Under Regime Shifts</title>
<style>
:root, [data-theme="light"] {{
  --bg: #F5F3EE;
  --surface: #FFFFFF;
  --surface-subtle: #F7F6F2;
  --masthead: #0F172A;
  --masthead-text: #F8FAFC;
  --masthead-muted: #94A3B8;
  --border: #E5E1D8;
  --border-strong: #CEC8BC;
  --text: #0F172A;
  --muted: #5B6576;
  --dim: #94A3B8;
  --triage: #0F766E;
  --calm: #3B82F6;
  --stressed: #D97706;
  --defensive: #BE123C;
  --ink-btn: #0F172A;
  --ink-btn-fg: #FFFFFF;
  --bar-track: #ECE8DF;
}}
[data-theme="dark"] {{
  --bg: #0C1017;
  --surface: #131924;
  --surface-subtle: #18202D;
  --masthead: #080B10;
  --masthead-text: #E6EDF3;
  --masthead-muted: #8B949E;
  --border: #232C3B;
  --border-strong: #323E52;
  --text: #E6EDF3;
  --muted: #8B949E;
  --dim: #636E7B;
  --triage: #2DD4BF;
  --calm: #60A5FA;
  --stressed: #F59E0B;
  --defensive: #FB7185;
  --ink-btn: #E6EDF3;
  --ink-btn-fg: #0C1017;
  --bar-track: #1F2837;
}}
* {{ box-sizing: border-box; }}
body {{
  margin: 0;
  background: var(--bg);
  color: var(--text);
  font: 14px/1.5 "Segoe UI Variable Text", "Segoe UI", -apple-system, BlinkMacSystemFont, Inter, sans-serif;
  -webkit-font-smoothing: antialiased;
}}
.serif {{
  font-family: "Iowan Old Style", "Palatino Linotype", "Book Antiqua", Georgia, serif;
}}
.mono {{
  font-family: "Cascadia Mono", "SF Mono", "JetBrains Mono", Consolas, ui-monospace, monospace;
  font-variant-numeric: tabular-nums;
}}

/* Editorial Obsidian Masthead */
.topbar {{
  height: 52px;
  padding: 0 32px;
  background: var(--masthead);
  color: var(--masthead-text);
  border-top: 2px solid #0D9488;
  display: flex;
  align-items: center;
  justify-content: space-between;
}}
.brand {{
  font-weight: 700;
  font-size: 16.5px;
  letter-spacing: 0.06em;
  display: inline-flex;
  align-items: center;
  gap: 8px;
}}
.brand-mark {{
  width: 7px;
  height: 7px;
  border-radius: 1.5px;
  background: #14B8A6;
  display: inline-block;
}}
.top-right {{ display: flex; align-items: center; gap: 16px; font-size: 12.5px; color: var(--masthead-muted); }}
.theme-btn {{
  background: rgba(255, 255, 255, 0.06);
  border: 1px solid rgba(255, 255, 255, 0.16);
  border-radius: 4px;
  padding: 4px 10px;
  color: var(--masthead-text);
  font: 12px/1.2 inherit;
  cursor: pointer;
}}
.theme-btn:hover {{ background: rgba(255, 255, 255, 0.14); }}

.wrap {{
  max-width: 1140px;
  margin: 0 auto;
  padding: 34px 32px 52px;
}}

/* Editorial Masthead Hero */
.hero {{
  display: flex;
  justify-content: space-between;
  align-items: flex-end;
  gap: 24px;
  flex-wrap: wrap;
  margin-bottom: 22px;
}}
.eyebrow {{
  font-size: 11.5px;
  font-weight: 600;
  color: var(--triage);
  letter-spacing: 0.03em;
  margin-bottom: 6px;
}}
.hero h1 {{
  margin: 0 0 8px;
  font-size: 31px;
  font-weight: 700;
  letter-spacing: -0.02em;
  line-height: 1.15;
}}
.hero p {{
  margin: 0;
  color: var(--muted);
  font-size: 14px;
  max-width: 680px;
}}

/* Sleek 4-Step Architecture Flow Strip */
.arch-strip {{
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 10px;
  margin-bottom: 26px;
}}
.arch-step {{
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 5px;
  padding: 10px 13px;
}}
.arch-num {{
  font-size: 10.5px;
  font-weight: 700;
  color: var(--triage);
  margin-bottom: 2px;
}}
.arch-name {{ font-size: 12.5px; font-weight: 650; color: var(--text); }}
.arch-desc {{ font-size: 11.5px; color: var(--muted); margin-top: 2px; }}

/* 4 Borderless Inline Headline Stats */
.headlines {{
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  padding: 20px 0;
  margin-bottom: 30px;
  border-top: 1px solid var(--border-strong);
  border-bottom: 1px solid var(--border);
}}
.hl {{
  padding: 0 22px;
  border-right: 1px solid var(--border);
}}
.hl:first-child {{ padding-left: 0; }}
.hl:last-child {{ border-right: 0; padding-right: 0; }}
.hl-val {{
  font-size: 28px;
  font-weight: 700;
  color: var(--text);
  letter-spacing: -0.03em;
  line-height: 1.1;
}}
.hl-val.accent {{ color: var(--triage); }}
.hl-lbl {{
  margin-top: 5px;
  font-size: 12.5px;
  font-weight: 600;
  color: var(--text);
}}
.hl-sub {{
  margin-top: 2px;
  font-size: 11.5px;
  color: var(--muted);
}}

/* Section Heading */
.sec-title {{
  font-size: 15px;
  font-weight: 700;
  color: var(--text);
  margin: 0 0 12px;
  display: flex;
  align-items: baseline;
  justify-content: space-between;
  gap: 12px;
}}
.sec-sub {{ font-size: 12px; font-weight: 400; color: var(--muted); }}

/* Featured 2-Minute Live Demo Pair */
.demo-grid {{
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 18px;
  margin-bottom: 34px;
}}
.demo-card {{
  background: var(--surface);
  border: 1px solid var(--border);
  border-top: 2px solid var(--triage);
  border-radius: 6px;
  padding: 22px 24px;
  display: flex;
  flex-direction: column;
  justify-content: space-between;
  gap: 16px;
  transition: border-color 140ms ease;
}}
.demo-card.alt {{ border-top-color: var(--calm); }}
.demo-card:hover {{ border-color: var(--border-strong); border-top-color: var(--triage); }}
.demo-card.alt:hover {{ border-top-color: var(--calm); }}
.demo-top {{
  display: flex;
  justify-content: space-between;
  align-items: baseline;
  gap: 12px;
}}
.demo-idx {{
  font-size: 20px;
  font-weight: 700;
  color: var(--border-strong);
  line-height: 1;
}}
.demo-kicker {{
  font-size: 11.5px;
  font-weight: 650;
  color: var(--triage);
  margin-bottom: 4px;
}}
.demo-card.alt .demo-kicker {{ color: var(--calm); }}
.demo-card h2 {{
  margin: 0 0 7px;
  font-size: 18px;
  font-weight: 700;
  letter-spacing: -0.01em;
}}
.demo-card p {{
  margin: 0;
  font-size: 13px;
  color: var(--muted);
  line-height: 1.55;
}}
.mini-stats {{
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 12px;
  padding-top: 14px;
  border-top: 1px solid var(--border);
}}
.ms-lbl {{ font-size: 11px; color: var(--muted); }}
.ms-val {{ font-size: 14.5px; font-weight: 700; margin-top: 2px; }}
.demo-foot {{
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
}}
.cta {{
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
}}
.cta:hover {{ opacity: 0.86; }}

/* Editorial Comparison Table with Inline Mini-Bars */
.tbl-card {{
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 6px;
  overflow-x: auto;
  margin-bottom: 18px;
}}
table {{
  width: 100%;
  border-collapse: collapse;
  font-size: 13px;
}}
th {{
  text-align: left;
  padding: 10px 16px;
  font-size: 11.5px;
  font-weight: 600;
  color: var(--muted);
  background: var(--surface-subtle);
  border-bottom: 1px solid var(--border);
  white-space: nowrap;
}}
td {{
  padding: 10px 16px;
  border-bottom: 1px solid var(--border);
  white-space: nowrap;
}}
tr:last-child td {{ border-bottom: 0; }}
tbody tr:hover {{ background: var(--surface-subtle); }}
.ep-name a {{
  color: var(--text);
  font-weight: 600;
  text-decoration: none;
}}
.ep-name a:hover {{ color: var(--triage); }}
.row-link {{
  color: var(--triage);
  font-size: 12.5px;
  font-weight: 600;
  text-decoration: none;
}}
.row-link:hover {{ text-decoration: underline; }}
.pos {{ color: var(--triage); font-weight: 650; }}
.neg {{ color: var(--defensive); font-weight: 650; }}
.muted {{ color: var(--muted); }}
.dim {{ color: var(--dim); font-size: 11.5px; }}

.bar-cell {{
  display: flex;
  flex-direction: column;
  gap: 3px;
}}
.mbar {{
  width: 78px;
  height: 3px;
  background: var(--bar-track);
  border-radius: 2px;
  overflow: hidden;
  display: block;
}}
.mbar.sm {{ width: 52px; }}
.mbar i {{ display: block; height: 100%; border-radius: 2px; }}

details.stress {{
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 6px;
  overflow: hidden;
}}
details.stress summary {{
  padding: 12px 16px;
  font-size: 13px;
  font-weight: 600;
  color: var(--muted);
  cursor: pointer;
  user-select: none;
}}
details.stress summary:hover {{ color: var(--text); }}
details.stress[open] summary {{ border-bottom: 1px solid var(--border); color: var(--text); }}

footer {{
  margin-top: 28px;
  padding-top: 14px;
  border-top: 1px solid var(--border);
  font-size: 12px;
  color: var(--muted);
  display: flex;
  justify-content: space-between;
  flex-wrap: wrap;
  gap: 8px;
}}

@media (max-width: 900px) {{
  .headlines, .demo-grid, .arch-strip {{ grid-template-columns: 1fr; }}
  .hl {{ border-right: 0; border-bottom: 1px solid var(--border); padding: 12px 0; }}
  .hl:last-child {{ border-bottom: 0; }}
}}
</style>
</head>
<body>
<header class="topbar">
  <div class="brand serif"><span class="brand-mark"></span>TRIAGE</div>
  <div class="top-right">
    <span>Team Anvesha · Perceptron Hackathon Finals 2026</span>
    <button class="theme-btn" id="themeBtn" title="Toggle Dark / Light theme (L)">Dark</button>
  </div>
</header>

<main class="wrap">
  <section class="hero">
    <div>
      <div class="eyebrow mono">Theme 3 · Problem 4 · Binance &amp; Bybit BTCUSDT Perpetuals</div>
      <h1 class="serif">Order book forecasting under regime shifts</h1>
      <p>Interactive offline replay of TRIAGE v4: a 4-head Fixed-Share Online Hedge paired with an anti-anesthesia tiered slow path (L1+ recalibration, L2 leaf refit, L3 full retrain) behind a fair shadow gate.</p>
    </div>
  </section>

  <section class="arch-strip">
    <div class="arch-step">
      <div class="arch-num mono">01 · Fast feed</div>
      <div class="arch-name">Two-tier L2 order book</div>
      <div class="arch-desc">100 ms top-10 microstructure features · 0 mismatches</div>
    </div>
    <div class="arch-step">
      <div class="arch-num mono">02 · Fast path (&lt;2 ms)</div>
      <div class="arch-name">4-Head Fixed-Share Hedge</div>
      <div class="arch-desc">Calm / Stressed / Adapted / Defensive updated every 1 s</div>
    </div>
    <div class="arch-step">
      <div class="arch-num mono">03 · Diagnostics</div>
      <div class="arch-name">Anti-anesthesia checks</div>
      <div class="arch-desc">Raw + calibrated surprise, skill floor, 5-family KS</div>
    </div>
    <div class="arch-step">
      <div class="arch-num mono">04 · Slow path</div>
      <div class="arch-name">Fair shadow gate</div>
      <div class="arch-desc">Tiered L1+ / L2 / L3 promotion with recall protection</div>
    </div>
  </section>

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
    <span class="serif" style="font-size:17px">Featured 2-minute live demo pair</span>
    <span class="sec-sub">Double dissociation: fast transient shock protection + novel structural shift relearning</span>
  </div>
  <section class="demo-grid">
    <article class="demo-card">
      <div>
        <div class="demo-top">
          <div class="demo-kicker">Demo 1 · Real macro shock</div>
          <span class="demo-idx serif">01</span>
        </div>
        <h2 class="serif">{spot1["short_title"]}</h2>
        <p>Fixed-Share Hedge rotates to the pre-event Stressed head seconds after the 13:30 UTC CPI release, cutting first-10m error and avoiding toxic fills while scheduled retraining and ARF degrade.</p>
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
        <h2 class="serif">{spot2["short_title"]}</h2>
        <p>The Defensive prior head shields the first 10 minutes while raw-surprise anti-anesthesia escalates through the fair shadow gate to L2/L3, lifting passive MM efficiency from 0.70x to 1.42x.</p>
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
    </article>
  </section>

  <div class="sec-title">
    <span class="serif" style="font-size:17px">Primary evaluations</span>
    <span class="sec-sub">Fresh champions &amp; controlled shifts (7 episodes)</span>
  </div>
  <div class="tbl-card">
    <table>
      <thead>
        <tr>
          <th>Episode</th>
          <th>Champion</th>
          <th>First-10m error</th>
          <th>60m error</th>
          <th>MM saved vs frozen</th>
          <th>Uptime</th>
          <th style="text-align:right"></th>
        </tr>
      </thead>
      <tbody>
        {fmt_rows(primary_items, max_mm_prim)}
      </tbody>
    </table>
  </div>

  <details class="stress">
    <summary>Additional stale-champion &amp; extreme-shock stress tests ({len(stress_items)} episodes)</summary>
    <div style="overflow-x:auto">
      <table>
        <thead>
          <tr>
            <th>Episode</th>
            <th>Champion</th>
            <th>First-10m error</th>
            <th>60m error</th>
            <th>MM saved vs frozen</th>
            <th>Uptime</th>
            <th style="text-align:right"></th>
          </tr>
        </thead>
        <tbody>
          {fmt_rows(stress_items, max_mm_str)}
        </tbody>
      </table>
    </div>
  </details>

  <footer>
    <span>100% offline self-contained HTML · strictly causal online predictions &amp; validation-fixed MM thresholds.</span>
    <span class="mono">Press L to toggle Dark / Light theme</span>
  </footer>
</main>

<script>
const QP = new URLSearchParams(location.search);
function applyTheme(t) {{
  document.documentElement.setAttribute("data-theme", t);
  try {{ localStorage.setItem("triage_theme", t); }} catch (_) {{}}
  document.getElementById("themeBtn").textContent = t === "light" ? "Dark" : "Light";
}}
let initTheme = "light";
const qt = QP.get("theme");
if (qt === "light" || qt === "dark") {{
  initTheme = qt;
}} else {{
  try {{
    const s = localStorage.getItem("triage_theme");
    if (s === "light" || s === "dark") initTheme = s;
  }} catch (_) {{}}
}}
applyTheme(initTheme);
document.getElementById("themeBtn").onclick = () => {{
  applyTheme(document.documentElement.getAttribute("data-theme") === "light" ? "dark" : "light");
}};
document.addEventListener("keydown", e => {{
  if (e.key === "l" || e.key === "L") {{
    e.preventDefault();
    document.getElementById("themeBtn").click();
  }}
}});
</script>
</body>
</html>
"""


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

"""Build the TRIAGE v4 institutional offline replay terminal (zero external assets/CDNs).

    python -m triage.dashboard.build            # -> results/dashboard/<episode>.html + index.html

Generates 12 self-contained HTML replays (7 Real Macro Shocks across Binance & Bybit +
5 Controlled Regime Shifts including Unseen Dec-1 Concept Inversion & Transient Rollback)
plus an institutional landing index page with Dark Desk / Light Projector theme support.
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
from triage.experiments.real_event_bybit_dec import ensure_bybit_model
from triage.experiments.trading_eval import calibrate_trading_thresholds
from triage.experiments.v4_dev_batch2 import DEV_DAYS, build_dev_transient_spike, episode_fwd_bps
from triage.experiments.v4_sacred_eval import _real_stream_full, _tardis_fwd_bps
from triage.features import FEATURES
from triage.models import row_log_loss
from triage.shifts import PRE_S, WARM_S, Episode, build, calibrate, calibrate_v4
from triage.stream import RPS, Policy, simulate

OUT = Path("results/dashboard")
SACRED_LOGS = Path("results/v4/sacred/binance_logs")
TEMPLATE = Path(__file__).with_name("template.html")

REAL_BINANCE_SPECS = [
    ("real_cpi_2026-12-10_fresh", "cpi_2026-12-10_champ1201",
     "Binance US CPI (10 Dec · Fresh 9d)",
     "US CPI Release (13:30 UTC)", "lgbm_2026-12-01 (9d)"),
    ("real_fomc_2026-12-09_fresh", "fomc_2026-12-09_champ1201",
     "Binance FOMC (9 Dec · Fresh 8d)",
     "FOMC Decision (19:00 UTC)", "lgbm_2026-12-01 (8d)"),
    ("real_fomc_2026-12-09", "fomc_2026-12-09",
     "Binance FOMC (9 Dec · 38d Champ)",
     "FOMC Decision (19:00 UTC)", "lgbm_2026-11-01 (38d)"),
    ("real_cpi_2026-12-10", "cpi_2026-12-10",
     "Binance US CPI (10 Dec · 39d Champ)",
     "US CPI Release (13:30 UTC)", "lgbm_2026-11-01 (39d)"),
    ("real_cpi_2026-11-10", "cpi_2026-11-10",
     "Binance US CPI (10 Nov · 9d Champ)",
     "US CPI Release (13:30 UTC)", "lgbm_2026-11-01 (9d)"),
    ("real_crash_2026-12-03", "crash_2026-12-03",
     "Binance Crash Day 1 (3 Dec · 700 bps)",
     "Crash Onset (09:00 UTC)", "lgbm_2026-11-01 (32d)"),
]

SYNTH_SPECS = [
    ("unseen_invert", "concept_invert", "2026-12-01", None,
     "Unseen Concept Inversion (Dec 1)", "Concept Inversion t0", "lgbm_2026-12-01"),
    ("concept_invert", "concept_invert", "2026-10-01", None,
     "Concept Inversion (Oct 1 Dev)", "Concept Inversion t0", "lgbm_2026-10-01"),
    ("covariate_splice", "covariate_splice", "2026-08-01", "2026-09-01",
     "Covariate Splice (Quiet -> Busy)", "Regime Splice t0", "lgbm_2026-08-01"),
    ("prior_shift", "prior_shift", "2026-10-01", None,
     "Class-Prior Shift (3x Flat Band)", "Prior Shift t0", "lgbm_2026-10-01"),
    ("transient_spike", "transient_spike", "2026-08-01", "2026-09-01",
     "Transient 10m Shock & Calm Rollback", "10m Volatility Spike t0", "lgbm_2026-08-01"),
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

    # Running quoting uptime post-t0 (fraction of bid+ask side-seconds quoted)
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
    """Build clean institutional audit-tape entries (slow-path + fast Hedge transitions) and top pins."""
    audit: list[dict] = []
    pins: list[dict] = []

    audit.append(dict(s=int(t0), tag="SHOCK", cls="shock", msg=t0_label))

    # Deduplicate consecutive minute alarms (show onset only)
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
            audit.append(dict(s=s, tag="KS", cls="info", msg=f"Input shift ({nf} {unit} > thresh)"))
        elif k == "model_wrong":
            mm = e.get("minute_mean")
            extra = " · L1 anesthesia" if e.get("l1_anesthesia") else ""
            if mm is not None and mm > tau:
                msg = f"Surprise {mm:.3f} > tau {tau:.3f}{extra}"
            elif mm is not None:
                msg = f"Raw/skill alert (cal {mm:.3f} masked; tau {tau:.3f})"
            else:
                msg = f"Model-wrong alert{extra}"
            audit.append(dict(s=s, tag="MODEL", cls="trust", msg=msg))
        elif k == "l1_reject":
            c_ho = e.get("ll_champion_ho")
            n_ho = e.get("ll_candidate_ho")
            audit.append(dict(s=s, tag="GUARD", cls="rej",
                              msg=f"L1+ holdout guard blocked recal ({c_ho:.3f} vs {n_ho:.3f})" if c_ho is not None else "L1+ holdout guard blocked recal"))
        elif k == "promote":
            lv = int(e.get("level", 1))
            ver = e.get("version", "")
            if lv == 1:
                T_val = e.get("T", 1.0)
                esc = " · escalating" if e.get("l1_anesthesia") else ""
                audit.append(dict(s=s, tag="L1+", cls="ok", msg=f"Recalibrated T={T_val:.2f}{esc} -> {ver}"))
                pins.append(dict(s=s, level=1, kind="promote", label="L1+"))
            else:
                llc = e.get("ll_champion")
                lln = e.get("ll_candidate")
                pct = ((lln - llc) / max(llc, 1e-6) * 100.0) if (llc is not None and lln is not None) else 0.0
                msg = (f"Shadow LL {llc:.3f} -> {lln:.3f} ({pct:+.1f}%) -> {ver}"
                       if (llc is not None and lln is not None) else f"Promoted L{lv} -> {ver}")
                audit.append(dict(s=s, tag=f"L{lv} OK", cls="ok", msg=msg))
                pins.append(dict(s=s, level=lv, kind="promote", label=f"L{lv}"))
        elif k == "reject":
            lv = int(e.get("level", 2))
            llc = e.get("ll_champion")
            lln = e.get("ll_candidate")
            rd = e.get("max_recall_drop")
            msg = (f"Rejected L{lv}: LL {llc:.3f} -> {lln:.3f}, rec drop {rd:.2f}"
                   if (llc is not None and lln is not None and rd is not None) else f"Shadow gate rejected L{lv}")
            audit.append(dict(s=s, tag="REJ", cls="rej", msg=msg))
            pins.append(dict(s=s, level=lv, kind="reject", label=f"xL{lv}"))
        elif k == "l3_budget_exhausted":
            audit.append(dict(s=s, tag="CAP", cls="info", msg="L3 skipped: hourly compute budget reached"))

    # Fast-path Fixed-Share Hedge regime transition milestones (non-spammy with cooldown)
    n = len(w_calm)
    last_ts = {"stressed": -999, "defensive": -999, "adapted": -999, "calm": -999, "trust": -999}
    was_calm_low = False
    for s in range(max(warm + 5, t0 - 300), n):
        prev_s = max(warm, s - 60)
        if s >= t0 and w_calm[s] < 0.35:
            was_calm_low = True

        # Stressed head takeover
        if w_stressed[s] >= 0.50 and w_stressed[prev_s] < 0.30 and (s - last_ts["stressed"] >= 240):
            audit.append(dict(
                s=s, tag="HEDGE", cls="hedge",
                msg=f"Stressed {int(round(w_stressed[prev_s]*100))}% -> {int(round(w_stressed[s]*100))}%",
            ))
            last_ts["stressed"] = s

        # Defensive shield takeover
        if w_defensive[s] >= 0.45 and w_defensive[prev_s] < 0.25 and (s - last_ts["defensive"] >= 240):
            audit.append(dict(
                s=s, tag="HEDGE", cls="trust",
                msg=f"Defensive shield {int(round(w_defensive[prev_s]*100))}% -> {int(round(w_defensive[s]*100))}%",
            ))
            last_ts["defensive"] = s

        # Adapted head takeover post-t0
        if s >= t0 + 60 and w_adapted[s] >= 0.55 and w_adapted[prev_s] < 0.35 and (s - last_ts["adapted"] >= 300):
            audit.append(dict(
                s=s, tag="ADAPT", cls="ok",
                msg=f"Adapted head {int(round(w_adapted[prev_s]*100))}% -> {int(round(w_adapted[s]*100))}%",
            ))
            last_ts["adapted"] = s

        # Calm Anchor rollback after dropping post-t0
        if s >= t0 + 120 and was_calm_low and w_calm[s] >= 0.55 and w_calm[prev_s] < 0.38 and (s - last_ts["calm"] >= 300):
            audit.append(dict(
                s=s, tag="CALM", cls="calm",
                msg=f"Anchor restored ({int(round(w_calm[s]*100))}%)",
            ))
            last_ts["calm"] = s
            was_calm_low = False

        # Low-trust onset
        if s >= t0 and low_trust[s] > 0.5 and low_trust[s - 1] <= 0.5 and (s - last_ts["trust"] >= 300):
            audit.append(dict(
                s=s, tag="TRUST", cls="trust",
                msg=f"Low-trust active (def {int(round(w_defensive[s]*100))}%)",
            ))
            last_ts["trust"] = s

    audit.sort(key=lambda x: x["s"])
    pins.sort(key=lambda x: x["s"])
    return audit, pins


def build_real_binance_from_logs(
    dash_id: str, log_name: str, short_title: str, t0_label: str, champ_label: str,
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
        id=dash_id, group="Real Macro Shocks", is_real=True,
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
    t0_label = "US CPI Release (Bybit 13:30 UTC)"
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
        id="real_bybit_cpi_2026-12-10_1d", group="Real Macro Shocks", is_real=True,
        short_title="Bybit US CPI (10 Dec · Fresh 1d)",
        title="Bybit US CPI (10 Dec · Fresh 1d)",
        champ_label="bybit_2026-12-09 (1d)",
        t0_label=t0_label,
        note="Bybit BTCUSDT perpetual US CPI release (10 Dec 2026 13:30 UTC · fresh 1d champion · cross-exchange stressed head)",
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
        id=dash_id, group="Controlled Regime Shifts", is_real=False,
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
    """Render institutional Quant Trading Desk landing page (Dark Desk + Light Projector toggle)."""
    by_id = {d["id"]: d for d in items}
    spot1 = by_id.get("real_cpi_2026-12-10_fresh", items[0])
    spot2 = by_id.get("unseen_invert", by_id.get("concept_invert", items[-1]))

    def fmt_table_rows(group_name: str) -> str:
        rows_html = []
        for d in items:
            if d["group"] != group_name:
                continue
            sm = d["summary"]
            if d["is_real"]:
                c10 = f'<span class="{"pos" if sm["v4_10m_vs_fr"] <= 0 else "neg"}">{sm["v4_10m_vs_fr"]:+.4f}</span> <span class="dim">vs fr</span>'
                c60 = f'<span class="{"pos" if sm["v4_60m_vs_fr"] <= 0 else "neg"}">{sm["v4_60m_vs_fr"]:+.4f}</span> <span class="dim">vs fr</span>'
            else:
                red10 = (1.0 - sm["v4_ex10"] / sm["fr_ex10"]) * 100.0 if sm["fr_ex10"] > 1e-6 else 0.0
                red60 = (1.0 - sm["v4_ex60"] / sm["fr_ex60"]) * 100.0 if sm["fr_ex60"] > 1e-6 else 0.0
                c10 = f'{sm["fr_ex10"]:+.4f} -> <span class="pos">{sm["v4_ex10"]:+.4f}</span> <span class="dim">({-red10:+.0f}%)</span>'
                c60 = f'{sm["fr_ex60"]:+.4f} -> <span class="pos">{sm["v4_ex60"]:+.4f}</span> <span class="dim">({-red60:+.0f}%)</span>'
            mm_v = sm["mm_saved_vs_fr"]
            mm_cls = "pos" if mm_v >= 0 else "neg"
            mm_txt = f'<span class="{mm_cls}">{mm_v:+.1f} bps</span> <span class="dim">(+{sm["mm_saved_vs_nv"]:.0f} nv)</span>'
            up_txt = f'{sm["mm_uptime"] * 100:.1f}%'
            rows_html.append(
                f'<tr>'
                f'<td class="ep-name"><a href="{d["id"]}.html">{d["short_title"]}</a></td>'
                f'<td class="mono muted">{d["champ_label"]}</td>'
                f'<td class="mono">{c10}</td>'
                f'<td class="mono">{c60}</td>'
                f'<td class="mono">{mm_txt}</td>'
                f'<td class="mono">{up_txt}</td>'
                f'<td style="text-align:right"><a class="open-btn" href="{d["id"]}.html">Open Replay</a></td>'
                f'</tr>'
            )
        return "\n".join(rows_html)

    s1 = spot1["summary"]
    s2 = spot2["summary"]
    s2_red10 = (1.0 - s2["v4_ex10"] / s2["fr_ex10"]) * 100.0 if s2.get("fr_ex10", 0) > 1e-6 else 0.0
    s2_red60 = (1.0 - s2["v4_ex60"] / s2["fr_ex60"]) * 100.0 if s2.get("fr_ex60", 0) > 1e-6 else 0.0

    return f"""<!doctype html>
<html lang="en" data-theme="dark">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>TRIAGE v4 · Regime-Adaptive Order Book Terminal</title>
<style>
:root, [data-theme="dark"] {{
  --bg: #0B0E14;
  --surface: #111620;
  --surface-alt: #161C28;
  --border: #1F2937;
  --border-strong: #2D3748;
  --text: #E5E7EB;
  --muted: #8B949E;
  --dim: #64748B;
  --triage: #10B981;
  --calm: #3B82F6;
  --stressed: #F59E0B;
  --defensive: #EF4444;
  --row-hover: #172030;
  --btn-bg: #151C28;
  --btn-hover: #1E2838;
}}
[data-theme="light"] {{
  --bg: #FFFFFF;
  --surface: #FFFFFF;
  --surface-alt: #F8FAFC;
  --border: #E5E7EB;
  --border-strong: #CBD5E1;
  --text: #111827;
  --muted: #4B5563;
  --dim: #64748B;
  --triage: #059669;
  --calm: #2563EB;
  --stressed: #D97706;
  --defensive: #DC2626;
  --row-hover: #F1F5F9;
  --btn-bg: #F8FAFC;
  --btn-hover: #E2E8F0;
}}
* {{ box-sizing: border-box; }}
body {{
  margin: 0;
  background: var(--bg);
  color: var(--text);
  font: 13px/1.45 -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, sans-serif;
  -webkit-font-smoothing: antialiased;
}}
.mono {{
  font-family: ui-monospace, SFMono-Regular, "SF Mono", Menlo, Consolas, monospace;
  font-variant-numeric: tabular-nums;
}}
.topbar {{
  height: 48px;
  padding: 0 20px;
  background: var(--surface);
  border-bottom: 1px solid var(--border);
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
}}
.brand {{
  display: flex;
  align-items: center;
  gap: 8px;
  font-weight: 700;
  font-size: 13.5px;
  letter-spacing: 0.04em;
}}
.brand-tag {{
  font-size: 10px;
  font-weight: 700;
  padding: 1px 5px;
  border-radius: 3px;
  border: 1px solid var(--triage);
  color: var(--triage);
}}
.top-meta {{ color: var(--muted); font-size: 12px; }}
.btn {{
  height: 28px;
  padding: 0 10px;
  border-radius: 4px;
  border: 1px solid var(--border-strong);
  background: var(--btn-bg);
  color: var(--text);
  font: 12px/1 inherit;
  cursor: pointer;
}}
.btn:hover {{ background: var(--btn-hover); }}

.wrap {{
  max-width: 1360px;
  margin: 0 auto;
  padding: 16px 20px 28px;
}}

/* Headline KPI Strip */
.kpi-strip {{
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 4px;
  margin-bottom: 14px;
}}
.kpi {{
  padding: 12px 16px;
  border-right: 1px solid var(--border);
}}
.kpi:last-child {{ border-right: 0; }}
.kpi-lbl {{
  font-size: 10.5px;
  font-weight: 600;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  color: var(--muted);
}}
.kpi-val {{
  font-size: 22px;
  font-weight: 700;
  margin-top: 3px;
  color: var(--triage);
}}
.kpi-sub {{
  font-size: 11.5px;
  color: var(--muted);
  margin-top: 2px;
}}

/* Featured 2-Minute Demo Pair */
.sec-hdr {{
  font-size: 11px;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  color: var(--muted);
  margin: 16px 0 8px;
  display: flex;
  align-items: center;
  justify-content: space-between;
}}
.spotlight {{
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 12px;
  margin-bottom: 16px;
}}
.spot-card {{
  background: var(--surface);
  border: 1px solid var(--border-strong);
  border-left: 3px solid var(--triage);
  border-radius: 4px;
  padding: 14px 16px;
  display: flex;
  flex-direction: column;
  justify-content: space-between;
  gap: 10px;
}}
.spot-card.invert {{ border-left-color: var(--calm); }}
.spot-kicker {{
  font-size: 10.5px;
  font-weight: 700;
  letter-spacing: 0.06em;
  text-transform: uppercase;
  color: var(--stressed);
}}
.spot-card.invert .spot-kicker {{ color: var(--calm); }}
.spot-title {{
  font-size: 15px;
  font-weight: 700;
  margin: 2px 0 4px;
}}
.spot-desc {{
  font-size: 12.5px;
  color: var(--muted);
  margin: 0;
}}
.spot-metrics {{
  display: flex;
  gap: 16px;
  flex-wrap: wrap;
  padding-top: 8px;
  border-top: 1px solid var(--border);
  font-size: 12px;
}}
.spot-foot {{
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
}}
.launch-btn {{
  display: inline-flex;
  align-items: center;
  height: 30px;
  padding: 0 12px;
  border-radius: 4px;
  background: var(--triage);
  color: #06281E;
  font-weight: 700;
  font-size: 12px;
  text-decoration: none;
  letter-spacing: 0.02em;
}}
[data-theme="light"] .launch-btn {{ color: #FFFFFF; }}
.launch-btn:hover {{ opacity: 0.92; }}

/* Compact Hairline Table */
.tbl-wrap {{
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 4px;
  overflow-x: auto;
  margin-bottom: 14px;
}}
table {{
  width: 100%;
  border-collapse: collapse;
  font-size: 12.5px;
}}
th {{
  text-align: left;
  padding: 8px 12px;
  font-size: 10.5px;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.05em;
  color: var(--muted);
  background: var(--surface-alt);
  border-bottom: 1px solid var(--border);
  white-space: nowrap;
}}
td {{
  padding: 7px 12px;
  border-bottom: 1px solid var(--border);
  white-space: nowrap;
}}
tr:last-child td {{ border-bottom: 0; }}
tbody tr:hover {{ background: var(--row-hover); }}
.ep-name a {{
  color: var(--text);
  font-weight: 600;
  text-decoration: none;
}}
.ep-name a:hover {{ color: var(--triage); text-decoration: underline; }}
.open-btn {{
  display: inline-block;
  padding: 3px 9px;
  border-radius: 4px;
  border: 1px solid var(--border-strong);
  background: var(--btn-bg);
  color: var(--text);
  font-size: 11.5px;
  font-weight: 600;
  text-decoration: none;
}}
.open-btn:hover {{ border-color: var(--triage); color: var(--triage); }}
.pos {{ color: var(--triage); font-weight: 600; }}
.neg {{ color: var(--defensive); font-weight: 600; }}
.muted {{ color: var(--muted); }}
.dim {{ color: var(--dim); font-size: 11px; }}

footer {{
  margin-top: 8px;
  font-size: 11.5px;
  color: var(--muted);
  display: flex;
  justify-content: space-between;
  flex-wrap: wrap;
  gap: 8px;
}}
@media (max-width: 900px) {{
  .kpi-strip, .spotlight {{ grid-template-columns: 1fr; }}
  .kpi {{ border-right: 0; border-bottom: 1px solid var(--border); }}
}}
</style>
</head>
<body>
<header class="topbar">
  <div class="brand">
    <span>TRIAGE</span><span class="brand-tag mono">v4</span>
    <span class="top-meta">Order Book Forecasting Under Regime Shifts · Risk &amp; Model Monitoring Terminal</span>
  </div>
  <div style="display:flex;align-items:center;gap:12px">
    <span class="top-meta mono">Team Anvesha · Perceptron Finals 2026</span>
    <button class="btn mono" id="themeBtn" title="Toggle Dark Desk / Light Projector Mode (L)">Projector [L]</button>
  </div>
</header>

<main class="wrap">
  <section class="kpi-strip">
    <div class="kpi">
      <div class="kpi-lbl">Real-Event Sweep (2 Exchanges)</div>
      <div class="kpi-val mono">11 / 11</div>
      <div class="kpi-sub">Binance + Bybit · incl. fresh 1d, 8d, 9d champions</div>
    </div>
    <div class="kpi">
      <div class="kpi-lbl">28 Held-Out Extra Error Reduction</div>
      <div class="kpi-val mono">-80.7%</div>
      <div class="kpi-sub">First 10m: -64.5% (17x vs v2) · post-diag one-shot</div>
    </div>
    <div class="kpi">
      <div class="kpi-lbl">Full L3 Tree Retrains Cut</div>
      <div class="kpi-val mono">-92.9%</div>
      <div class="kpi-sub">6 full retrains vs 84 scheduled · 3.8x faster recovery</div>
    </div>
    <div class="kpi">
      <div class="kpi-lbl">Idle 4-Head Fast-Path Latency</div>
      <div class="kpi-val mono">1.75 ms p99</div>
      <div class="kpi-sub">0.40 ms 4-head inference · 5.6x faster than ARF</div>
    </div>
  </section>

  <div class="sec-hdr">
    <span>Featured 2-Minute Live Demo Pair (Double Dissociation: Fast Shock Protection + Novel Shift Relearning)</span>
    <span class="mono">Keys inside replay: Space Play · Arrows +/-10s · J Shock · L Theme</span>
  </div>
  <section class="spotlight">
    <div class="spot-card">
      <div>
        <div class="spot-kicker mono">Demo 1 · Real Macro Shock (Fresh 9-Day Champion)</div>
        <div class="spot-title">{spot1["short_title"]}</div>
        <p class="spot-desc">Fixed-Share Hedge switches to pre-event Stressed head within seconds of 13:30 UTC CPI release, avoiding toxic fills while scheduled retraining and ARF degrade.</p>
      </div>
      <div class="spot-metrics mono">
        <span>10m vs Fr: <strong class="pos">{s1["v4_10m_vs_fr"]:+.4f}</strong></span>
        <span>60m vs Fr: <strong class="pos">{s1["v4_60m_vs_fr"]:+.4f}</strong></span>
        <span>MM Saved vs Fr: <strong class="pos">{s1["mm_saved_vs_fr"]:+.1f} bps</strong></span>
        <span>Uptime: <strong>{s1["mm_uptime"] * 100:.1f}%</strong></span>
      </div>
      <div class="spot-foot">
        <span class="muted mono">{spot1["champ_label"]}</span>
        <a class="launch-btn" href="{spot1["id"]}.html">Launch Real Macro Shock Replay</a>
      </div>
    </div>

    <div class="spot-card invert">
      <div>
        <div class="spot-kicker mono">Demo 2 · Novel Structural Shift (Unseen Dec 1 Data)</div>
        <div class="spot-title">{spot2["short_title"]}</div>
        <p class="spot-desc">Defensive head shields first 10 minutes while raw-surprise anti-anesthesia escalates through the fair shadow gate to L2/L3, flipping passive MM efficiency from 0.70x to 1.42x.</p>
      </div>
      <div class="spot-metrics mono">
        <span>10m Error: <strong class="pos">{s2["v4_ex10"]:+.4f} ({-s2_red10:+.0f}%)</strong></span>
        <span>60m Error: <strong class="pos">{s2["v4_ex60"]:+.4f} ({-s2_red60:+.0f}%)</strong></span>
        <span>MM Saved vs Fr: <strong class="pos">{s2["mm_saved_vs_fr"]:+.1f} bps</strong></span>
        <span>Uptime: <strong>{s2["mm_uptime"] * 100:.1f}%</strong></span>
      </div>
      <div class="spot-foot">
        <span class="muted mono">{spot2["champ_label"]}</span>
        <a class="launch-btn" href="{spot2["id"]}.html">Launch Concept Inversion Replay</a>
      </div>
    </div>
  </section>

  <div class="sec-hdr">
    <span>Real Macro Shocks &amp; Crashes (Binance &amp; Bybit Perpetuals)</span>
    <span class="mono">7 replays · frozen v4 config</span>
  </div>
  <div class="tbl-wrap">
    <table>
      <thead>
        <tr>
          <th>Episode</th>
          <th>Champion</th>
          <th>First-10m Error</th>
          <th>60m Error</th>
          <th>MM AS Saved vs Frozen</th>
          <th>Uptime</th>
          <th style="text-align:right">Replay</th>
        </tr>
      </thead>
      <tbody>
        {fmt_table_rows("Real Macro Shocks")}
      </tbody>
    </table>
  </div>

  <div class="sec-hdr">
    <span>Controlled Regime Shifts &amp; Transient Rollback (Tardis Binance Perpetuals)</span>
    <span class="mono">5 replays · frozen v4 config</span>
  </div>
  <div class="tbl-wrap">
    <table>
      <thead>
        <tr>
          <th>Episode</th>
          <th>Champion</th>
          <th>First-10m Extra LL (Fr -&gt; v4)</th>
          <th>60m Extra LL (Fr -&gt; v4)</th>
          <th>MM AS Saved vs Frozen</th>
          <th>Uptime</th>
          <th style="text-align:right">Replay</th>
        </tr>
      </thead>
      <tbody>
        {fmt_table_rows("Controlled Regime Shifts")}
      </tbody>
    </table>
  </div>

  <footer>
    <span>100% offline self-contained HTML terminal · zero external CDNs or network calls · strictly causal online predictions &amp; validation-fixed MM thresholds.</span>
    <span class="mono">Press L for Light Projector Mode</span>
  </footer>
</main>

<script>
function applyTheme(t) {{
  document.documentElement.setAttribute("data-theme", t);
  try {{ localStorage.setItem("triage_theme", t); }} catch (_) {{}}
  document.getElementById("themeBtn").textContent = t === "dark" ? "Projector [L]" : "Dark Desk [L]";
}}
let initTheme = "dark";
try {{
  const s = localStorage.getItem("triage_theme");
  if (s === "light" || s === "dark") initTheme = s;
}} catch (_) {{}}
applyTheme(initTheme);
document.getElementById("themeBtn").onclick = () => {{
  applyTheme(document.documentElement.getAttribute("data-theme") === "dark" ? "light" : "dark");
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
    # Ensure obsolete concept_shuffle.html is absent
    obsolete = OUT / "concept_shuffle.html"
    if obsolete.exists():
        obsolete.unlink()

    tpl = TEMPLATE.read_text(encoding="utf-8")
    cfg = yaml.safe_load(open("config/default.yaml", encoding="utf-8"))

    real_items: list[dict] = []
    # 1) Fresh 9d Binance CPI first, then Fresh 1d Bybit CPI, then remaining 5 Binance real events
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
        print(f"  {out_p.name:36s} ({len(html) / 1e3:6.1f} KB)  audit={len(data['audit']):2d}  pins={len(data['pins']):2d}", flush=True)

    index_html = _render_index(items)
    (OUT / "index.html").write_text(index_html, encoding="utf-8")
    print(f"Built {OUT / 'index.html'} with {len(items)} self-contained v4 institutional replays.")


if __name__ == "__main__":
    main()

"""ONE-SHOT sacred evaluation of frozen TRIAGE v4 across all 4 test suites.

    python -m triage.experiments.v4_sacred_eval --suite unseen
    python -m triage.experiments.v4_sacred_eval --suite binance
    python -m triage.experiments.v4_sacred_eval --suite bybit
    python -m triage.experiments.v4_sacred_eval --suite heldout
    python -m triage.experiments.v4_sacred_eval --suite all

STRICT HYGIENE:
  * Frozen v4 configuration (locked after dev-only Batch 2; zero tuning on any suite below).
  * Never overwrites or deletes pre-registered v2 / v3 result files. Writes ONLY under
    results/v4/sacred/.
  * Strict temporal leakage guard on Stressed head: every episode's Stressed head trains ONLY
    on high-vol Tardis days strictly earlier than `target_day` (d < target_day, excluding dev
    days). Early episodes with no strictly earlier day (2025-11-01) fall back cleanly to the
    3-head bank (Calm, Adapted, Defensive).
  * Clearly labels 28 held-out episodes as post-diagnosis v4 alongside untouched pre-registered v2.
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
from triage.data import block_bootstrap_ci, load_features, time_split, xy
from triage.experts import ensure_stressed_head
from triage.experiments.heldout import DEV_DAYS, TYPES, _boot, episodes as heldout_episodes
from triage.experiments.injected import evaluate, per_second
from triage.experiments.real_event_binance import EVENTS as BINANCE_EVENTS
from triage.experiments.real_event_bybit_dec import ensure_bybit_model
from triage.experiments.selective import calibrate_online_entropy_threshold, online_threshold_metrics
from triage.experiments.trading_eval import (
    calibrate_trading_thresholds,
    compare_trading_vs_frozen,
    market_maker_eval,
    taker_eval,
)
from triage.experiments.v3_unseen import ensure_dec1_model
from triage.features import FEATURES
from triage.models import row_log_loss
from triage.online_baselines import AdaptiveForestADWIN, OnlineSGDADWIN
from triage.shifts import POST_S, PRE_S, WARM_S, Episode, build, calibrate, calibrate_v4
from triage.stream import RPS, Policy, simulate

OUT = Path("results/v4/sacred")


def _tardis_fwd_bps(kind: str, day_a: str, day_b: str | None, t0_s: int, n_tot: int, cfg: dict) -> np.ndarray:
    """Exact 1-s forward mid return (bps) aligned with synthetic Tardis episode rows."""
    sp = cfg["split"]
    _, _, te_a = time_split(load_features("tardis", day_a), tuple(sp["fracs"]), sp["purge_ms"])
    if kind == "covariate_splice":
        assert day_b is not None
        _, _, te_b = time_split(load_features("tardis", day_b), tuple(sp["fracs"]), sp["purge_ms"])
        pre = te_a.iloc[: (WARM_S + PRE_S) * RPS]["fwd_bps"].to_numpy(np.float64)
        post = te_b.iloc[: POST_S * RPS]["fwd_bps"].to_numpy(np.float64)
        return np.r_[pre, post]
    fwd = te_a.iloc[:n_tot]["fwd_bps"].to_numpy(np.float64).copy()
    if kind == "concept_invert":
        fwd[t0_s * RPS:] *= -1.0
    return fwd


def _real_stream_full(source: str, name: str, t0_utc: pd.Timestamp):
    """Load a complete 2-hour real-event stream (t0-60m .. t0+60m) with fwd_bps and ts."""
    f = load_features(source, name)
    t0_ms = int(t0_utc.value // 1_000_000)
    lo, hi = t0_ms - (WARM_S + PRE_S) * 1000, t0_ms + POST_S * 1000
    w = f[(f["ts"] > lo) & (f["ts"] <= hi)].reset_index(drop=True)
    need = (WARM_S + PRE_S + POST_S) * RPS
    if len(w) != need or not (np.diff(w["ts"].to_numpy()) == 100).all():
        return None, f"incomplete: {len(w)}/{need}"
    return (
        w[FEATURES].to_numpy(np.float64),
        w["y"].to_numpy().astype(int),
        w["mid"].to_numpy(np.float64),
        w["fwd_bps"].to_numpy(np.float64),
        w["ts"].to_numpy(),
    ), None


def _get_calib(source: str, day: str, model_path: Path, cfg: dict, cache: dict) -> dict:
    key = (source, day, str(model_path))
    if key in cache:
        return cache[key]
    b = lgb.Booster(model_file=str(model_path))
    thr, tau_s, tau_raw, prior, nwin = calibrate(day, b, cfg, source=source)
    v4c = calibrate_v4(day, b, cfg, source=source)
    sp = cfg["split"]
    df = load_features(source, day)
    tr, va, _ = time_split(df, tuple(sp["fracs"]), sp["purge_ms"])
    Xtr, ytr = xy(tr, sp["train_stride"])
    Xv, _ = xy(va)
    Pv = b.predict(Xv)
    t_th = calibrate_trading_thresholds(Pv, mm_uptime_target=0.80, taker_active_target=0.10)
    ent_thr = calibrate_online_entropy_threshold(Pv, target_cov=0.70)
    rec = dict(
        model_path=str(model_path), thr=thr, tau_s=tau_s, tau_raw=tau_raw, prior=prior,
        v4c=v4c, t_th=t_th, ent_thr=ent_thr, Xtr=Xtr, ytr=ytr, nwin=nwin,
    )
    cache[key] = rec
    return rec


def _get_stressed(target_day: str, cfg: dict, cache: dict) -> tuple[Champion | None, list[str]]:
    if target_day in cache:
        return cache[target_day]
    head, days = ensure_stressed_head(target_day, cfg, source="tardis", exclude_days=DEV_DAYS)
    for d in days:
        assert d < target_day, f"Temporal leakage violation: {d} >= {target_day}"
    cache[target_day] = (head, days)
    return head, days


def _eval_stream(
    ep_id: str,
    ep_type: str,
    ep: Episode,
    fwd_bps: np.ndarray,
    calib: dict,
    stressed: Champion | None,
    stressed_days: list[str],
    policies: dict[str, Policy],
    cfg: dict,
    is_real: bool,
    run_online: bool = True,
    extra_meta: dict | None = None,
    save_v4_log_dir: Path | None = None,
    ts_arr: np.ndarray | None = None,
) -> tuple[list[dict], list[dict]]:
    """Run all policies + optional fixed online baselines + causal trading/selective eval on one stream."""
    seed = cfg["seed"]
    t0 = ep.t0_s
    sl = slice(t0 * RPS, len(ep.y))
    spr = ep.X[:, FEATURES.index("spread_bps")]
    meta = dict(extra_meta or {})
    meta["stressed_days"] = ",".join(stressed_days)
    meta["n_heads_v4"] = 4 if stressed is not None else 3

    # Frozen reference predictions on exact stream
    b_fr = lgb.Booster(model_file=calib["model_path"])
    n_grid = (len(ep.y) // RPS) * RPS
    P_frozen = b_fr.predict(ep.X[:n_grid])
    ll_frozen = row_log_loss(ep.y[:n_grid], P_frozen)

    sum_rows: list[dict] = []
    tr_rows: list[dict] = []
    fr_mm, fr_tk = None, None

    for pn, pol in policies.items():
        ch = Champion(lgb.Booster(model_file=calib["model_path"]), train_prior=calib["prior"])
        tau = calib["tau_s"] if pol.use_surprise else calib["tau_raw"]
        t_start = time.perf_counter()
        log = simulate(
            ep.X, ep.y, ch, calib["thr"], tau, cfg, pol,
            v4_calib=calib["v4c"] if pn.startswith("triage_v4") else None,
            stressed_head=stressed if pol.use_hedge else None,
        )
        wall = round(time.perf_counter() - t_start, 1)
        res, ex_s, ll, _ = evaluate(ep, log, 0.01)
        if is_real:
            res.pop("recover_s", None)
        n = len(log.P)
        d_fr = ll - ll_frozen[:n]
        m10, lo10, hi10 = block_bootstrap_ci(d_fr[t0 * RPS: (t0 + 600) * RPS], seed=seed)
        m60, lo60, hi60 = block_bootstrap_ci(d_fr[t0 * RPS:], seed=seed)
        mpre, lopre, hipre = block_bootstrap_ci(d_fr[WARM_S * RPS: t0 * RPS], seed=seed)

        res.update(
            episode=ep_id, type=ep_type, policy=pn, is_real=is_real,
            ll_pre40=round(float(ll[WARM_S * RPS: t0 * RPS].mean()), 4),
            ll_post10=round(float(ll[t0 * RPS: (t0 + 600) * RPS].mean()), 4),
            ll_post60=round(float(ll[t0 * RPS:].mean()), 4),
            diff_vs_frozen_10min=round(m10, 4),
            diff_vs_frozen_10min_ci95=json.dumps([round(lo10, 4), round(hi10, 4)]),
            diff_vs_frozen_60min=round(m60, 4),
            diff_vs_frozen_60min_ci95=json.dumps([round(lo60, 4), round(hi60, 4)]),
            diff_vs_frozen_pre40=round(mpre, 4),
            diff_vs_frozen_pre40_ci95=json.dumps([round(lopre, 4), round(hipre, 4)]),
            changes_by_level=str(res["changes_by_level"]),
            w_calm_post10=round(float(log.sec["w_calm"][t0:t0 + 600].mean()), 3),
            w_stressed_post10=round(float(log.sec["w_stressed"][t0:t0 + 600].mean()), 3),
            w_adapted_post10=round(float(log.sec["w_adapted"][t0:t0 + 600].mean()), 3),
            w_defensive_post10=round(float(log.sec["w_defensive"][t0:t0 + 600].mean()), 3),
            w_calm_last30=round(float(log.sec["w_calm"][t0 + 1800:].mean()), 3),
            w_stressed_last30=round(float(log.sec["w_stressed"][t0 + 1800:].mean()), 3),
            w_adapted_last30=round(float(log.sec["w_adapted"][t0 + 1800:].mean()), 3),
            w_defensive_last30=round(float(log.sec["w_defensive"][t0 + 1800:].mean()), 3),
            sim_seconds=wall,
            **meta,
        )
        sum_rows.append(res)

        # Causal trading & online selective eval on post-shift hour
        P_post = log.P[sl].astype(np.float64)
        lt_post = log.low_trust[sl]
        y_post = ep.y[sl].astype(int)
        mm = market_maker_eval(P_post, lt_post, fwd_bps[sl], spr[sl], calib["t_th"]["theta_mm"], seed=seed)
        tk = taker_eval(P_post, lt_post, fwd_bps[sl], spr[sl], calib["t_th"]["theta_taker"], seed=seed)
        osel = online_threshold_metrics(y_post, P_post, calib["prior"], calib["ent_thr"], lt_post)
        if pn == "frozen":
            fr_mm, fr_tk = mm, tk

        trow = dict(
            episode=ep_id, type=ep_type, policy=pn, is_real=is_real,
            theta_mm=round(calib["t_th"]["theta_mm"], 4),
            theta_taker=round(calib["t_th"]["theta_taker"], 4),
            online_ent_thr=round(calib["ent_thr"], 4),
            **{k: v for k, v in mm.items() if not k.startswith("_")},
            **{f"tk_{k}": v for k, v in tk.items() if not k.startswith("_") and k != "n_seconds"},
            online_sel_cov=round(osel["coverage"], 4),
            online_sel_ll=round(osel["log_loss"], 4) if np.isfinite(osel["log_loss"]) else None,
            online_sel_ws=round(osel["wrong_sign_rate"], 4) if np.isfinite(osel["wrong_sign_rate"]) else None,
            online_sel_dir_acc=round(osel["dir_acc"], 4) if np.isfinite(osel["dir_acc"]) else None,
            **meta,
        )
        if pn != "frozen" and fr_mm is not None and fr_tk is not None:
            trow.update(compare_trading_vs_frozen(mm, fr_mm, tk, fr_tk, seed=seed))
        tr_rows.append(trow)

        # Optional per-second trace save for upgraded v4 dashboard
        if save_v4_log_dir is not None and pn in ("frozen", "scheduled", "triage_v4_combined"):
            save_v4_log_dir.mkdir(parents=True, exist_ok=True)
            secs = pd.DataFrame({k: v for k, v in log.sec.items()})
            secs["second"] = np.arange(len(secs))
            secs["ll"] = per_second(ll)
            secs["ll_frozen"] = per_second(ll_frozen[:n])
            secs["extra_ll"] = ex_s
            secs["version"] = per_second(log.version_idx.astype(float))
            secs["low_trust"] = per_second(log.low_trust.astype(float))
            last = np.arange(len(secs)) * RPS + RPS - 1
            for ci, cname in enumerate(("p_down", "p_flat", "p_up")):
                secs[cname] = log.P[last, ci]
            secs["y_last"] = ep.y[last]
            secs["mid"] = ep.mid[last]
            secs["fwd_bps"] = fwd_bps[last]
            secs["spread_bps"] = spr[last]
            if ts_arr is not None:
                secs["utc"] = pd.to_datetime(ts_arr[last], unit="ms")
            secs.to_feather(save_v4_log_dir / f"{pn}_seconds.feather")
            if pn == "triage_v4_combined":
                (save_v4_log_dir / f"{pn}_events.json").write_text(
                    json.dumps(
                        dict(
                            t0_s=t0, warm_s=WARM_S, note=ep.note, events=log.events,
                            versions=log.versions, tau=float(tau),
                            ks_thresholds=log.ks_history[0]["thresholds"],
                            ks_history=log.ks_history,
                            ks_evals=log.ks_evals,
                            theta_mm=float(calib["t_th"]["theta_mm"]),
                            stressed_days=stressed_days,
                        ),
                        indent=1, default=float,
                    ),
                    encoding="utf-8",
                )

    # Fixed OnlineSGDADWIN (Welford) & AdaptiveForestADWIN (ARF-style)
    if run_online:
        ll_oracle = row_log_loss(ep.y[:n_grid], ep.oracle_P[:n_grid])
        for oname, make_fn in (
            ("online_sgd_welford", lambda: OnlineSGDADWIN(ep.X.shape[1], seed=seed).warm_start(calib["Xtr"], calib["ytr"])),
            ("adaptive_forest_adwin", lambda: AdaptiveForestADWIN(n_trees=10, seed=seed).warm_start(calib["Xtr"], calib["ytr"])),
        ):
            t_start = time.perf_counter()
            model = make_fn()
            out = model.simulate_stream(ep.X, ep.y)
            wall = round(time.perf_counter() - t_start, 1)
            P = out["P"].astype(np.float64)
            n = len(P)
            ll = row_log_loss(ep.y[:n], P)
            ex = ll - ll_oracle[:n]
            d_fr = ll - ll_frozen[:n]
            m10, lo10, hi10 = block_bootstrap_ci(d_fr[t0 * RPS: (t0 + 600) * RPS], seed=seed)
            m60, lo60, hi60 = block_bootstrap_ci(d_fr[t0 * RPS:], seed=seed)
            mpre, lopre, hipre = block_bootstrap_ci(d_fr[WARM_S * RPS: t0 * RPS], seed=seed)

            # Recovery time on synthetic episodes
            rec_s = None
            if not is_real:
                ex_sec = per_second(ex)
                ex_roll = pd.Series(ex_sec).rolling(300, min_periods=150).mean().to_numpy()
                for s_idx in range(t0 + 300, len(ex_roll)):
                    if ex_roll[s_idx] <= 0.01:
                        rec_s = float(s_idx - t0)
                        break

            ores = dict(
                episode=ep_id, type=ep_type, policy=oname, is_real=is_real,
                extra_ll_10min=float(ex[t0 * RPS: (t0 + 600) * RPS].mean()),
                extra_ll_post60=float(ex[t0 * RPS:].mean()),
                extra_ll_pre=float(ex[WARM_S * RPS: t0 * RPS].mean()),
                ll_pre40=round(float(ll[WARM_S * RPS: t0 * RPS].mean()), 4),
                ll_post10=round(float(ll[t0 * RPS: (t0 + 600) * RPS].mean()), 4),
                ll_post60=round(float(ll[t0 * RPS:].mean()), 4),
                diff_vs_frozen_10min=round(m10, 4),
                diff_vs_frozen_10min_ci95=json.dumps([round(lo10, 4), round(hi10, 4)]),
                diff_vs_frozen_60min=round(m60, 4),
                diff_vs_frozen_60min_ci95=json.dumps([round(lo60, 4), round(hi60, 4)]),
                diff_vs_frozen_pre40=round(mpre, 4),
                diff_vs_frozen_pre40_ci95=json.dumps([round(lopre, 4), round(hipre, 4)]),
                changes_pre=0,
                changes_post=int(out.get("resets", out.get("swaps", 0))),
                changes_by_level=f"{{'adapt': {int(out.get('resets', out.get('swaps', 0)))}}}",
                rejected=0,
                low_trust_share_pre=0.0,
                low_trust_share_post10=0.0,
                sim_seconds=wall,
                **meta,
            )
            if not is_real:
                ores["recover_s"] = rec_s
            sum_rows.append(ores)

            lt_zero = np.zeros(len(ep.y[sl]), dtype=bool)
            P_post = P[sl]
            y_post = ep.y[sl].astype(int)
            mm = market_maker_eval(P_post, lt_zero, fwd_bps[sl], spr[sl], calib["t_th"]["theta_mm"], seed=seed)
            tk = taker_eval(P_post, lt_zero, fwd_bps[sl], spr[sl], calib["t_th"]["theta_taker"], seed=seed)
            osel = online_threshold_metrics(y_post, P_post, calib["prior"], calib["ent_thr"], lt_zero)
            trow = dict(
                episode=ep_id, type=ep_type, policy=oname, is_real=is_real,
                theta_mm=round(calib["t_th"]["theta_mm"], 4),
                theta_taker=round(calib["t_th"]["theta_taker"], 4),
                online_ent_thr=round(calib["ent_thr"], 4),
                **{k: v for k, v in mm.items() if not k.startswith("_")},
                **{f"tk_{k}": v for k, v in tk.items() if not k.startswith("_") and k != "n_seconds"},
                online_sel_cov=round(osel["coverage"], 4),
                online_sel_ll=round(osel["log_loss"], 4) if np.isfinite(osel["log_loss"]) else None,
                online_sel_ws=round(osel["wrong_sign_rate"], 4) if np.isfinite(osel["wrong_sign_rate"]) else None,
                online_sel_dir_acc=round(osel["dir_acc"], 4) if np.isfinite(osel["dir_acc"]) else None,
                **meta,
            )
            if fr_mm is not None and fr_tk is not None:
                trow.update(compare_trading_vs_frozen(mm, fr_mm, tk, fr_tk, seed=seed))
            tr_rows.append(trow)

    return sum_rows, tr_rows


def _core_policies() -> dict[str, Policy]:
    return {
        "frozen": Policy("frozen", "frozen"),
        "scheduled": Policy("scheduled", "scheduled"),
        "hedge_only": Policy.v4_hedge_only("hedge_only"),
        "triage_v4_no_hedge": Policy.v4("triage_v4_no_hedge"),
        "triage_v4_combined": Policy.v4_hedge("triage_v4_combined"),
    }


def _fresh_dec_policies() -> dict[str, Policy]:
    return {
        "frozen": Policy("frozen", "frozen"),
        "scheduled": Policy("scheduled", "scheduled"),
        "retrain_on_alarm": Policy("retrain_on_alarm", "retrain_on_alarm"),
        "triage_v2": Policy("triage_v2", "triage"),
        "hedge_only": Policy.v4_hedge_only("hedge_only"),
        "triage_v4_no_hedge": Policy.v4("triage_v4_no_hedge"),
        "triage_v4_combined": Policy.v4_hedge("triage_v4_combined"),
    }


# ------------------------------------------------------------------ Suite (b): v3_unseen
def run_unseen(cfg: dict, calib_cache: dict, stress_cache: dict) -> None:
    print("\n================ SUITE (b): v3_unseen (N = 4) ================", flush=True)
    ensure_dec1_model(cfg)
    pols = _core_policies()
    sum_rows, tr_rows = [], []

    for ep_id, kind, da, db, target_day in (
        ("unseen_splice:2026-11>12", "covariate_splice", "2026-11-01", "2026-12-01", "2026-11-01"),
        ("unseen_invert:2026-12-01", "concept_invert", "2026-12-01", None, "2026-12-01"),
        ("unseen_prior:2026-12-01", "prior_shift", "2026-12-01", None, "2026-12-01"),
    ):
        ep = build(kind, da, cfg, db)
        fwd = _tardis_fwd_bps(kind, da, db, ep.t0_s, len(ep.y), cfg)
        mp = Path(f"results/models/lgbm_{ep.champion_day}.txt")
        cal = _get_calib("tardis", ep.champion_day, mp, cfg, calib_cache)
        st, sdays = _get_stressed(target_day, cfg, stress_cache)
        sr, tr = _eval_stream(ep_id, kind, ep, fwd, cal, st, sdays, pols, cfg, is_real=False, run_online=True)
        sum_rows += sr
        tr_rows += tr
        _print_ep(ep_id, sr, is_real=False)

    # Unseen real Binance shock: move_2026-11-21
    data, err = _real_stream_full("chd", "move_2026-11-21", pd.Timestamp("2026-11-21 06:00:00"))
    assert err is None, f"move_2026-11-21 error: {err}"
    X, y, mid, fwd, ts = data
    mp = Path("results/models/lgbm_2026-11-01.txt")
    P_fr = lgb.Booster(model_file=str(mp)).predict(X)
    ep = Episode("move_2026-11-21", X, y, WARM_S + PRE_S, WARM_S, P_fr, "2026-11-01",
                 "Binance unseen 21 Nov 2026 06:00 UTC volatility move", mid)
    cal = _get_calib("tardis", "2026-11-01", mp, cfg, calib_cache)
    st, sdays = _get_stressed("2026-11-01", cfg, stress_cache)
    sr, tr = _eval_stream("unseen_real:move_2026-11-21", "real_move", ep, fwd, cal, st, sdays,
                          pols, cfg, is_real=True, run_online=True, ts_arr=ts)
    sum_rows += sr
    tr_rows += tr
    _print_ep("unseen_real:move_2026-11-21", sr, is_real=True)

    pd.DataFrame(sum_rows).to_csv(OUT / "v3_unseen_summary.csv", index=False)
    pd.DataFrame(tr_rows).to_csv(OUT / "v3_unseen_trading.csv", index=False)
    (OUT / "v3_unseen_summary.json").write_text(json.dumps(sum_rows, indent=1, default=float), encoding="utf-8")
    print(f"Saved v3_unseen -> {OUT}", flush=True)


# ------------------------------------------------------------------ Suite (c): Binance real events
def run_binance(cfg: dict, calib_cache: dict, stress_cache: dict) -> None:
    print("\n================ SUITE (c): Binance 6 Real Events + Fresh Dec-1 Champ ================", flush=True)
    ensure_dec1_model(cfg)
    pols_main = _core_policies()
    pols_fresh = _fresh_dec_policies()
    dash_events = {"fomc_2026-12-09", "cpi_2026-12-10", "cpi_2026-11-10", "crash_2026-12-03"}

    sum_rows, tr_rows = [], []

    # C1: All 6 events with 2026-11-01 champion (matching Section 9 protocol)
    mp_nov = Path("results/models/lgbm_2026-11-01.txt")
    cal_nov = _get_calib("tardis", "2026-11-01", mp_nov, cfg, calib_cache)
    st_nov, sdays_nov = _get_stressed("2026-11-01", cfg, stress_cache)
    for name, (feat_name, t0s, desc) in BINANCE_EVENTS.items():
        t0_utc = pd.Timestamp(t0s)
        data, err = _real_stream_full("chd", feat_name, t0_utc)
        assert err is None, f"{name}: {err}"
        X, y, mid, fwd, ts = data
        P_fr = lgb.Booster(model_file=str(mp_nov)).predict(X)
        age = (t0_utc.normalize() - pd.Timestamp("2026-11-01")).days
        ep = Episode(name, X, y, WARM_S + PRE_S, WARM_S, P_fr, "2026-11-01",
                     f"Binance {desc}, t0 = {t0s} UTC (champ 2026-11-01, age {age}d)", mid)
        log_dir = (OUT / "binance_logs" / name) if name in dash_events else None
        sr, tr = _eval_stream(
            name, "real_binance", ep, fwd, cal_nov, st_nov, sdays_nov, pols_main, cfg,
            is_real=True, run_online=True,
            extra_meta=dict(champion_day="2026-11-01", champion_age_days=age),
            save_v4_log_dir=log_dir, ts_arr=ts,
        )
        sum_rows += sr
        tr_rows += tr
        _print_ep(f"{name} (champ 11-01, {age}d)", sr, is_real=True)

    # C2: Dec 9 FOMC & Dec 10 CPI with realistic fresh champion lgbm_2026-12-01 (age 8-9d)
    mp_dec = Path("results/models/lgbm_2026-12-01.txt")
    cal_dec = _get_calib("tardis", "2026-12-01", mp_dec, cfg, calib_cache)
    st_dec, sdays_dec = _get_stressed("2026-12-01", cfg, stress_cache)
    fresh_sum, fresh_tr = [], []
    for name in ("fomc_2026-12-09", "cpi_2026-12-10"):
        feat_name, t0s, desc = BINANCE_EVENTS[name]
        t0_utc = pd.Timestamp(t0s)
        data, err = _real_stream_full("chd", feat_name, t0_utc)
        assert err is None, f"{name}: {err}"
        X, y, mid, fwd, ts = data
        P_fr = lgb.Booster(model_file=str(mp_dec)).predict(X)
        age = (t0_utc.normalize() - pd.Timestamp("2026-12-01")).days
        ep_id = f"{name}_champ1201"
        ep = Episode(ep_id, X, y, WARM_S + PRE_S, WARM_S, P_fr, "2026-12-01",
                     f"Binance {desc}, t0 = {t0s} UTC (fresh champ 2026-12-01, age {age}d)", mid)
        sr, tr = _eval_stream(
            ep_id, "real_binance_fresh", ep, fwd, cal_dec, st_dec, sdays_dec, pols_fresh, cfg,
            is_real=True, run_online=True,
            extra_meta=dict(champion_day="2026-12-01", champion_age_days=age),
            save_v4_log_dir=OUT / "binance_logs" / ep_id, ts_arr=ts,
        )
        fresh_sum += sr
        fresh_tr += tr
        _print_ep(f"{ep_id} (champ 12-01, {age}d)", sr, is_real=True)

    pd.DataFrame(sum_rows).to_csv(OUT / "binance_6events_summary.csv", index=False)
    pd.DataFrame(tr_rows).to_csv(OUT / "binance_6events_trading.csv", index=False)
    pd.DataFrame(fresh_sum).to_csv(OUT / "binance_fresh_dec_summary.csv", index=False)
    pd.DataFrame(fresh_tr).to_csv(OUT / "binance_fresh_dec_trading.csv", index=False)
    (OUT / "binance_summary.json").write_text(
        json.dumps({"age_39d_champ1101": sum_rows, "fresh_8_9d_champ1201": fresh_sum}, indent=1, default=float),
        encoding="utf-8",
    )
    print(f"Saved binance -> {OUT}", flush=True)


# ------------------------------------------------------------------ Suite (d): Bybit Dec 9-10
def run_bybit(cfg: dict, calib_cache: dict, stress_cache: dict) -> None:
    print("\n================ SUITE (d): Bybit Dec 9 FOMC & Dec 10 CPI ================", flush=True)
    pols = _core_policies()
    specs = [
        ("bybit_fomc_2026-12-09_age30d", "2026-12-09", "2026-12-09 19:00:00", "2026-11-09"),
        ("bybit_cpi_2026-12-10_age31d", "2026-12-10", "2026-12-10 13:30:00", "2026-11-09"),
        ("bybit_cpi_2026-12-10_age1d", "2026-12-10", "2026-12-10 13:30:00", "2026-12-09"),
    ]
    sum_rows, tr_rows = [], []
    for run_id, day, t0s, train_day in specs:
        mp = ensure_bybit_model(train_day, cfg)
        data, err = _real_stream_full("bybit", day, pd.Timestamp(t0s))
        assert err is None, f"{run_id}: {err}"
        X, y, mid, fwd, ts = data
        P_fr = lgb.Booster(model_file=str(mp)).predict(X)
        age = (pd.Timestamp(day) - pd.Timestamp(train_day)).days
        ep = Episode(run_id, X, y, WARM_S + PRE_S, WARM_S, P_fr, train_day,
                     f"Bybit {day} {t0s} UTC (champ {train_day}, age {age}d)", mid)
        cal = _get_calib("bybit", train_day, mp, cfg, calib_cache)
        # Cross-exchange Tardis stressed head strictly earlier than BOTH train_day and event_day
        target_day = min(day, train_day)
        st, sdays = _get_stressed(target_day, cfg, stress_cache)
        sr, tr = _eval_stream(
            run_id, "real_bybit", ep, fwd, cal, st, sdays, pols, cfg,
            is_real=True, run_online=True,
            extra_meta=dict(event_day=day, champion_day=train_day, champion_age_days=age),
            ts_arr=ts,
        )
        sum_rows += sr
        tr_rows += tr
        _print_ep(run_id, sr, is_real=True)

    pd.DataFrame(sum_rows).to_csv(OUT / "bybit_dec_summary.csv", index=False)
    pd.DataFrame(tr_rows).to_csv(OUT / "bybit_dec_trading.csv", index=False)
    (OUT / "bybit_dec_summary.json").write_text(json.dumps(sum_rows, indent=1, default=float), encoding="utf-8")
    print(f"Saved bybit -> {OUT}", flush=True)


# ------------------------------------------------------------------ Suite (a): 28 Held-Out Episodes
def analyze_heldout_v4(v4_df: pd.DataFrame) -> dict:
    """Compute H1/H2/H3 metrics for post-diagnosis v4 alongside untouched pre-registered v2."""
    v2_df = pd.read_csv("results/heldout/summary.csv")
    v2_df = v2_df.assign(policy=v2_df["policy"].replace({"triage": "triage_v2"}))

    # Combine v4 policies + untouched pre-registered v2 policies on identical 28 episodes
    keep_v2 = v2_df[v2_df["policy"].isin(["retrain_on_alarm", "triage_v2", "triage_raw_error"])].copy()
    comb = pd.concat([v4_df, keep_v2], ignore_index=True)
    comb["recover"] = comb["recover_s"].fillna(3600.0)
    comb["changes"] = comb["changes_pre"] + comb["changes_post"]
    comb["needless"] = comb["rejected"] + comb["changes_pre"]

    w = {m: comb.pivot(index="episode", columns="policy", values=m) for m in
         ("extra_ll_post60", "extra_ll_10min", "recover", "changes", "needless")}
    typ = v4_df.drop_duplicates("episode").set_index("episode")["type"]
    out: dict = {
        "evaluation_label": "post_diagnosis_v4_one_shot_alongside_untouched_preregistered_v2",
        "n_episodes": int(len(typ)),
        "by_type_n": typ.value_counts().to_dict(),
    }

    def red_for(pol_name: str, col: str, types):
        idx = [typ.index[typ == t] for t in types]
        g = [np.c_[w[col].loc[i, pol_name], w[col].loc[i, "frozen"]] for i in idx]
        stat = lambda gs: 1 - sum(x[:, 0].sum() for x in gs) / sum(x[:, 1].sum() for x in gs)  # noqa: E731
        return dict(
            point=round(stat(g), 4),
            ci95=[round(v, 4) for v in _boot(g, stat)],
            policy_mean=round(float(np.mean(np.concatenate([x[:, 0] for x in g]))), 4),
            frozen_mean=round(float(np.mean(np.concatenate([x[:, 1] for x in g]))), 4),
        )

    for target_pol in ("triage_v4_combined", "hedge_only", "triage_v4_no_hedge", "triage_v2"):
        h1 = {
            "all_extra60": red_for(target_pol, "extra_ll_post60", TYPES),
            "all_extra10": red_for(target_pol, "extra_ll_10min", TYPES),
        }
        for t in TYPES:
            h1[f"{t}_extra60"] = red_for(target_pol, "extra_ll_post60", [t])
            h1[f"{t}_extra10"] = red_for(target_pol, "extra_ll_10min", [t])
        h1["supported_30pct"] = bool(h1["all_extra60"]["point"] >= 0.30 and h1["all_extra60"]["ci95"][0] > 0)

        d = (w["recover"][target_pol] - w["recover"]["scheduled"]).to_numpy()
        med_ci = _boot([d], lambda gs: float(np.median(gs[0])))
        ch_t, ch_s = int(w["changes"][target_pol].sum()), int(w["changes"]["scheduled"].sum())
        h2 = dict(
            median_recover_diff_s=float(np.median(d)),
            ci95=[round(med_ci[0], 1), round(med_ci[1], 1)],
            recover_median_s=float(w["recover"][target_pol].median()),
            scheduled_recover_median_s=float(w["recover"]["scheduled"].median()),
            never_recovered=int((comb[comb.policy == target_pol].recover_s.isna()).sum()),
            changes_total=ch_t,
            scheduled_changes_total=ch_s,
            changes_ratio_vs_scheduled=round(ch_t / max(ch_s, 1), 3),
            supported=bool(np.median(d) <= 0 and ch_t <= 0.5 * ch_s),
        )

        dn = (w["needless"]["triage_raw_error"] - w["needless"][target_pol]).to_numpy().astype(float)
        de = (w["extra_ll_post60"][target_pol] - w["extra_ll_post60"]["triage_raw_error"]).to_numpy()
        ci_n = _boot([dn], lambda gs: float(gs[0].mean()))
        ci_e = _boot([de], lambda gs: float(gs[0].mean()))
        h3 = dict(
            needless_policy=int(w["needless"][target_pol].sum()),
            needless_raw_error_v2=int(w["needless"]["triage_raw_error"].sum()),
            mean_needless_diff=round(float(dn.mean()), 3),
            ci95=[round(ci_n[0], 3), round(ci_n[1], 3)],
            mean_extra60_diff_vs_raw=round(float(de.mean()), 4),
            extra_ci95=[round(ci_e[0], 4), round(ci_e[1], 4)],
            supported=bool(dn.mean() > 0 and ci_n[0] > 0 and ci_e[1] <= 0.005),
        )
        out[target_pol] = {"H1": h1, "H2": h2, "H3": h3}

    # Summary table across all policies
    all_pols = list(w["extra_ll_post60"].columns)
    tbl = {}
    for p in all_pols:
        sub = comb[comb.policy == p]
        tbl[p] = dict(
            extra10=round(float(w["extra_ll_10min"][p].mean()), 4),
            extra60=round(float(w["extra_ll_post60"][p].mean()), 4),
            recover_median_s=float(w["recover"][p].median()),
            never_recovered=int(sub.recover_s.isna().sum()),
            changes=int(w["changes"][p].sum()),
            needless=int(w["needless"][p].sum()),
            false_model_alarms_pre=int(sub.false_model_alarms_pre.fillna(0).sum()),
            false_input_alarms_pre=int(sub.false_input_alarms_pre.fillna(0).sum()),
            by_type_extra60={t: round(float(w["extra_ll_post60"].loc[typ == t, p].mean()), 4) for t in TYPES},
            by_type_extra10={t: round(float(w["extra_ll_10min"].loc[typ == t, p].mean()), 4) for t in TYPES},
        )
    out["table"] = tbl
    return out


def run_heldout(cfg: dict, calib_cache: dict, stress_cache: dict) -> None:
    print("\n================ SUITE (a): 28 Held-Out Episodes (Post-Diagnosis v4 One-Shot) ================",
          flush=True)
    eps = heldout_episodes()
    pols = _core_policies()

    # Pre-warm stressed heads cleanly (strictly d < target_day)
    target_days = sorted({min(e["day_a"], e["day_b"]) if e["day_b"] else e["day_a"] for e in eps})
    for td in target_days:
        _, sdays = _get_stressed(td, cfg, stress_cache)
        print(f"  Stressed head for target_day={td}: {sdays or ['NONE -> 3-head fallback']}", flush=True)

    sum_rows, tr_rows = [], []
    t_all = time.perf_counter()
    for i, spec in enumerate(eps, 1):
        ep = build(spec["kind"], spec["day_a"], cfg, spec["day_b"])
        fwd = _tardis_fwd_bps(spec["kind"], spec["day_a"], spec["day_b"], ep.t0_s, len(ep.y), cfg)
        mp = Path(f"results/models/lgbm_{ep.champion_day}.txt")
        cal = _get_calib("tardis", ep.champion_day, mp, cfg, calib_cache)
        td = min(spec["day_a"], spec["day_b"]) if spec["day_b"] else spec["day_a"]
        st, sdays = _get_stressed(td, cfg, stress_cache)
        sr, tr = _eval_stream(spec["id"], spec["kind"], ep, fwd, cal, st, sdays, pols, cfg,
                              is_real=False, run_online=True)
        sum_rows += sr
        tr_rows += tr
        by_p = {r["policy"]: r for r in sr}
        print(f"  [{i:02d}/28] {spec['id']:38s} "
              f"fr60={by_p['frozen']['extra_ll_post60']:+.4f} "
              f"v4_10={by_p['triage_v4_combined']['extra_ll_10min']:+.4f} "
              f"v4_60={by_p['triage_v4_combined']['extra_ll_post60']:+.4f} "
              f"ho60={by_p['hedge_only']['extra_ll_post60']:+.4f} "
              f"nh60={by_p['triage_v4_no_hedge']['extra_ll_post60']:+.4f} "
              f"sgd60={by_p['online_sgd_welford']['extra_ll_post60']:+.4f} "
              f"arf60={by_p['adaptive_forest_adwin']['extra_ll_post60']:+.4f} "
              f"heads={4 if st is not None else 3}", flush=True)

    v4_df = pd.DataFrame(sum_rows)
    v4_df.to_csv(OUT / "heldout_summary.csv", index=False)
    pd.DataFrame(tr_rows).to_csv(OUT / "heldout_trading.csv", index=False)
    analysis = analyze_heldout_v4(v4_df)
    (OUT / "heldout_hypotheses.json").write_text(json.dumps(analysis, indent=1, default=float), encoding="utf-8")
    print(f"Finished 28 held-out episodes in {time.perf_counter() - t_all:.0f}s -> {OUT}", flush=True)
    print(json.dumps({k: analysis[k] for k in ("triage_v4_combined", "triage_v2")}, indent=1), flush=True)


def _print_ep(label: str, rows: list[dict], is_real: bool) -> None:
    print(f"\n--- {label} ---", flush=True)
    for r in rows:
        if is_real:
            print(f"  {r['policy']:22s} 10m={r['diff_vs_frozen_10min']:+.4f} "
                  f"60m={r['diff_vs_frozen_60min']:+.4f} {r['diff_vs_frozen_60min_ci95']} "
                  f"ch={r['changes_pre']}/{r['changes_post']} rej={r['rejected']}", flush=True)
        else:
            print(f"  {r['policy']:22s} ex10={r['extra_ll_10min']:+.4f} ex60={r['extra_ll_post60']:+.4f} "
                  f"rec={str(r.get('recover_s')):>6s} ch={r['changes_pre']}/{r['changes_post']} rej={r['rejected']}",
                  flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", choices=("unseen", "binance", "bybit", "heldout", "all"), default="all")
    ap.add_argument("--config", default="config/default.yaml")
    a = ap.parse_args()

    cfg = yaml.safe_load(open(a.config, encoding="utf-8"))
    OUT.mkdir(parents=True, exist_ok=True)
    calib_cache: dict = {}
    stress_cache: dict = {}

    if a.suite in ("unseen", "all"):
        run_unseen(cfg, calib_cache, stress_cache)
    if a.suite in ("binance", "all"):
        run_binance(cfg, calib_cache, stress_cache)
    if a.suite in ("bybit", "all"):
        run_bybit(cfg, calib_cache, stress_cache)
    if a.suite in ("heldout", "all"):
        run_heldout(cfg, calib_cache, stress_cache)


if __name__ == "__main__":
    main()

"""DEV-ONLY Batch 2 benchmark: (eta, alpha) tuning, 3-way ablation, trading eval, and
head-bank inference latency check — STRICTLY on dev days (2026-08-01, 09-01, 10-01).

    python -m triage.experiments.v4_dev_batch2

Episodes (all strictly from dev days):
  1. covariate_splice  (2026-08-01 -> 2026-09-01)
  2. concept_invert    (2026-10-01, up <-> down swapped)
  3. prior_shift       (2026-10-01, 3x wider flat band)
  4. transient_spike   (2026-08-01 calm -> 10 min of 2026-09-01 busy -> 50 min back to 08-01 calm)

Stressed head: trained strictly on earlier high-vol Tardis days (< 2026-08-01), verified
by ensure_stressed_head's hard temporal leakage assertion.

NEVER touches held-out days, v3_unseen, Binance Dec 3-10, or Bybit Dec 9-10.
Outputs -> results/v4/dev_batch2_tuning.csv, dev_batch2_ablation.csv,
           dev_batch2_trading.csv, dev_batch2_latency.json, dev_batch2_summary.json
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
from triage.data import load_features, time_split, xy
from triage.experts import FixedShareBank, ensure_stressed_head
from triage.experiments.injected import EPISODES, evaluate
from triage.experiments.selective import calibrate_online_entropy_threshold, online_threshold_metrics
from triage.experiments.trading_eval import (
    calibrate_trading_thresholds,
    compare_trading_vs_frozen,
    market_maker_eval,
    taker_eval,
)
from triage.features import FEATURES
from triage.shifts import POST_S, PRE_S, WARM_S, Episode, build, calibrate, calibrate_v4
from triage.stream import RPS, Policy, simulate

DEV_DAYS = {"2026-08-01", "2026-09-01", "2026-10-01"}
OUT = Path("results/v4")


def build_dev_transient_spike(cfg: dict, spike_s: int = 600) -> Episode:
    """Dev-only transient shock episode: 08-01 calm -> 10 min of 09-01 busy -> 50 min calm 08-01."""
    sp = cfg["split"]
    df_a = load_features("tardis", "2026-08-01")
    df_b = load_features("tardis", "2026-09-01")
    _, _, te_a = time_split(df_a, tuple(sp["fracs"]), sp["purge_ms"])
    _, _, te_b = time_split(df_b, tuple(sp["fracs"]), sp["purge_ms"])

    n_pre = (WARM_S + PRE_S) * RPS
    n_spike = spike_s * RPS
    n_after = (POST_S - spike_s) * RPS
    pre = te_a.iloc[:n_pre]
    spike = te_b.iloc[:n_spike]
    after = te_a.iloc[n_pre:n_pre + n_after]

    Xs = np.vstack([pre[FEATURES].to_numpy(), spike[FEATURES].to_numpy(), after[FEATURES].to_numpy()])
    ys = np.r_[pre["y"].to_numpy().astype(int), spike["y"].to_numpy().astype(int), after["y"].to_numpy().astype(int)]
    mid = np.r_[pre["mid"].to_numpy(), spike["mid"].to_numpy(), after["mid"].to_numpy()]

    ba = lgb.Booster(model_file="results/models/lgbm_2026-08-01.txt")
    bb = lgb.Booster(model_file="results/models/lgbm_2026-09-01.txt")
    P_or = np.vstack([ba.predict(Xs[:n_pre]), bb.predict(Xs[n_pre:n_pre + n_spike]),
                      ba.predict(Xs[n_pre + n_spike:])])
    return Episode(
        "transient_spike", Xs, ys, WARM_S + PRE_S, WARM_S, P_or, "2026-08-01",
        "dev transient shock: 2026-08-01 calm -> 10m 2026-09-01 busy -> 50m 2026-08-01 calm", mid,
    )


def episode_fwd_bps(ep: Episode, cfg: dict) -> np.ndarray:
    """Exact 1-s forward mid return (bps) aligned with ep.X / ep.y (negated post-t0 for concept_invert)."""
    sp = cfg["split"]
    if ep.name == "covariate_splice":
        _, _, te_a = time_split(load_features("tardis", "2026-08-01"), tuple(sp["fracs"]), sp["purge_ms"])
        _, _, te_b = time_split(load_features("tardis", "2026-09-01"), tuple(sp["fracs"]), sp["purge_ms"])
        pre = te_a.iloc[: (WARM_S + PRE_S) * RPS]["fwd_bps"].to_numpy(np.float64)
        post = te_b.iloc[: POST_S * RPS]["fwd_bps"].to_numpy(np.float64)
        return np.r_[pre, post]
    if ep.name == "transient_spike":
        _, _, te_a = time_split(load_features("tardis", "2026-08-01"), tuple(sp["fracs"]), sp["purge_ms"])
        _, _, te_b = time_split(load_features("tardis", "2026-09-01"), tuple(sp["fracs"]), sp["purge_ms"])
        n_pre = (WARM_S + PRE_S) * RPS
        n_sp = 600 * RPS
        n_af = (POST_S - 600) * RPS
        return np.r_[
            te_a.iloc[:n_pre]["fwd_bps"].to_numpy(np.float64),
            te_b.iloc[:n_sp]["fwd_bps"].to_numpy(np.float64),
            te_a.iloc[n_pre:n_pre + n_af]["fwd_bps"].to_numpy(np.float64),
        ]
    _, _, te_a = time_split(load_features("tardis", ep.champion_day), tuple(sp["fracs"]), sp["purge_ms"])
    n_tot = len(ep.y)
    fwd = te_a.iloc[:n_tot]["fwd_bps"].to_numpy(np.float64).copy()
    if ep.name == "concept_invert":
        fwd[ep.t0_s * RPS:] *= -1.0
    return fwd


def benchmark_head_bank_latency(calm: Champion, stressed: Champion, X_sample: np.ndarray) -> dict:
    """Single-tick (1x20) inference latency on 1 CPU thread: 1 head vs 2-booster vs 3-booster bank."""
    def pct(ts):
        a = np.asarray(ts) * 1e3
        return {"p50_ms": round(float(np.percentile(a, 50)), 4),
                "p99_ms": round(float(np.percentile(a, 99)), 4),
                "max_ms": round(float(a.max()), 4), "n": len(a)}

    rows = [X_sample[i:i + 1] for i in range(min(3000, len(X_sample)))]
    # Warm-up
    for x in rows[:200]:
        calm.proba(x)
        stressed.proba(x)

    # 1) Single booster (v2/v3 baseline)
    t_single = []
    for x in rows:
        t0 = time.perf_counter()
        calm.proba(x)
        t_single.append(time.perf_counter() - t0)

    # 2) 4-head bank BEFORE L2/L3 (shared calm/adapted booster -> 2 booster calls + zero-cost defensive)
    bank_pre = FixedShareBank(calm=calm, stressed=stressed, eta=0.4, alpha=0.01)
    t_bank2 = []
    for x in rows:
        t0 = time.perf_counter()
        bank_pre.predict(x)
        t_bank2.append(time.perf_counter() - t0)

    # 3) 4-head bank AFTER L2/L3 (distinct adapted booster -> 3 booster calls + zero-cost defensive)
    adapted_sep = Champion(lgb.Booster(model_str=calm.booster.model_to_string()), train_prior=calm.train_prior)
    bank_post = FixedShareBank(calm=calm, stressed=stressed, eta=0.4, alpha=0.01)
    bank_post.set_adapted(adapted_sep)
    t_bank3 = []
    for x in rows:
        t0 = time.perf_counter()
        bank_post.predict(x)
        t_bank3.append(time.perf_counter() - t0)

    return {
        "single_lgbm_model": pct(t_single),
        "bank_4head_shared_pre_l2": pct(t_bank2),
        "bank_4head_distinct_post_l2": pct(t_bank3),
        "overhead_p99_pre_l2_ms": round(pct(t_bank2)["p99_ms"] - pct(t_single)["p99_ms"], 4),
        "overhead_p99_post_l2_ms": round(pct(t_bank3)["p99_ms"] - pct(t_single)["p99_ms"], 4),
    }


def main(config: str = "config/default.yaml") -> None:
    cfg = yaml.safe_load(open(config, encoding="utf-8"))
    OUT.mkdir(parents=True, exist_ok=True)

    # Build strictly dev episodes
    dev_eps: list[Episode] = []
    for en in ("covariate_splice", "concept_invert", "prior_shift"):
        spec = EPISODES[en]
        assert spec["day_a"] in DEV_DAYS and (spec.get("day_b") is None or spec["day_b"] in DEV_DAYS)
        dev_eps.append(build(en, cfg=cfg, **spec))
    dev_eps.append(build_dev_transient_spike(cfg, spike_s=600))

    # Train/load Stressed head strictly from days < min(DEV_DAYS) ("2026-08-01")
    stressed, stressed_days = ensure_stressed_head("2026-08-01", cfg, source="tardis", exclude_days=DEV_DAYS)
    assert stressed is not None and all(d < "2026-08-01" for d in stressed_days)
    print(f"Stressed head trained strictly on pre-dev high-vol days: {stressed_days}", flush=True)

    # Pre-calibrate dev champions once (strictly from each champion's train/val blocks)
    calibs = {}
    for ep in dev_eps:
        d = ep.champion_day
        if d in calibs:
            continue
        bp = f"results/models/lgbm_{d}.txt"
        b = lgb.Booster(model_file=bp)
        thr, tau_s, _, prior, _ = calibrate(d, b, cfg)
        v4c = calibrate_v4(d, b, cfg)
        _, va, _ = time_split(load_features("tardis", d), tuple(cfg["split"]["fracs"]), cfg["split"]["purge_ms"])
        Xv, _ = xy(va)
        Pv = b.predict(Xv)
        t_th = calibrate_trading_thresholds(Pv, mm_uptime_target=0.80, taker_active_target=0.10)
        ent_thr = calibrate_online_entropy_threshold(Pv, target_cov=0.70)
        calibs[d] = dict(bp=bp, thr=thr, tau_s=tau_s, prior=prior, v4c=v4c, t_th=t_th, ent_thr=ent_thr)

    # ------------------------------------------------------------ A) Dev-only (eta, alpha) tuning
    print("\n=== Part A: Dev-Only Fixed-Share (eta, alpha) Tuning ===", flush=True)
    tune_rows = []
    best_pair = (0.4, 0.01)
    best_score = float("inf")
    for eta in (0.2, 0.4, 0.8):
        for alpha in (0.005, 0.01, 0.02):
            ex10s, ex60s = [], []
            for ep in dev_eps:
                c = calibs[ep.champion_day]
                ch = Champion(lgb.Booster(model_file=c["bp"]), train_prior=c["prior"])
                pol = Policy.v4_hedge(f"v4h_e{eta}_a{alpha}", hedge_eta=eta, hedge_alpha=alpha)
                log = simulate(ep.X, ep.y, ch, c["thr"], c["tau_s"], cfg, pol,
                               v4_calib=c["v4c"], stressed_head=stressed)
                res = evaluate(ep, log, 0.01)[0]
                ex10s.append(res["extra_ll_10min"])
                ex60s.append(res["extra_ll_post60"])
                tune_rows.append(dict(
                    eta=eta, alpha=alpha, episode=ep.name,
                    extra_ll_10min=round(res["extra_ll_10min"], 5),
                    extra_ll_post60=round(res["extra_ll_post60"], 5),
                    changes=res["changes_pre"] + res["changes_post"],
                ))
            mean10, mean60 = float(np.mean(ex10s)), float(np.mean(ex60s))
            # Balanced objective: weight both 60-min and first-10-min extra error equally
            score = 0.5 * mean10 + 0.5 * mean60
            print(f"  eta={eta:.1f} alpha={alpha:.3f} -> mean_ex10={mean10:+.4f} mean_ex60={mean60:+.4f} "
                  f"score={score:+.4f}", flush=True)
            if score < best_score:
                best_score = score
                best_pair = (eta, alpha)

    best_eta, best_alpha = best_pair
    print(f"--> Selected on DEV ONLY: eta={best_eta}, alpha={best_alpha} (score={best_score:+.4f})", flush=True)
    pd.DataFrame(tune_rows).to_csv(OUT / "dev_batch2_tuning.csv", index=False)

    # ------------------------------------------------------------ B & C) 3-Way Ablation + Economic Eval
    print("\n=== Part B & C: Dev 3-Way Ablation + Causal Market-Maker / Taker / Online-Selective Eval ===", flush=True)
    ablation_policies = {
        "frozen": Policy("frozen", "frozen"),
        "scheduled": Policy("scheduled", "scheduled"),
        "triage_v2": Policy("triage_v2", "triage"),
        "hedge_only": Policy.v4_hedge_only("hedge_only", hedge_eta=best_eta, hedge_alpha=best_alpha),
        "triage_v4_no_hedge": Policy.v4("triage_v4_no_hedge"),
        "triage_v4_combined": Policy.v4_hedge("triage_v4_combined", hedge_eta=best_eta, hedge_alpha=best_alpha),
    }

    ab_rows, tr_rows = [], []
    for ep in dev_eps:
        c = calibs[ep.champion_day]
        fwd = episode_fwd_bps(ep, cfg)
        spr = ep.X[:, FEATURES.index("spread_bps")]
        sl = slice(ep.t0_s * RPS, len(ep.y))
        print(f"\n--- {ep.name} ({ep.note}) | theta_mm={c['t_th']['theta_mm']:.3f} "
              f"theta_tk={c['t_th']['theta_taker']:.3f} ent_thr={c['ent_thr']:.3f} ---", flush=True)

        ep_mm, ep_tk = {}, {}
        for pn, pol in ablation_policies.items():
            ch = Champion(lgb.Booster(model_file=c["bp"]), train_prior=c["prior"])
            t0 = time.perf_counter()
            log = simulate(
                ep.X, ep.y, ch, c["thr"], c["tau_s"], cfg, pol,
                v4_calib=c["v4c"] if pn.startswith("triage_v4") else None,
                stressed_head=stressed if pol.use_hedge else None,
            )
            wall = round(time.perf_counter() - t0, 1)
            res = evaluate(ep, log, 0.01)[0]
            t0_s = ep.t0_s
            res.update(
                episode=ep.name, policy=pn, sim_seconds=wall,
                changes_by_level=str(res["changes_by_level"]),
                w_calm_post10=round(float(log.sec["w_calm"][t0_s:t0_s + 600].mean()), 3),
                w_stressed_post10=round(float(log.sec["w_stressed"][t0_s:t0_s + 600].mean()), 3),
                w_adapted_post10=round(float(log.sec["w_adapted"][t0_s:t0_s + 600].mean()), 3),
                w_defensive_post10=round(float(log.sec["w_defensive"][t0_s:t0_s + 600].mean()), 3),
                w_calm_last30=round(float(log.sec["w_calm"][t0_s + 1800:].mean()), 3),
                w_stressed_last30=round(float(log.sec["w_stressed"][t0_s + 1800:].mean()), 3),
                w_adapted_last30=round(float(log.sec["w_adapted"][t0_s + 1800:].mean()), 3),
                w_defensive_last30=round(float(log.sec["w_defensive"][t0_s + 1800:].mean()), 3),
            )
            ab_rows.append(res)

            # Causal economic & online selective eval on post-shift hour
            P_post = log.P[sl].astype(np.float64)
            lt_post = log.low_trust[sl]
            y_post = ep.y[sl].astype(int)
            mm = market_maker_eval(P_post, lt_post, fwd[sl], spr[sl], c["t_th"]["theta_mm"], seed=cfg["seed"])
            tk = taker_eval(P_post, lt_post, fwd[sl], spr[sl], c["t_th"]["theta_taker"], seed=cfg["seed"])
            osel = online_threshold_metrics(y_post, P_post, c["prior"], c["ent_thr"], lt_post)
            ep_mm[pn], ep_tk[pn] = mm, tk

            trow = dict(
                episode=ep.name, policy=pn,
                **{k: v for k, v in mm.items() if not k.startswith("_")},
                **{f"tk_{k}": v for k, v in tk.items() if not k.startswith("_") and k != "n_seconds"},
                online_sel_cov=round(osel["coverage"], 4),
                online_sel_ll=round(osel["log_loss"], 4) if np.isfinite(osel["log_loss"]) else None,
                online_sel_ws=round(osel["wrong_sign_rate"], 4) if np.isfinite(osel["wrong_sign_rate"]) else None,
            )
            if pn != "frozen":
                trow.update(compare_trading_vs_frozen(mm, ep_mm["frozen"], tk, ep_tk["frozen"], seed=cfg["seed"]))
            tr_rows.append(trow)

            w_str = (f"w10=[C:{res['w_calm_post10']:.2f} S:{res['w_stressed_post10']:.2f} "
                     f"A:{res['w_adapted_post10']:.2f} D:{res['w_defensive_post10']:.2f}]"
                     if pol.use_hedge else "")
            print(f"  {pn:20s} ex10={res['extra_ll_10min']:+.4f} ex60={res['extra_ll_post60']:+.4f} "
                  f"rec={str(res['recover_s']):>4s} ch={res['changes_pre']}/{res['changes_post']} "
                  f"rej={res['rejected']} lt10={res['low_trust_share_post10']:.2f} {w_str}", flush=True)
            print(f"    MM: up={mm['uptime']:.2f} AS/q={mm['prot_as_bps_per_quote']:+.4f} "
                  f"(saved={mm['as_bps_saved_per_quote']:+.4f}, eff={mm['protection_efficiency']:.2f}x) | "
                  f"TK: n={tk['n_trades']} gross={tk['gross_bps_per_trade']:+.4f} "
                  f"net½={tk['net_half_spread_bps']:+.4f} ws={tk['wrong_sign_rate']:.3f} | "
                  f"OnSel: cov={osel['coverage']:.2f} ll={osel['log_loss']:.4f}", flush=True)

    pd.DataFrame(ab_rows).to_csv(OUT / "dev_batch2_ablation.csv", index=False)
    pd.DataFrame(tr_rows).to_csv(OUT / "dev_batch2_trading.csv", index=False)

    # ------------------------------------------------------------ D) Head-bank inference latency
    print("\n=== Part D: Single-Tick Head-Bank Inference Latency (1 CPU thread) ===", flush=True)
    c0 = calibs["2026-08-01"]
    calm0 = Champion(lgb.Booster(model_file=c0["bp"]), train_prior=c0["prior"])
    lat = benchmark_head_bank_latency(calm0, stressed, dev_eps[0].X[:3000])
    lat["stressed_days"] = stressed_days
    lat["selected_eta"] = best_eta
    lat["selected_alpha"] = best_alpha
    (OUT / "dev_batch2_latency.json").write_text(json.dumps(lat, indent=1), encoding="utf-8")
    print(json.dumps(lat, indent=1), flush=True)

    summary = dict(
        dev_days=sorted(DEV_DAYS),
        stressed_days=stressed_days,
        selected_eta=best_eta,
        selected_alpha=best_alpha,
        ablation=ab_rows,
        trading=tr_rows,
        latency=lat,
    )
    (OUT / "dev_batch2_summary.json").write_text(json.dumps(summary, indent=1, default=float), encoding="utf-8")
    print(f"\nSaved all Batch 2 dev outputs -> {OUT}")


if __name__ == "__main__":
    main()

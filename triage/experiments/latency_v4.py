"""End-to-end v4 hot-path latency: raw Binance message in, forecast out (idle AND while a model is
being retrained in another process), plus single-row inference against the online baselines.

    python -m triage.experiments.latency_v4            # run on mains power, nothing else open

It times the path the live demo runs (`triage.live_engine`): parse the JSON, update the order book,
close every 100 ms tick that ended, compute the 20 features, forecast. Timing starts once the
5-minute windows are full, so every timed forecast sees complete features.

Two hours of our own recording:
  quiet   2026-11-24, the hour used since the first latency test
  fomc    2026-12-09 18:38 to 19:13:51 UTC, the FOMC decision (messages are several times larger)

Configurations:
  * Legacy full SortedDict book + list/dict StreamingFeatures.update + 1 LightGBM
  * Two-tier pruned OrderBook + zero-allocation StreamingFeatures.update_into, with 1 LightGBM, the
    4-head FixedShareBank before any L2 fix (2 LightGBM calls) and after one (3 LightGBM calls)
  * the same three while a separate OS process retrains L3 models back to back (l3_threads=2)

Versions before 2026-12-15 made one feature row per message, so ticks with two messages or none
reset the feature windows and most features stayed empty. Those numbers are superseded.

Writes ONLY to results/v4/latency_fastpath_v4.json (never touches results/latency_fastpath.json).
"""
from __future__ import annotations

import argparse
import gc
import json
import multiprocessing as mp
import platform
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np

from triage.adapt import Champion, l3_retrain
from triage.book import OrderBook
from triage.data import load_arrays, split_masks
from triage.demo_assets import STRESSED_DAYS, load_config, load_setup, utc_ms
from triage.experts import FixedShareBank
from triage.live_demo import FOMC_PARTS
from triage.live_engine import VOL_5M, LiveGrid, percentiles_ms, quiet_gc, recorded
from triage.online_baselines import AdaptiveForestADWIN, OnlineSGDADWIN
from triage.preflight import busy_cpu_percent
from triage.stream_features import StreamingFeatures

OUT = Path("results/v4/latency_fastpath_v4.json")
QUIET_PART = Path("data/raw/BTCUSDT/2026-11-24/20261124T074619Z_p0001.jsonl.gz")
MODEL_DAY = "2026-11-01"
pct = percentiles_ms


def _day_arrays(cfg: dict):
    d = load_arrays("tardis", MODEL_DAY)
    tr, _, te = split_masks(d["ts"], tuple(cfg["split"]["fracs"]), cfg["split"]["purge_ms"])
    return d["X"], d["y"], tr, te


def _l3_background_worker(cfg: dict, started_evt, stop_evt, completed_count, total_fit_ms) -> None:
    """Separate OS process continuously running realistic L3 retraining (l3_threads=2)."""
    X, y, tr, _ = _day_arrays(cfg)
    n_win = cfg["adapt"]["fixes"]["l3_window_s"] * 10      # 30 minutes of 100 ms rows
    Xw, yw = np.ascontiguousarray(X[tr][:n_win]), np.ascontiguousarray(y[tr][:n_win])
    champ = load_setup(MODEL_DAY).champion()

    started_evt.set()
    while not stop_evt.is_set():
        t0 = time.perf_counter()
        _ = l3_retrain(champ, Xw, yw, cfg)
        dt_ms = (time.perf_counter() - t0) * 1e3
        with completed_count.get_lock():
            completed_count.value += 1
        with total_fit_ms.get_lock():
            total_fit_ms.value += dt_ms


def _run(msgs, forecast, legacy: bool = False, hot_bps: float = 5.0, prune_bps: float | None = 200.0,
         collect: bool = False) -> tuple[dict, list]:
    """One pass over raw messages. `forecast(x)` gets a 1x20 row of complete features."""
    grid = LiveGrid(OrderBook(None, None) if legacy else OrderBook(hot_bps, prune_bps))
    sf = StreamingFeatures()
    pc = time.perf_counter
    t_tick, kept = [], []
    first, timed = None, []                # message ranges with full feature windows
    quiet_gc()
    try:
        for ts, bp, bq, ap, aq, buy, sell in grid.ticks(msgs):
            t0 = pc()
            if legacy:
                x = np.asarray(sf.update(ts, bp, bq, ap, aq, buy, sell), dtype=np.float64).reshape(1, -1)
            else:
                x = sf.update_into(ts, bp, bq, ap, aq, buy, sell)
            ready = x[0, VOL_5M] == x[0, VOL_5M]
            if ready:
                forecast(x)
            dt = pc() - t0
            if not ready:                  # warm-up (start of the stream, or after a silent second)
                if first is not None:
                    timed.append(slice(first, len(grid.t_message)))
                    first = None
                continue
            if first is None:
                first = len(grid.t_message)
            grid.extra += dt
            t_tick.append(dt)
            if collect:
                kept.append((ts, tuple(bp), tuple(bq), tuple(ap), tuple(aq), x[0].copy()))
    finally:
        gc.enable()
        gc.unfreeze()
    if first is not None:
        timed.append(slice(first, None))
    total, book = (np.concatenate([np.asarray(t)[q] for q in timed]) for t in (grid.t_message, grid.t_book))
    return {
        "depth_messages_timed": len(total),
        "ticks_timed": len(t_tick),
        "book_parse_and_update": pct(book),
        "tick_features_predict": pct(t_tick),
        "fast_path_total": pct(total),
        "share_within_2ms": round(float((total <= 2e-3).mean()), 5),
        "sequence_gaps": grid.n["gaps"],
    }, kept


def _run_under_l3_load(msgs, forecast, cfg: dict, **kw) -> dict:
    """Run the timed replay while a separate OS process continuously runs L3 retraining."""
    started, stop = mp.Event(), mp.Event()
    completed, total_fit_ms = mp.Value("i", 0), mp.Value("d", 0.0)
    proc = mp.Process(target=_l3_background_worker, args=(cfg, started, stop, completed, total_fit_ms), daemon=True)
    proc.start()
    assert started.wait(timeout=60.0), "L3 background worker failed to start"
    time.sleep(0.25)                       # let it enter the LightGBM training loop first
    t_wall0 = time.perf_counter()
    res, _ = _run(msgs, forecast, **kw)
    t_wall = time.perf_counter() - t_wall0
    stop.set()
    proc.join(timeout=60.0)
    if proc.is_alive():
        proc.terminate()
        proc.join(timeout=5.0)
    n_done = int(completed.value)
    res["concurrent_l3"] = {
        "l3_threads": int(cfg["adapt"]["l3_threads"]),
        "retrain_window_rows": int(cfg["adapt"]["fixes"]["l3_window_s"] * 10),
        "replay_wall_s": round(t_wall, 2),
        "l3_retrains_completed_during_replay": n_done,
        "avg_l3_fit_s": round(total_fit_ms.value / 1e3 / n_done, 2) if n_done else None,
    }
    return res


def _benchmark_single_row_models(calm: Champion, stressed: Champion, cfg: dict) -> dict:
    """Direct 1x20 single-row inference comparison (1 CPU thread) across all model families."""
    X, y, tr, te = _day_arrays(cfg)
    stride = cfg["split"]["train_stride"]
    Xtr, ytr, Xte = X[tr][::stride], y[tr][::stride], X[te]
    rows = [np.ascontiguousarray(Xte[i:i + 1], dtype=np.float64) for i in range(3000)]

    # Warm start online baselines identically to production evaluation
    sgd = OnlineSGDADWIN(n_features=Xtr.shape[1], seed=cfg["seed"]).warm_start(Xtr, ytr)
    arf = AdaptiveForestADWIN(n_trees=10, seed=cfg["seed"]).warm_start(Xtr, ytr)
    arf_weights = 1.0 / np.maximum(arf.ewma_ll, 0.05)
    arf_weights /= arf_weights.sum()

    bank_pre = FixedShareBank(calm=calm, stressed=stressed, eta=0.8, alpha=0.005)
    adapted_sep = Champion(lgb.Booster(model_str=calm.booster.model_to_string()), train_prior=calm.train_prior)
    bank_post = FixedShareBank(calm=calm, stressed=stressed, eta=0.8, alpha=0.005)
    bank_post.set_adapted(adapted_sep)

    # Warm-up
    for x in rows[:200]:
        calm.proba(x)
        bank_pre.predict_one(x)
        bank_post.predict_one(x)
        sgd.clf.predict_proba(sgd._scale(x))
        _ = sum(w * arf._tree_proba(t, x) for w, t in zip(arf_weights, arf.trees))
    # Verify bit-exact parity of predict_one vs predict
    p_one = bank_post.predict_one(rows[0])
    p_full, _, _ = bank_post.predict(rows[0])
    assert float(np.max(np.abs(p_one - p_full))) < 1e-12

    def time_fn(fn):
        ts = []
        for x in rows:
            t0 = time.perf_counter()
            fn(x)
            ts.append(time.perf_counter() - t0)
        return pct(ts)

    return {
        "single_lgbm_champion": time_fn(calm.proba),
        "bank_4head_pre_l2_shared": time_fn(bank_pre.predict_one),
        "bank_4head_post_l2_distinct": time_fn(bank_post.predict_one),
        "online_sgd_adwin": time_fn(lambda x: sgd.clf.predict_proba(sgd._scale(x))),
        "adaptive_forest_adwin_10trees": time_fn(
            lambda x: sum(w * arf._tree_proba(t, x) for w, t in zip(arf_weights, arf.trees))
        ),
    }


def _banks(setup) -> tuple[Champion, FixedShareBank, FixedShareBank]:
    """The calm model alone, the bank before any L2 fix, and the bank with its own adapted trees."""
    calm, stressed = setup.champion(), setup.stressed()
    pre = FixedShareBank(calm=calm, stressed=stressed, eta=0.8, alpha=0.005)
    post = FixedShareBank(calm=calm, stressed=stressed, eta=0.8, alpha=0.005)
    post.set_adapted(Champion(lgb.Booster(model_str=calm.booster.model_to_string()), train_prior=calm.train_prior))
    return calm, pre, post


def _show(name: str, r: dict) -> None:
    f, b, t = r["fast_path_total"], r["book_parse_and_update"], r["tick_features_predict"]
    print(f"  {name:44s} p50={f['p50_ms']:.3f} p99={f['p99_ms']:.3f} max={f['max_ms']:.2f} ms  "
          f"within 2 ms {100 * r['share_within_2ms']:.2f}%  (book p99={b['p99_ms']:.3f}, tick p99={t['p99_ms']:.3f})",
          flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hot-bps", type=float, default=5.0)
    ap.add_argument("--prune-bps", type=float, default=200.0, help="0 = lossless full dict (no pruning)")
    ap.add_argument("--repeats", type=int, default=3, help="idle passes per configuration; the median p99 is kept")
    a = ap.parse_args()

    cfg, setup = load_config(), load_setup(MODEL_DAY)
    kw = dict(hot_bps=a.hot_bps, prune_bps=None if a.prune_bps <= 0 else a.prune_bps)
    calm, pre, post = _banks(setup)
    streams = {
        "quiet": list(recorded([QUIET_PART])),
        "fomc": list(recorded(FOMC_PARTS, utc_ms("2026-12-09 18:37:50"), utc_ms("2026-12-09 19:13:51"))),
    }
    z0 = np.zeros((1, 20), dtype=np.float64)
    for _ in range(1000):                  # wake the CPU before the first pass
        calm.proba(z0), pre.predict_one(z0), post.predict_one(z0)

    def idle(msgs, forecast, **more) -> dict:
        runs = sorted((_run(msgs, forecast, **more)[0] for _ in range(a.repeats)),
                      key=lambda r: r["fast_path_total"]["p99_ms"])
        runs[len(runs) // 2]["p99_of_each_pass"] = [r["fast_path_total"]["p99_ms"] for r in runs]
        return runs[len(runs) // 2]

    res: dict = {
        "machine": platform.processor() or platform.machine(), "python": platform.python_version(),
        "cpu_count": mp.cpu_count(), "quiet_part": QUIET_PART.as_posix(),
        "fomc_window_utc": "2026-12-09 18:37:50 to 19:13:51", "model_day": MODEL_DAY,
        "stressed_days": list(STRESSED_DAYS), "other_programs_cpu_percent": busy_cpu_percent(), **kw,
    }

    print("parity: two-tier book and update_into against the full book and update", flush=True)
    for name, msgs in streams.items():
        _, old = _run(msgs, calm.proba, legacy=True, collect=True)
        _, new = _run(msgs, calm.proba, collect=True, **kw)
        assert len(old) == len(new)
        bad = sum(x[:5] != y[:5] for x, y in zip(old, new))
        diff = float(max(np.abs(x[5] - y[5]).max() for x, y in zip(old, new)))
        res[f"parity_{name}"] = dict(ticks=len(new), top10_mismatches=bad, feature_max_abs_diff=diff)
        print(f"  {name}: {len(new)} ticks, {bad} top-10 mismatches, feature max diff {diff:.1e}", flush=True)
        assert bad == 0 and diff < 1e-9

    for name, msgs in streams.items():
        print(f"{name} hour, idle", flush=True)
        out = res[name] = {}
        out["legacy_1model_idle"] = idle(msgs, calm.proba, legacy=True)
        _show("legacy book, 1 model", out["legacy_1model_idle"])
        out["opt_1model_idle"] = idle(msgs, calm.proba, **kw)
        _show("1 model", out["opt_1model_idle"])
        out["opt_4head_pre_l2_idle"] = idle(msgs, pre.predict_one, **kw)
        _show("4 heads, before an L2 fix", out["opt_4head_pre_l2_idle"])
        out["opt_4head_post_l2_idle"] = idle(msgs, post.predict_one, **kw)
        _show("4 heads, after an L2 fix", out["opt_4head_post_l2_idle"])
        print(f"{name} hour, while another process retrains", flush=True)
        for key, fn in (("opt_1model", calm.proba), ("opt_4head_pre_l2", pre.predict_one),
                        ("opt_4head_post_l2", post.predict_one)):
            out[f"{key}_concurrent_l3"] = _run_under_l3_load(msgs, fn, cfg, **kw)
            _show(key, out[f"{key}_concurrent_l3"])

    print("single row inference", flush=True)
    res["single_row_inference_comparison"] = single_row = _benchmark_single_row_models(
        calm, setup.stressed(), cfg)
    for k, v in single_row.items():
        print(f"  {k:32s} p50={v['p50_ms']:.4f} p99={v['p99_ms']:.4f} max={v['max_ms']:.4f} ms", flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"\nSaved -> {OUT}")


if __name__ == "__main__":
    main()

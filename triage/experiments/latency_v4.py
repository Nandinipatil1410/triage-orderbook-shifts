"""End-to-end v4 hot-path latency benchmark (idle AND under concurrent L3 OS-process load),
plus direct single-row inference speed comparison vs AdaptiveForestADWIN & OnlineSGDADWIN.

    python -m triage.experiments.latency_v4

Replays the full 34,836-message live Binance hour (2026-11-24) message by message:
  * Legacy full SortedDict + list/dict StreamingFeatures + 1 LightGBM (idle)
  * Optimized pruned two-tier OrderBook + zero-alloc StreamingFeatures.update_into:
      - 1 LightGBM (idle)
      - 4-head FixedShareBank pre-L2 (shared calm/adapted booster -> 2 LightGBM calls, idle)
      - 4-head FixedShareBank post-L2 (distinct adapted booster -> 3 LightGBM calls, idle)
      - 1 LightGBM UNDER CONCURRENT L3 BACKGROUND RETRAINING (separate OS process, l3_threads=2)
      - 4-head FixedShareBank pre-L2 UNDER CONCURRENT L3 BACKGROUND RETRAINING
      - 4-head FixedShareBank post-L2 UNDER CONCURRENT L3 BACKGROUND RETRAINING
  * Direct single-row (1x20) inference latency: 1 LightGBM vs 4-head Bank vs AdaptiveForestADWIN vs OnlineSGDADWIN.

Writes ONLY to results/v4/latency_fastpath_v4.json (never touches results/latency_fastpath.json).
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import platform
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import yaml

from triage.adapt import Champion, l3_retrain
from triage.book import OrderBook
from triage.data import load_features, time_split, xy
from triage.experts import FixedShareBank, ensure_stressed_head
from triage.online_baselines import AdaptiveForestADWIN, OnlineSGDADWIN
from triage.raw_io import iter_file, list_parts
from triage.stream_features import StreamingFeatures

OUT = Path("results/v4/latency_fastpath_v4.json")


def pct(a) -> dict:
    arr = np.asarray(a, dtype=np.float64) * 1e3
    return {
        "p50_ms": round(float(np.percentile(arr, 50)), 4),
        "p95_ms": round(float(np.percentile(arr, 95)), 4),
        "p99_ms": round(float(np.percentile(arr, 99)), 4),
        "p999_ms": round(float(np.percentile(arr, 99.9)), 4),
        "max_ms": round(float(arr.max()), 4),
        "n": int(len(arr)),
    }


def _l3_background_worker(model_path: str, cfg: dict, started_evt, stop_evt,
                          completed_count, total_fit_ms) -> None:
    """Separate OS process continuously running realistic L3 retraining (l3_threads=2)."""
    df = load_features("tardis", "2026-11-01")
    sp = cfg["split"]
    tr, _, _ = time_split(df, tuple(sp["fracs"]), sp["purge_ms"])
    X, y = xy(tr, stride=1)
    # Realistic 30-min L3 retrain window (18,000 rows @ 100 ms)
    n_win = min(len(y), cfg["adapt"]["fixes"]["l3_window_s"] * 10)
    Xw, yw = np.ascontiguousarray(X[:n_win]), np.ascontiguousarray(y[:n_win])
    champ = Champion(lgb.Booster(model_file=model_path))

    started_evt.set()
    while not stop_evt.is_set():
        t0 = time.perf_counter()
        _ = l3_retrain(champ, Xw, yw, cfg)
        dt_ms = (time.perf_counter() - t0) * 1e3
        with completed_count.get_lock():
            completed_count.value += 1
        with total_fit_ms.get_lock():
            total_fit_ms.value += dt_ms


def _run_legacy_pass(msgs, champ: Champion):
    """Original full SortedDict + list/dict StreamingFeatures.update + 1 LightGBM."""
    book = OrderBook(hot_bps=None, prune_bps=None)
    sf = StreamingFeatures()
    buy = sell = 0.0
    buffer: list[dict] = []
    t_book, t_tick, t_total = [], [], []
    tops: list[tuple[int, list, list]] = []
    feats_sample: list[np.ndarray] = []
    P = None
    for c, d in msgs:
        if c == "snap":
            if not book.synced:
                book.load_snapshot(d)
                for ev in buffer:
                    book.apply(ev)
                buffer = []
            continue
        if c in ("trade", "tradebf"):
            if d["m"]:
                sell += float(d["q"])
            else:
                buy += float(d["q"])
            continue
        if c != "depth":
            continue
        if not book.synced:
            buffer.append(json.loads(d))
            continue
        t0 = time.perf_counter()
        ev = json.loads(d)
        book.apply(ev)
        t1 = time.perf_counter()
        if not book.synced:
            continue
        b, a_ = book.top(10)
        if len(b) < 10 or len(a_) < 10:
            continue
        ts = -(-int(ev["T"]) // 100) * 100
        x = sf.update(ts, [p for p, _ in b], [q for _, q in b], [p for p, _ in a_], [q for _, q in a_], buy, sell)
        P = champ.proba(np.asarray(x, dtype=np.float64).reshape(1, -1))
        t2 = time.perf_counter()
        buy = sell = 0.0
        t_book.append(t1 - t0)
        t_tick.append(t2 - t1)
        t_total.append(t2 - t0)
        tops.append((ev["u"], b, a_))
        if len(feats_sample) < 500:
            feats_sample.append(np.asarray(x, dtype=np.float64))
    assert P is not None and P.shape == (1, 3)
    return {
        "depth_messages_timed": len(t_total),
        "book_parse_and_update": pct(t_book),
        "tick_top10_features_predict": pct(t_tick),
        "fast_path_total": pct(t_total),
    }, tops, np.vstack(feats_sample)


def _run_optimized_pass(msgs, predictor, is_bank: bool = False,
                        hot_bps: float | None = 20.0, prune_bps: float | None = 500.0,
                        collect_tops: bool = False, collect_feats: bool = False):
    """Optimized two-tier pruned OrderBook + top_split + zero-alloc update_into + predictor."""
    book = OrderBook(hot_bps=hot_bps, prune_bps=prune_bps)
    sf = StreamingFeatures()
    buy = sell = 0.0
    buffer: list[dict] = []
    t_book, t_tick, t_total = [], [], []
    tops: list[tuple[int, list, list]] = []
    feats_sample: list[np.ndarray] = []
    P = None
    for c, d in msgs:
        if c == "snap":
            if not book.synced:
                book.load_snapshot(d)
                for ev in buffer:
                    book.apply(ev)
                buffer = []
            continue
        if c in ("trade", "tradebf"):
            if d["m"]:
                sell += float(d["q"])
            else:
                buy += float(d["q"])
            continue
        if c != "depth":
            continue
        if not book.synced:
            buffer.append(json.loads(d))
            continue
        t0 = time.perf_counter()
        ev = json.loads(d)
        book.apply(ev)
        t1 = time.perf_counter()
        if not book.synced:
            continue
        bp, bq, ap_, aq = book.top_split(10)
        if len(bp) < 10 or len(ap_) < 10:
            continue
        ts = -(-int(ev["T"]) // 100) * 100
        x = sf.update_into(ts, bp, bq, ap_, aq, buy, sell)
        if is_bank:
            P = predictor.predict_one(x)
        else:
            P = predictor.proba(x)
        t2 = time.perf_counter()
        buy = sell = 0.0
        t_book.append(t1 - t0)
        t_tick.append(t2 - t1)
        t_total.append(t2 - t0)
        if collect_tops:
            tops.append((ev["u"], list(zip(bp, bq)), list(zip(ap_, aq))))
        if collect_feats and len(feats_sample) < 500:
            feats_sample.append(x[0].copy())
    assert P is not None and P.shape == (1, 3)
    return {
        "depth_messages_timed": len(t_total),
        "book_parse_and_update": pct(t_book),
        "tick_top10_features_predict": pct(t_tick),
        "fast_path_total": pct(t_total),
    }, tops, (np.vstack(feats_sample) if feats_sample else None)


def _run_under_l3_load(msgs, predictor, is_bank: bool, model_path: str, cfg: dict,
                       hot_bps: float = 20.0, prune_bps: float = 500.0) -> dict:
    """Run the timed replay while a separate OS process continuously runs L3 retraining."""
    started = mp.Event()
    stop = mp.Event()
    completed = mp.Value("i", 0)
    total_fit_ms = mp.Value("d", 0.0)
    proc = mp.Process(
        target=_l3_background_worker,
        args=(model_path, cfg, started, stop, completed, total_fit_ms),
        daemon=True,
    )
    proc.start()
    assert started.wait(timeout=30.0), "L3 background worker failed to start"
    # Give worker 0.25s to enter LightGBM C++ training loop before timing starts
    time.sleep(0.25)
    t_wall0 = time.perf_counter()
    res, _, _ = _run_optimized_pass(msgs, predictor, is_bank=is_bank,
                                    hot_bps=hot_bps, prune_bps=prune_bps)
    t_wall = time.perf_counter() - t_wall0
    stop.set()
    proc.join(timeout=60.0)
    if proc.is_alive():
        proc.terminate()
        proc.join(timeout=5.0)
    n_done = int(completed.value)
    avg_fit_s = (total_fit_ms.value / 1e3 / n_done) if n_done > 0 else None
    res["concurrent_l3"] = {
        "l3_threads": int(cfg["adapt"]["l3_threads"]),
        "retrain_window_rows": int(cfg["adapt"]["fixes"]["l3_window_s"] * 10),
        "replay_wall_s": round(t_wall, 2),
        "l3_retrains_completed_during_replay": n_done,
        "avg_l3_fit_s": round(avg_fit_s, 2) if avg_fit_s is not None else None,
    }
    return res


def _benchmark_single_row_models(calm: Champion, stressed: Champion, cfg: dict) -> dict:
    """Direct 1x20 single-row inference comparison (1 CPU thread) across all model families."""
    df = load_features("tardis", "2026-11-01")
    sp = cfg["split"]
    tr, _, te = time_split(df, tuple(sp["fracs"]), sp["purge_ms"])
    Xtr, ytr = xy(tr, sp["train_stride"])
    Xte, _ = xy(te, stride=1)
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="data/raw/BTCUSDT/2026-11-24/20261124T074619Z_p0001.jsonl.gz")
    ap.add_argument("--model", default="results/models/lgbm_2026-11-01.txt")
    ap.add_argument("--config", default="config/default.yaml")
    ap.add_argument("--hot-bps", type=float, default=5.0)
    ap.add_argument("--prune-bps", type=float, default=200.0, help="0 = lossless full dict (no pruning)")
    a = ap.parse_args()

    cfg = yaml.safe_load(open(a.config, encoding="utf-8"))
    part = Path(a.part)
    if not part.exists():
        part = max(list_parts("data/raw"), key=lambda p: p.stat().st_size)
    recs = list(iter_file(part))
    msgs = [(r["c"], json.dumps(r["d"]) if r["c"] == "depth" else r["d"]) for r in recs]

    calm = Champion(lgb.Booster(model_file=a.model))
    # Strictly earlier stressed head (< 2026-11-01, excluding dev days)
    stressed, stressed_days = ensure_stressed_head(
        "2026-11-01", cfg, source="tardis", exclude_days={"2026-08-01", "2026-09-01", "2026-10-01"}
    )
    assert stressed is not None and all(d < "2026-11-01" for d in stressed_days)

    bank_pre = FixedShareBank(calm=calm, stressed=stressed, eta=0.8, alpha=0.005)
    adapted_sep = Champion(lgb.Booster(model_str=calm.booster.model_to_string()), train_prior=calm.train_prior)
    bank_post = FixedShareBank(calm=calm, stressed=stressed, eta=0.8, alpha=0.005)
    bank_post.set_adapted(adapted_sep)

    prune_bps = None if a.prune_bps <= 0 else a.prune_bps
    # Warm-up (also wakes laptop CPU turbo boost before pass 1 so all passes compare fairly)
    z0 = np.zeros((1, 20), dtype=np.float64)
    for _ in range(1000):
        calm.proba(z0)
        bank_pre.predict_one(z0)
        bank_post.predict_one(z0)

    print("1/7 Legacy full SortedDict + 1 LightGBM (idle)...", flush=True)
    legacy_res, legacy_tops, legacy_feats = _run_legacy_pass(msgs, calm)

    print("2/7 Optimized fast path + 1 LightGBM (idle)...", flush=True)
    opt_1m_idle, opt_tops, opt_feats = _run_optimized_pass(
        msgs, calm, is_bank=False, hot_bps=a.hot_bps, prune_bps=prune_bps,
        collect_tops=True, collect_feats=True,
    )
    assert len(legacy_tops) == len(opt_tops)
    mismatches = sum(1 for a_t, b_t in zip(legacy_tops, opt_tops) if a_t != b_t)
    feat_max_diff = float(np.nanmax(np.abs(legacy_feats - opt_feats)))
    print(f"    parity check: top10_mismatches={mismatches}/{len(opt_tops)}, feat_max_diff={feat_max_diff:.2e}", flush=True)
    assert mismatches == 0, f"Top-10 mismatch detected: {mismatches}"
    assert feat_max_diff < 1e-12, f"Feature parity mismatch: {feat_max_diff}"

    print("3/7 Optimized fast path + 4-head Bank pre-L2 (idle)...", flush=True)
    opt_bank_pre_idle, _, _ = _run_optimized_pass(
        msgs, bank_pre, is_bank=True, hot_bps=a.hot_bps, prune_bps=prune_bps
    )

    print("4/7 Optimized fast path + 4-head Bank post-L2 distinct (idle)...", flush=True)
    opt_bank_post_idle, _, _ = _run_optimized_pass(
        msgs, bank_post, is_bank=True, hot_bps=a.hot_bps, prune_bps=prune_bps
    )

    print("5/7 Optimized fast path + 1 LightGBM UNDER CONCURRENT L3 RETRAIN (l3_threads=2)...", flush=True)
    opt_1m_l3 = _run_under_l3_load(msgs, calm, False, a.model, cfg, a.hot_bps, prune_bps)

    print("6/7 Optimized fast path + 4-head Bank pre-L2 UNDER CONCURRENT L3 RETRAIN...", flush=True)
    opt_bank_pre_l3 = _run_under_l3_load(msgs, bank_pre, True, a.model, cfg, a.hot_bps, prune_bps)

    print("7/7 Optimized fast path + 4-head Bank post-L2 UNDER CONCURRENT L3 RETRAIN...", flush=True)
    opt_bank_post_l3 = _run_under_l3_load(msgs, bank_post, True, a.model, cfg, a.hot_bps, prune_bps)

    print("Direct single-row (1x20) model inference comparison (including AdaptiveForestADWIN)...", flush=True)
    single_row = _benchmark_single_row_models(calm, stressed, cfg)

    res = {
        "machine": platform.processor() or platform.machine(),
        "python": platform.python_version(),
        "cpu_count": mp.cpu_count(),
        "part": part.as_posix(),
        "hot_bps": a.hot_bps,
        "prune_bps": prune_bps,
        "stressed_days": stressed_days,
        "top10_compared": len(opt_tops),
        "top10_mismatches": mismatches,
        "feature_parity_max_abs_diff": feat_max_diff,
        "legacy_full_sorteddict_1model_idle": legacy_res,
        "opt_1model_idle": opt_1m_idle,
        "opt_4head_pre_l2_idle": opt_bank_pre_idle,
        "opt_4head_post_l2_idle": opt_bank_post_idle,
        "opt_1model_concurrent_l3": opt_1m_l3,
        "opt_4head_pre_l2_concurrent_l3": opt_bank_pre_l3,
        "opt_4head_post_l2_concurrent_l3": opt_bank_post_l3,
        "single_row_inference_comparison": single_row,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"\nSaved -> {OUT}")
    for key in (
        "legacy_full_sorteddict_1model_idle",
        "opt_1model_idle",
        "opt_4head_pre_l2_idle",
        "opt_4head_post_l2_idle",
        "opt_1model_concurrent_l3",
        "opt_4head_pre_l2_concurrent_l3",
        "opt_4head_post_l2_concurrent_l3",
    ):
        fp = res[key]["fast_path_total"]
        bk = res[key]["book_parse_and_update"]
        tk = res[key]["tick_top10_features_predict"]
        print(f"  {key:38s} total p50={fp['p50_ms']:.3f} p99={fp['p99_ms']:.3f} max={fp['max_ms']:.3f} ms "
              f"(book p99={bk['p99_ms']:.3f}, tick p99={tk['p99_ms']:.3f})", flush=True)
    print("\nSingle-row (1x20) inference comparison:", flush=True)
    for k, v in single_row.items():
        print(f"  {k:32s} p50={v['p50_ms']:.4f} p99={v['p99_ms']:.4f} max={v['max_ms']:.4f} ms", flush=True)


if __name__ == "__main__":
    main()

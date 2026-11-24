"""End-to-end fast-path timing on recorded live data (one CPU thread).

    python -m triage.experiments.latency_fastpath [--part <raw part file>]

Replays one recorded hour from data/raw message by message, as the live system would see it:
  per depth message (every 100 ms): JSON parse + order-book update        -> "book"
  per 100 ms tick: top-10 read -> streaming 20 features -> LightGBM P(down, flat, up) -> "tick"
  "fast path" = book + tick for the same message: everything between receiving the message and
  having the probabilities. Proposal target: p99 <= 2 ms.
Output: results/latency_fastpath.json
"""
from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np

from triage.adapt import Champion
from triage.book import OrderBook
from triage.raw_io import iter_file, list_parts
from triage.stream_features import StreamingFeatures


def pct(a):
    a = np.asarray(a) * 1e3
    return {"p50_ms": round(float(np.percentile(a, 50)), 4), "p99_ms": round(float(np.percentile(a, 99)), 4),
            "p999_ms": round(float(np.percentile(a, 99.9)), 4), "max_ms": round(float(a.max()), 4), "n": len(a)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default=None, help="raw part file (default: largest recorded part)")
    ap.add_argument("--model", default="results/models/lgbm_2026-11-01.txt")
    a = ap.parse_args()
    part = Path(a.part) if a.part else max(list_parts("data/raw"), key=lambda p: p.stat().st_size)
    recs = list(iter_file(part))
    # live messages arrive as text: re-serialise once so the timed loop includes json.loads
    msgs = [(r["c"], json.dumps(r["d"]) if r["c"] == "depth" else r["d"]) for r in recs]
    champ = Champion(lgb.Booster(model_file=a.model))
    for _ in range(200):  # warm-up
        champ.proba(np.zeros((1, 20)))

    book, sf = OrderBook(), StreamingFeatures()
    buy = sell = 0.0
    buffer: list[dict] = []   # depth events seen before the book is synced (not timed)
    t_book, t_tick, t_total = [], [], []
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
                sell += float(d["q"])   # buyer is maker -> taker sold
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
    assert P.shape == (1, 3)
    res = {"machine": platform.processor() or platform.machine(), "python": platform.python_version(),
           "part": part.as_posix(), "depth_messages_timed": len(t_total),
           "book_parse_and_update": pct(t_book), "tick_top10_features_predict": pct(t_tick),
           "fast_path_total": pct(t_total)}
    Path("results/latency_fastpath.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

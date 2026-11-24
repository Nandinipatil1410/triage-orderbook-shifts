"""Replay raw live recordings -> the common 100 ms grid (triage.grid).

    python -m triage.replay                       # every session under data/raw
    python -m triage.replay --raw-dir data/raw_vm

One file per recording session: data/grid/live/<session_id>.feather

The book is rebuilt with the same update-ID rules as the recorder (triage.book).
Within a session the depth stream is processed as one continuous chain, so hourly
part boundaries cost nothing; only real gaps/disconnects invalidate the book.

Self-check: whenever a REST snapshot arrives while our book is already synced and the
book reaches exactly the snapshot's update id, we compare our top-10 with Binance's.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from triage.book import GAP, OK, OrderBook
from triage.grid import LEVELS, finalize_grid
from triage.raw_io import iter_parts, list_parts

STALE_MS = 1000


def _top_tuple(book: OrderBook):
    b, a = book.top(LEVELS)
    return b, a


def replay_session(parts: list[Path]) -> tuple[pd.DataFrame, dict]:
    book = OrderBook()
    buffer: list[dict] = []
    trades: dict[int, tuple[int, float, bool, float]] = {}
    rows: list[list] = []
    next_k: int | None = None
    last_T: int | None = None
    upd_since_emit = 0
    pending_check: tuple[int, list, list] | None = None
    st = defaultdict(int)

    def emit(k: int) -> None:
        nonlocal upd_since_emit
        if book.synced and last_T is not None and k * 100 - last_T <= STALE_MS:
            b, a = _top_tuple(book)
            if len(b) == LEVELS and len(a) == LEVELS:
                rows.append([k * 100, *(p for p, _ in b), *(q for _, q in b),
                             *(p for p, _ in a), *(q for _, q in a),
                             upd_since_emit, k * 100 - last_T])
                upd_since_emit = 0
                return
        st["grid_invalid"] += 1
        upd_since_emit = 0

    def check_snapshot() -> None:
        nonlocal pending_check
        if pending_check is None or not book.synced or book.last_u is None:
            return
        sid, sb, sa = pending_check
        if book.last_u == sid:
            b, a = _top_tuple(book)
            ok = ([(p, q) for p, q in b] == sb) and ([(p, q) for p, q in a] == sa)
            st["snapshot_check_match" if ok else "snapshot_check_MISMATCH"] += 1
            pending_check = None
        elif book.last_u > sid:
            st["snapshot_check_unaligned"] += 1
            pending_check = None

    for _, rec in iter_parts(parts):
        c, d = rec["c"], rec["d"]
        if c in ("trade", "tradebf"):
            trades[d["a"]] = (int(d["T"]), float(d["q"]), bool(d["m"]), float(d["p"]))
            continue
        if c == "meta":
            if d["event"] == "disconnect" and d.get("stream") == "depth":
                book.invalidate()
                buffer = []
                st["depth_disconnects"] += 1
            continue
        if c == "snap":
            if book.synced:
                sb = sorted(((float(p), float(q)) for p, q in d["bids"] if float(q) > 0), reverse=True)[:LEVELS]
                sa = sorted((float(p), float(q)) for p, q in d["asks"] if float(q) > 0)[:LEVELS]
                pending_check = (int(d["lastUpdateId"]), sb, sa)
                check_snapshot()
                continue
            book.load_snapshot(d)
            for i, b in enumerate(buffer):
                was_first = book.first_pending
                if book.apply(b) == GAP:
                    if not was_first:
                        buffer = buffer[i:]
                    break
            if book.synced:
                buffer = []
                st["syncs"] += 1
            continue
        if c != "depth":
            continue
        T = int(d["T"])
        k = -(-T // 100)
        if next_k is None:
            next_k = k
        if k - next_k > 600:  # >1 min without depth: don't emit a long run of stale points
            next_k = k
        while next_k < k:
            emit(next_k)
            next_k += 1
        if book.synced:
            s = book.apply(d)
            if s == GAP:
                st["gaps"] += 1
                buffer = [d]
            elif s == OK:
                last_T = T
                upd_since_emit += 1
                check_snapshot()
        else:
            buffer.append(d)
    if next_k is not None:
        emit(next_k)

    cols = (["ts"] + [f"bp{i}" for i in range(LEVELS)] + [f"bq{i}" for i in range(LEVELS)]
            + [f"ap{i}" for i in range(LEVELS)] + [f"aq{i}" for i in range(LEVELS)]
            + ["n_book_updates", "stale_ms"])
    g = pd.DataFrame(rows, columns=cols)

    if trades:
        tr = pd.DataFrame.from_dict(trades, orient="index", columns=["T", "q", "m", "p"]).sort_index()
        k = -(-tr["T"].to_numpy(np.int64) // 100)
        taker_buy = ~tr["m"].to_numpy(bool)  # m = buyer is maker -> taker was the seller
        q = tr["q"].to_numpy(float)
        tb = pd.DataFrame({"ts": k * 100, "buy_qty": np.where(taker_buy, q, 0.0),
                           "sell_qty": np.where(taker_buy, 0.0, q), "n_trades": 1,
                           "last_trade_px": tr["p"].to_numpy(float)})
        tb = tb.groupby("ts").agg(buy_qty=("buy_qty", "sum"), sell_qty=("sell_qty", "sum"),
                                  n_trades=("n_trades", "sum"), last_trade_px=("last_trade_px", "last"))
        g = g.merge(tb, left_on="ts", right_index=True, how="left")
        st["trades"] = len(trades)
        ids = np.sort(np.fromiter(trades.keys(), dtype=np.int64))
        st["trade_ids_missing"] = int((ids[-1] - ids[0] + 1) - len(ids))
    g = finalize_grid(g, source="live")
    st["grid_rows"] = len(g)
    st["grid_hours"] = round(len(g) / 36000, 3)
    return g, dict(st)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default="data/raw")
    ap.add_argument("--out-dir", default="data/grid/live")
    ap.add_argument("--symbol", default="BTCUSDT")
    a = ap.parse_args()
    by_session: dict[str, list[Path]] = defaultdict(list)
    for p in list_parts(a.raw_dir, a.symbol):
        by_session[p.name.split("_p")[0]].append(p)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    report = {}
    for sid, parts in sorted(by_session.items()):
        g, st = replay_session(sorted(parts))
        g.to_feather(out / f"{sid}.feather", compression="zstd")
        report[sid] = st
        print(sid, json.dumps(st))
    (out / "replay_report.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()

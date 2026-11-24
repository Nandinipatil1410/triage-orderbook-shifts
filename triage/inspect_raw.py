"""Audit the raw recordings: how many hours do we really have, and how clean are they?

    python -m triage.inspect_raw                 # all parts
    python -m triage.inspect_raw --since 2026-11-24

For every part file the book is rebuilt with the same update-ID rules as the
recorder (triage.book). "Valid book time" counts only time between a successful
sync and the next gap/disconnect -- this is the number to quote as usable data.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from triage.book import GAP, OK, OrderBook
from triage.raw_io import iter_file, list_parts


def audit_part(path: Path) -> dict:
    book = OrderBook()
    buffer: list[dict] = []
    counts: Counter = Counter()
    first_t = last_t = None
    valid_ns = 0
    valid_start = None
    max_depth_gap_ms = 0.0
    last_depth_t = None
    crossed = 0
    metas: Counter = Counter()
    clean_end = False

    for rec in iter_file(path):
        c, t, d = rec["c"], rec["t"], rec["d"]
        counts[c] += 1
        first_t = t if first_t is None else first_t
        last_t = t
        if c == "meta":
            metas[d["event"]] += 1
            if d["event"] in ("part_end", "session_end"):
                clean_end = True
            if d["event"] == "disconnect" and d.get("stream") == "depth":
                if valid_start is not None:
                    valid_ns += t - valid_start
                    valid_start = None
                book.invalidate()
                buffer = []
        elif c == "depth":
            if last_depth_t is not None:
                max_depth_gap_ms = max(max_depth_gap_ms, (t - last_depth_t) / 1e6)
            last_depth_t = t
            if book.synced:
                st = book.apply(d)
                if st == GAP:
                    if valid_start is not None:
                        valid_ns += t - valid_start
                        valid_start = None
                    buffer = [d]
                elif st == OK and counts["depth"] % 50 == 0 and book.crossed():
                    crossed += 1
            else:
                buffer.append(d)
        elif c == "snap":
            if not book.synced:
                book.load_snapshot(d)
                for i, b in enumerate(buffer):
                    was_first = book.first_pending
                    if book.apply(b) == GAP:
                        if not was_first:
                            buffer = buffer[i:]
                        break
                if book.synced:
                    buffer = []
                    valid_start = t
    if valid_start is not None and last_t is not None:
        valid_ns += last_t - valid_start

    span_h = (last_t - first_t) / 3.6e12 if first_t else 0.0
    return dict(
        file=path.name, size_mb=round(path.stat().st_size / 1e6, 2),
        start_utc=_fmt(first_t), end_utc=_fmt(last_t),
        span_h=round(span_h, 3), valid_book_h=round(valid_ns / 3.6e12, 3),
        depth=counts["depth"], trades=counts["trade"] + counts["tradebf"],
        snaps=counts["snap"], gaps=metas["gap"], disconnects=metas["disconnect"],
        trade_gaps=metas["trade_gap"], max_depth_gap_ms=round(max_depth_gap_ms, 1),
        crossed_checks=crossed, clean_end=clean_end,
    )


def _fmt(t_ns):
    if t_ns is None:
        return None
    from datetime import datetime, timezone
    return datetime.fromtimestamp(t_ns / 1e9, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default="data/raw")
    ap.add_argument("--symbol", default="BTCUSDT")
    ap.add_argument("--since", default=None, help="YYYY-MM-DD (UTC day folder)")
    ap.add_argument("--json", default="data/raw/inventory.json")
    args = ap.parse_args()
    parts = list_parts(args.raw_dir, args.symbol)
    if args.since:
        parts = [p for p in parts if p.parent.name >= args.since]
    rows = [audit_part(p) for p in parts]
    cols = ["file", "start_utc", "span_h", "valid_book_h", "size_mb", "depth", "trades",
            "gaps", "disconnects", "trade_gaps", "max_depth_gap_ms", "clean_end"]
    print(" | ".join(cols))
    for r in rows:
        print(" | ".join(str(r[c]) for c in cols))
    tot = dict(parts=len(rows),
               span_h=round(sum(r["span_h"] for r in rows), 3),
               valid_book_h=round(sum(r["valid_book_h"] for r in rows), 3),
               size_mb=round(sum(r["size_mb"] for r in rows), 1),
               gaps=sum(r["gaps"] for r in rows),
               disconnects=sum(r["disconnects"] for r in rows),
               sessions=len({r["file"].split("_p")[0] for r in rows}))
    if tot["span_h"] > 0:
        tot["mb_per_hour"] = round(tot["size_mb"] / tot["span_h"], 1)
    print("TOTAL", json.dumps(tot))
    Path(args.json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.json).write_text(json.dumps({"total": tot, "parts": rows}, indent=1))


if __name__ == "__main__":
    main()

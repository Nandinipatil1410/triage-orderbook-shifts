"""Compare CryptoHFTData (CHD) Binance futures BTCUSDT with our own recording on the overlap.

usage: python -I scripts/chd_overlap_check.py <chd_orderbook.parquet> <chd_trades.parquet> <our.jsonl.gz> [<our2.jsonl.gz> ...]

1. trades: each of our aggTrades covers CHD trade ids f..l; check price and summed quantity.
2. book: start from CHD's book at the update id where our first depth message begins (pu),
   then build two books side by side, one from CHD's updates, one from ours, and compare
   the top 10 levels each side at every update id where both streams have a boundary.
"""
import gzip
import heapq
import json
import sys
from collections import defaultdict
from datetime import datetime, timezone
from decimal import Decimal

import numpy as np
import pyarrow.parquet as pq


def utc(ms):
    return datetime.fromtimestamp(ms / 1000, timezone.utc).strftime("%H:%M:%S")


def load_ours(paths):
    depth, trades = [], []
    for p in paths:
        with gzip.open(p, "rt") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                m = json.loads(line)
                d = m.get("d") or {}
                if m.get("c") == "depth" and d.get("e") == "depthUpdate":
                    depth.append(d)
                elif m.get("c") == "trade" and d.get("e") == "aggTrade":
                    trades.append(d)
    return depth, trades


def chd_events(path):
    t = pq.read_table(path, columns=["event_time", "event_type", "final_update_id",
                                     "prev_final_update_id", "side", "price", "quantity"])
    cols = {c: t[c].to_pylist() for c in t.column_names}
    ev = []
    cur = None
    for i in range(t.num_rows):
        key = (cols["event_type"][i], cols["final_update_id"][i])
        if cur is None or key != cur["key"]:
            cur = {"key": key, "type": key[0], "u": key[1], "pu": cols["prev_final_update_id"][i],
                   "E": cols["event_time"][i], "b": [], "a": []}
            ev.append(cur)
        (cur["b"] if cols["side"][i] == "bid" else cur["a"]).append((cols["price"][i], cols["quantity"][i]))
    return ev


def apply(book, side_levels):
    for p, q in side_levels:
        if Decimal(q) == 0:
            book.pop(p, None)
        else:
            book[p] = q


def top(book, n, bid):
    keys = heapq.nlargest(n, book, key=Decimal) if bid else heapq.nsmallest(n, book, key=Decimal)
    return [(k, book[k]) for k in keys]


def main(chd_ob, chd_tr, ours):
    depth, aggs = load_ours(ours)
    print(f"ours: {len(depth):,} depth msgs, {len(aggs):,} aggTrades, "
          f"{utc(depth[0]['E'])}..{utc(depth[-1]['E'])} UTC")

    # ---- trades
    t = pq.read_table(chd_tr, columns=["trade_id", "price", "quantity", "order_type"])
    price = dict(zip(t["trade_id"].to_pylist(), t["price"].to_pylist()))
    qty = dict(zip(t["trade_id"].to_pylist(), t["quantity"].to_pylist()))
    na = {i for i, o in zip(t["trade_id"].to_pylist(), t["order_type"].to_pylist()) if o == "NA"}
    print(f"CHD zero-size 'NA' placeholder trades: {len(na)} (ignored)")
    lo, hi = min(price), max(price)
    n = ok = bad = 0
    for a in aggs:
        if a["f"] < lo or a["l"] > hi:
            continue
        n += 1
        ids = [i for i in range(a["f"], a["l"] + 1) if i not in na]
        if all(i in price for i in ids) and all(price[i] == a["p"] for i in ids) and \
                sum(Decimal(qty[i]) for i in ids) == Decimal(a["q"]):
            ok += 1
        else:
            bad += 1
    print(f"trades: {n:,} of our aggTrades inside CHD's hour; match {ok:,}, differ {bad}")

    # ---- book
    ev = chd_events(chd_ob)
    chd_u = {e["u"] for e in ev if e["type"] == "update"}
    ours_in = [d for d in depth if ev[0]["u"] <= d["pu"] and d["u"] <= ev[-1]["u"]]
    common = sum(d["u"] in chd_u for d in ours_in)
    print(f"book: {len(ours_in):,} of our depth msgs inside CHD's hour; "
          f"our end ids that are also CHD end ids: {common:,}")

    # start at the first of our messages whose pu is also a CHD boundary
    chd_all_u = {e["u"] for e in ev}
    s = next(i for i, d in enumerate(ours_in) if d["pu"] in chd_all_u)
    # stop at our first sequence break (a reconnect: our book would need our own new snapshot)
    stop = next((i for i in range(s + 1, len(ours_in)) if ours_in[i]["pu"] != ours_in[i - 1]["u"]), len(ours_in))
    if stop < len(ours_in):
        print(f"  our own stream breaks at {utc(ours_in[stop - 1]['E'])} UTC; comparing "
              f"{utc(ours_in[s]['E'])}..{utc(ours_in[stop - 1]['E'])} UTC")
    ours_in = ours_in[s:stop]
    start_pu = ours_in[0]["pu"]
    bids, asks = {}, {}
    k = 0
    while k < len(ev) and ev[k]["u"] <= start_pu:
        e = ev[k]
        if e["type"] == "snapshot":
            bids, asks = {}, {}
        apply(bids, e["b"]); apply(asks, e["a"])
        k += 1
    if ev[k - 1]["u"] != start_pu:
        print(f"  CHD has no boundary at our start id {start_pu}; nearest {ev[k - 1]['u']}")
        return
    ob, oa = dict(bids), dict(asks)        # our book, seeded with CHD state at the same update id
    same = diff = 0
    first_diff = None
    for d in ours_in:
        apply(ob, d["b"]); apply(oa, d["a"])
        while k < len(ev) and ev[k]["u"] <= d["u"]:
            apply(bids, ev[k]["b"]); apply(asks, ev[k]["a"])
            k += 1
        if ev[k - 1]["u"] != d["u"]:
            continue                       # no common boundary here
        if top(ob, 10, True) == top(bids, 10, True) and top(oa, 10, False) == top(asks, 10, False):
            same += 1
        else:
            diff += 1
            first_diff = first_diff or utc(d["E"])
    print(f"book top 10 per side at common ids: identical {same:,}, different {diff}"
          + (f" (first at {first_diff} UTC)" if first_diff else ""))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3:])

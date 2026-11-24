"""Check our book reconstruction against Binance's own top-10 stream.

    python -m triage.validate_book --seconds 120

Subscribes to the diff stream (what we record) and Binance's partial-depth stream
btcusdt@depth10@100ms on one connection. Whenever both refer to the same final
update id `u`, our rebuilt top-10 (prices and quantities) must equal Binance's.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import time

import aiohttp
import websockets

from triage.book import GAP, OrderBook

URL = "wss://fstream.binance.com/public/stream?streams=btcusdt@depth@100ms/btcusdt@depth10@100ms"
REST = "https://fapi.binance.com/fapi/v1/depth?symbol=BTCUSDT&limit=1000"


async def run(seconds: float) -> dict:
    book, buffer = OrderBook(), []
    ours: dict[int, tuple] = {}     # u -> our top10 after applying that event
    theirs: dict[int, tuple] = {}   # u -> Binance partial top10
    res = dict(compared=0, match=0, mismatch=0, gaps=0)
    async with aiohttp.ClientSession() as http, websockets.connect(URL, max_size=2**24) as ws:
        snap_task, t_end = None, time.time() + seconds
        while time.time() < t_end:
            m = json.loads(await asyncio.wait_for(ws.recv(), 10))
            d = m["data"]
            if m["stream"].endswith("depth10@100ms"):
                theirs[d["u"]] = (tuple((float(p), float(q)) for p, q in d["b"]),
                                  tuple((float(p), float(q)) for p, q in d["a"]))
            elif book.synced:
                if book.apply(d) == GAP:
                    res["gaps"] += 1
                    buffer = [d]
                else:
                    b, a = book.top(10)
                    ours[d["u"]] = (tuple(b), tuple(a))
            else:
                buffer.append(d)
                if snap_task is None:
                    snap_task = asyncio.create_task(http.get(REST))
                elif snap_task.done():
                    r = snap_task.result()
                    book.load_snapshot(await r.json())
                    snap_task = None
                    for b in buffer:
                        book.apply(b)
                    buffer = []
            for u in [u for u in theirs if u in ours]:
                res["compared"] += 1
                res["match" if ours.pop(u) == theirs.pop(u) else "mismatch"] += 1
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=120)
    res = asyncio.run(run(ap.parse_args().seconds))
    print(json.dumps(res))


if __name__ == "__main__":
    main()

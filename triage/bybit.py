"""Bybit public daily data (USDT perpetual, BTCUSDT) -> the same 100 ms grid as Binance/Tardis.

An EXTRA test set on a second exchange. The main system stays on Binance.

    python -m triage.bybit download 2026-11-10    # order book (ob200) + trades, ~0.35 GB per day
    python -m triage.bybit grid 2026-11-10        # -> data/grid/bybit/<day>.feather, data/features/bybit/<day>.feather
    python -m triage.bybit all 2026-11-09 2026-11-10 --delete-raw

Sources (free, no account):
  order book  https://quote-saver.bycsi.com/orderbook/linear/BTCUSDT/<day>_BTCUSDT_ob200.data.zip
              JSON lines: first a "snapshot" (top 200 levels), then "delta" messages (~100 ms);
              size "0" deletes a level; data.u must rise by exactly 1, a new snapshot resets the book.
  trades      https://public.bybit.com/trading/BTCUSDT/BTCUSDT<day>.csv.gz
              timestamp in seconds, side = taker side ("Buy"/"Sell").
The zip is read as a stream (one day unzips to ~1.5 GB), so it is never extracted to disk.
"""
from __future__ import annotations

import argparse
import heapq
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import yaml

from triage.grid import LEVELS, finalize_grid

RAW = Path("data/bybit/raw")
OB_URL = "https://quote-saver.bycsi.com/orderbook/linear/{sym}/{day}_{sym}_ob200.data.zip"
TR_URL = "https://public.bybit.com/trading/{sym}/{sym}{day}.csv.gz"


def ob_path(day: str, sym: str = "BTCUSDT") -> Path:
    return RAW / f"{day}_{sym}_ob200.data.zip"


def tr_path(day: str, sym: str = "BTCUSDT") -> Path:
    return RAW / f"{sym}{day}.csv.gz"


def _fetch(url: str, out: Path) -> None:
    if out.exists() and out.stat().st_size > 0:
        print(f"have {out}")
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".part")
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        with open(tmp, "wb") as fh:
            for chunk in r.iter_content(1 << 20):
                fh.write(chunk)
    tmp.replace(out)
    print(f"got {out} ({out.stat().st_size / 1e6:.0f} MB)")


def download(day: str, sym: str = "BTCUSDT") -> None:
    _fetch(OB_URL.format(sym=sym, day=day), ob_path(day, sym))
    _fetch(TR_URL.format(sym=sym, day=day), tr_path(day, sym))


def book_to_bins(path: Path) -> tuple[pd.DataFrame, dict]:
    """Replay snapshot + deltas; one row per 100 ms bin with the top-10 book after the last
    message in that bin (bin k covers (100(k-1), 100k] ms). Bins after a sequence gap are
    dropped until the next snapshot."""
    bids: dict[float, float] = {}
    asks: dict[float, float] = {}
    rows_k, rows_book, rows_n = [], [], []
    cur_k, n_in_bin, prev_u, valid = None, 0, None, False
    stats = dict(messages=0, snapshots=0, seq_gaps=0, crossed_bins=0)

    def emit(k):
        if not valid or len(bids) < LEVELS or len(asks) < LEVELS:
            return
        bp = heapq.nlargest(LEVELS, bids)
        ap = heapq.nsmallest(LEVELS, asks)
        if bp[0] >= ap[0]:
            stats["crossed_bins"] += 1
            return
        rows_k.append(k)
        rows_book.append(bp + [bids[p] for p in bp] + ap + [asks[p] for p in ap])
        rows_n.append(n_in_bin)

    with zipfile.ZipFile(path) as z, z.open(z.namelist()[0]) as fh:
        for line in fh:
            m = json.loads(line)
            d = m["data"]
            k = -(-int(m["ts"]) // 100)
            if cur_k is not None and k != cur_k:
                emit(cur_k)
                n_in_bin = 0
            cur_k = k
            stats["messages"] += 1
            n_in_bin += 1
            if m["type"] == "snapshot":
                stats["snapshots"] += 1
                bids.clear()
                asks.clear()
                valid = True
            elif prev_u is not None and d["u"] != prev_u + 1:
                stats["seq_gaps"] += 1
                valid = False
            prev_u = d["u"]
            for side, book in (("b", bids), ("a", asks)):
                for p, q in d[side]:
                    p, q = float(p), float(q)
                    if q == 0.0:
                        book.pop(p, None)
                    else:
                        book[p] = q
        if cur_k is not None:
            emit(cur_k)

    cols = ([f"bp{i}" for i in range(LEVELS)] + [f"bq{i}" for i in range(LEVELS)]
            + [f"ap{i}" for i in range(LEVELS)] + [f"aq{i}" for i in range(LEVELS)])
    df = pd.DataFrame(np.asarray(rows_book, dtype=np.float64), columns=cols, index=pd.Index(rows_k, name="k"))
    df["n_book_updates"] = rows_n
    return df, stats


def trades_to_bins(path: Path) -> pd.DataFrame:
    t = pd.read_csv(path, usecols=["timestamp", "side", "size", "price"])
    ms = np.round(t["timestamp"].to_numpy(np.float64) * 1000).astype(np.int64)
    k = -(-ms // 100)
    buy = (t["side"] == "Buy").to_numpy()
    q = t["size"].to_numpy(float)
    df = pd.DataFrame({"k": k, "buy_qty": np.where(buy, q, 0.0), "sell_qty": np.where(buy, 0.0, q),
                       "n_trades": 1, "last_trade_px": t["price"].to_numpy(float)})
    return df.groupby("k").agg(buy_qty=("buy_qty", "sum"), sell_qty=("sell_qty", "sum"),
                               n_trades=("n_trades", "sum"), last_trade_px=("last_trade_px", "last"))


def to_grid(day: str, sym: str = "BTCUSDT") -> tuple[Path, dict]:
    book, stats = book_to_bins(ob_path(day, sym))
    trades = trades_to_bins(tr_path(day, sym))
    # same rule as Tardis: forward-fill onto every 100 ms point, drop states older than 1 s
    full = pd.RangeIndex(book.index.min(), book.index.max() + 1)
    upd = book["n_book_updates"].reindex(full, fill_value=0)
    last_k = pd.Series(np.where(upd > 0, full, np.nan), index=full).ffill()
    present = pd.Series(1.0, index=book.index).reindex(full)  # NaN where the book was invalid
    book = book.drop(columns="n_book_updates").reindex(full).ffill()
    last_valid = pd.Series(np.where(present.notna(), full, np.nan), index=full).ffill()
    book["n_book_updates"] = upd
    book["stale_ms"] = (full - np.minimum(last_k.to_numpy(), last_valid.to_numpy())) * 100
    book = book[book["stale_ms"] <= 1000]
    g = book.join(trades, how="left")
    g.index.name = "k"
    g = g.reset_index()
    g["ts"] = g.pop("k").astype(np.int64) * 100
    g = finalize_grid(g, source="bybit")
    out = Path("data/grid/bybit") / f"{day}.feather"
    out.parent.mkdir(parents=True, exist_ok=True)
    g.to_feather(out, compression="zstd")
    stats.update(grid_rows=len(g), grid_hours=round(len(g) / 36000, 3))
    return out, stats


def features(day: str, cfg_path: str = "config/default.yaml") -> Path:
    from triage.build_features import build_one
    cfg = yaml.safe_load(open(cfg_path, encoding="utf-8"))
    out = Path("data/features/bybit") / f"{day}.feather"
    build_one(Path("data/grid/bybit") / f"{day}.feather", out, cfg["labels"])
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["download", "grid", "all"])
    ap.add_argument("days", nargs="+")
    ap.add_argument("--delete-raw", action="store_true", help="delete the raw files after gridding")
    a = ap.parse_args()
    log = Path("results/bybit/grid_log.json")
    log.parent.mkdir(parents=True, exist_ok=True)
    done = json.loads(log.read_text()) if log.exists() else {}
    for day in a.days:
        if a.cmd in ("download", "all"):
            download(day)
        if a.cmd in ("grid", "all"):
            out, st = to_grid(day)
            features(day)
            done[day] = st
            log.write_text(json.dumps(done, indent=1))
            print(f"{day}: {json.dumps(st)}", flush=True)
            if a.delete_raw:
                ob_path(day).unlink(missing_ok=True)
                tr_path(day).unlink(missing_ok=True)


if __name__ == "__main__":
    sys.exit(main())

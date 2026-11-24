"""Tardis.dev free historical days (first day of every month) -> 100 ms grid.

    python -m triage.tardis download 2026-11-01            # book_snapshot_25 + trades
    python -m triage.tardis grid 2026-11-01                # -> data/grid/tardis/2026-11-01.feather
    python -m triage.tardis all --from 2020-01 --to 2026-12   # every free day in a range

Without an API key Tardis serves only the first day of each month.
book_snapshot_25 rows are full top-25 snapshots stamped with exchange time (us);
trades rows carry the taker side ("buy"/"sell").
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from triage.grid import LEVELS, finalize_grid

BASE = "https://datasets.tardis.dev/v1/binance-futures"
RAW = Path("data/tardis")


def path_for(dtype: str, day: str, symbol: str = "BTCUSDT") -> Path:
    return RAW / dtype / f"{symbol}_{day}.csv.gz"


def download(day: str, dtypes=("book_snapshot_25", "trades"), symbol: str = "BTCUSDT") -> None:
    y, m, d = day.split("-")
    for dt in dtypes:
        out = path_for(dt, day, symbol)
        if out.exists() and out.stat().st_size > 0:
            print(f"have {out}")
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        url = f"{BASE}/{dt}/{y}/{m}/{d}/{symbol}.csv.gz"
        tmp = out.with_suffix(".part")
        with requests.get(url, stream=True, timeout=60) as r:
            if r.status_code != 200:
                print(f"SKIP {dt} {day}: HTTP {r.status_code} {r.text[:150]}")
                continue
            with open(tmp, "wb") as fh:
                for chunk in r.iter_content(1 << 20):
                    fh.write(chunk)
        tmp.replace(out)
        print(f"got {out} ({out.stat().st_size / 1e6:.1f} MB)")


def book_to_bins(path: Path) -> pd.DataFrame:
    """Last top-10 snapshot per 100 ms bin (bin k covers (100(k-1), 100k] ms)."""
    cols = ["timestamp"]
    for i in range(LEVELS):
        cols += [f"bids[{i}].price", f"bids[{i}].amount", f"asks[{i}].price", f"asks[{i}].amount"]
    parts = []
    for ch in pd.read_csv(path, usecols=cols, chunksize=400_000):
        k = -(-ch["timestamp"].to_numpy(np.int64) // 100_000)  # ceil(us / 100 ms)
        ch = ch.drop(columns="timestamp")
        ch["k"] = k
        g = ch.groupby("k", sort=True)
        last = g.last()
        last["n_book_updates"] = g.size()
        parts.append(last)
    df = pd.concat(parts)
    # a bin split across two chunks: keep the later row, add the counts
    cnt = df.groupby(level=0)["n_book_updates"].sum()
    df = df[~df.index.duplicated(keep="last")]
    df["n_book_updates"] = cnt
    ren = {}
    for i in range(LEVELS):
        ren.update({f"bids[{i}].price": f"bp{i}", f"bids[{i}].amount": f"bq{i}",
                    f"asks[{i}].price": f"ap{i}", f"asks[{i}].amount": f"aq{i}"})
    return df.rename(columns=ren)


def trades_to_bins(path: Path) -> pd.DataFrame:
    t = pd.read_csv(path, usecols=["timestamp", "side", "price", "amount"])
    k = -(-t["timestamp"].to_numpy(np.int64) // 100_000)
    buy = (t["side"] == "buy").to_numpy()
    q = t["amount"].to_numpy(float)
    df = pd.DataFrame({"k": k, "buy_qty": np.where(buy, q, 0.0), "sell_qty": np.where(buy, 0.0, q),
                       "n_trades": 1, "last_trade_px": t["price"].to_numpy(float)})
    return df.groupby("k").agg(buy_qty=("buy_qty", "sum"), sell_qty=("sell_qty", "sum"),
                               n_trades=("n_trades", "sum"), last_trade_px=("last_trade_px", "last"))


def to_grid(day: str, symbol: str = "BTCUSDT", out_dir: Path = Path("data/grid/tardis")) -> Path:
    book = book_to_bins(path_for("book_snapshot_25", day, symbol))
    trades = trades_to_bins(path_for("trades", day, symbol))
    # forward-fill the book onto every 100 ms point; a state older than 1 s is dropped (stale)
    full = pd.RangeIndex(book.index.min(), book.index.max() + 1)
    upd = book["n_book_updates"].reindex(full, fill_value=0)
    last_k = pd.Series(np.where(upd > 0, full, np.nan), index=full).ffill()
    book = book.drop(columns="n_book_updates").reindex(full).ffill()
    book["n_book_updates"] = upd
    book["stale_ms"] = (full - last_k.to_numpy()) * 100
    book = book[book["stale_ms"] <= 1000]
    g = book.join(trades, how="left")
    g.index.name = "k"
    g = g.reset_index()
    g["ts"] = g.pop("k").astype(np.int64) * 100
    g = finalize_grid(g, source="tardis")
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{day}.feather"
    g.to_feather(out, compression="zstd")
    return out


def free_days(frm: str, to: str) -> list[str]:
    months = pd.period_range(frm, to, freq="M")
    return [f"{p.year:04d}-{p.month:02d}-01" for p in months]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["download", "grid", "all"])
    ap.add_argument("day", nargs="?")
    ap.add_argument("--from", dest="frm", default="2020-01")
    ap.add_argument("--to", default="2026-12")
    a = ap.parse_args()
    days = [a.day] if a.day else free_days(a.frm, a.to)
    if a.cmd in ("download", "all"):
        for d in days:
            download(d)
    if a.cmd in ("grid", "all"):
        for d in days:
            if not path_for("book_snapshot_25", d).exists():
                continue
            out = to_grid(d)
            print(f"grid {d} -> {out}")


if __name__ == "__main__":
    sys.exit(main())

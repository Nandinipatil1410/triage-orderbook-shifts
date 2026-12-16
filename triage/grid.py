"""The common 100 ms grid that every data source is turned into.

One row per 100 ms point `ts` (exchange time, ms, multiple of 100), holding the book
state *after* all updates with time <= ts, plus the trades in (ts-100, ts]:

    ts, bp0..bp9, bq0..bq9, ap0..ap9, aq0..aq9      top-10 book
    buy_qty, sell_qty, n_trades, last_trade_px       taker trades in the last 100 ms
    n_book_updates, stale_ms                         diagnostics (source dependent!)
    source                                           "live" | "tardis"

Rows exist only where the book was valid (synced, not crossed, updated within 1 s).
A jump in ts therefore marks a gap; features and labels never span a gap.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:  # type hints only: the live demo must start without pandas
    import pandas as pd

LEVELS = 10
BOOK_COLS = ([f"bp{i}" for i in range(LEVELS)] + [f"bq{i}" for i in range(LEVELS)]
             + [f"ap{i}" for i in range(LEVELS)] + [f"aq{i}" for i in range(LEVELS)])
TRADE_COLS = ["buy_qty", "sell_qty", "n_trades"]


def finalize_grid(g: pd.DataFrame, source: str) -> pd.DataFrame:
    for c in TRADE_COLS:
        g[c] = g[c].fillna(0.0) if c in g else 0.0
    if "last_trade_px" not in g:
        g["last_trade_px"] = np.nan
    g = g[g["bp0"] < g["ap0"]]  # drop crossed/locked books
    g = g.sort_values("ts").reset_index(drop=True)
    g["source"] = source
    cols = ["ts"] + BOOK_COLS + TRADE_COLS + ["last_trade_px", "n_book_updates", "stale_ms", "source"]
    g = g[cols]
    g[BOOK_COLS] = g[BOOK_COLS].astype("float64")
    return g


def segments(ts: np.ndarray) -> np.ndarray:
    """Segment id per row: a new segment starts wherever ts does not advance by exactly 100."""
    brk = np.ones(len(ts), dtype=bool)
    brk[1:] = np.diff(ts) != 100
    return np.cumsum(brk) - 1

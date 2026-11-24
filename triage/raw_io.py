"""Reading and writing the raw recording format.

Each recording *session* (one run of the recorder) writes hourly parts:
    data/raw/<SYMBOL>/<YYYY-MM-DD>/<session_id>_p<NNNN>.jsonl.gz

One JSON object per line:
    {"t": <local receive time, ns since epoch>, "c": <channel>, "d": <payload>}

channels:
    depth  - raw Binance depthUpdate event (diff-depth @100ms)
    trade  - raw Binance aggTrade event
    tradebf- aggTrade fetched over REST to fill a trade-id gap after a reconnect
    snap   - REST depth snapshot {"lastUpdateId", "bids", "asks", ...}
    meta   - recorder events: session_start, gap, disconnect, resync, part_end, ...

Files are flushed with a gzip sync point every few seconds, so a file cut off by a
crash or power loss is still readable up to the last flush (we just stop at the
truncated tail).
"""
from __future__ import annotations

import gzip
import json
import zlib
from pathlib import Path
from typing import Iterator


def iter_file(path: str | Path) -> Iterator[dict]:
    """Yield records from one part file; tolerate a truncated tail."""
    path = Path(path)
    try:
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            for line in fh:
                if not line.endswith("\n"):
                    break  # partial last line from a crash
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    break
    except (EOFError, zlib.error, gzip.BadGzipFile):
        return  # truncated file: everything up to the last sync point was yielded


def list_parts(raw_dir: str | Path, symbol: str = "BTCUSDT") -> list[Path]:
    """All part files for a symbol, in chronological order (names sort by time)."""
    root = Path(raw_dir) / symbol
    return sorted(root.glob("*/*.jsonl.gz"), key=lambda p: p.name)


def iter_parts(paths: list[Path]) -> Iterator[tuple[Path, dict]]:
    for p in paths:
        for rec in iter_file(p):
            yield p, rec

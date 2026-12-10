"""CryptoHFTData (free) Binance USD-M futures BTCUSDT hour files -> the common 100 ms grid.

Used to recover Binance hours our live recorder did not capture: its gaps, and real events
from before it was started (their history starts 2025-06-28). The main system stays on
Binance; this is the same Binance stream, recorded by a third party.

    python -m triage.chd download 2026-12-04T20 2026-12-05T02          # UTC hours, inclusive
    python -m triage.chd grid     2026-12-04T20 2026-12-05T02 --name crash_2026-12-04
        -> data/grid/chd/<name>.feather, data/features/chd/<name>.feather,
           results/chd/grid_log.json (sequence breaks, snapshot checks, trade-id holes)

Source (no account, 60 files a minute per IP; each hour appears ~15 min after it ends):
  https://api.cryptohftdata.com/download?file=binance_futures/<YYYY-MM-DD>/<HH>/BTCUSDT_<kind>.parquet
  kind = orderbook: one row per price level of a REST "snapshot" or a diff "update" event,
         with Binance's update ids (first U, final u, previous-final pu); quantity "0" deletes.
  kind = trades:    one row per individual trade (trade_id, price, quantity, trade_time,
         is_buyer_maker). Rows with order_type "NA" are zero-size placeholders: dropped.

Checked against our own recorder on 2026-12-09 19h and 2026-12-10 12h UTC: every aggTrade
matched their trades, and the top 10 levels per side were identical at every common
update id (results/chd/overlap_check.json).

Grid rules follow the Tardis grid the champions are trained on: the book is binned by
exchange event time E (ceil to 100 ms), a state older than 1 s is dropped, and n_trades
counts individual trades. The book is rebuilt with triage.book.OrderBook (Binance's
update-id rules): a sequence break invalidates it until the next snapshot.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq
import requests
import yaml

from triage.book import GAP, OK, OrderBook
from triage.grid import LEVELS, finalize_grid

RAW = Path("data/raw/cryptohftdata/binance_futures")
URL = "https://api.cryptohftdata.com/download?file=binance_futures/{day}/{hh}/{sym}_{kind}.parquet"
STALE_MS = 1000
BOOK_COLS = ["event_time", "event_type", "first_update_id", "final_update_id",
             "prev_final_update_id", "side", "price", "quantity"]


def hours(frm: str, to: str) -> list[datetime]:
    a, b = datetime.strptime(frm, "%Y-%m-%dT%H"), datetime.strptime(to, "%Y-%m-%dT%H")
    return [a + timedelta(hours=i) for i in range(int((b - a).total_seconds() // 3600) + 1)]


def path_for(h: datetime, kind: str, sym: str = "BTCUSDT") -> Path:
    return RAW / f"{h:%Y-%m-%d_%H}_{sym}_{kind}.parquet"


def download(hs: list[datetime], sym: str = "BTCUSDT", tries: int = 4) -> list[str]:
    missing = []
    for h in hs:
        for kind in ("orderbook", "trades"):
            out = path_for(h, kind, sym)
            if out.exists() and out.stat().st_size > 0:
                print(f"have {out.name}")
                continue
            out.parent.mkdir(parents=True, exist_ok=True)
            url = URL.format(day=f"{h:%Y-%m-%d}", hh=f"{h:%H}", sym=sym, kind=kind)
            for t in range(1, tries + 1):
                try:
                    with requests.get(url, stream=True, timeout=(30, 300)) as r:
                        if r.status_code == 404:
                            print(f"MISSING {out.name} (404)")
                            missing.append(out.name)
                            break
                        r.raise_for_status()
                        tmp = out.with_suffix(".part")
                        with open(tmp, "wb") as fh:
                            for chunk in r.iter_content(1 << 20):
                                fh.write(chunk)
                    tmp.replace(out)
                    print(f"got {out.name} ({out.stat().st_size / 1e6:.0f} MB)", flush=True)
                    break
                except requests.RequestException as e:
                    print(f"  try {t} {out.name}: {type(e).__name__}", flush=True)
                    time.sleep(5 * t)
            else:
                missing.append(out.name)
            time.sleep(1.1)  # stay under 60 files a minute
    return missing


def _events(path: Path, batch_rows: int = 200_000):
    """Yield one book event at a time (rows of the same type and final id), streaming the file."""
    cur = None
    for b in pq.ParquetFile(path).iter_batches(batch_size=batch_rows, columns=BOOK_COLS):
        c = {n: b.column(n).to_pylist() for n in BOOK_COLS}
        for i in range(b.num_rows):
            key = (c["event_type"][i], c["final_update_id"][i])
            if cur is None or key != cur[0]:
                if cur is not None:
                    yield cur
                cur = [key, c["event_time"][i], c["first_update_id"][i], c["prev_final_update_id"][i], [], []]
            (cur[4] if c["side"][i] == "bid" else cur[5]).append((c["price"][i], c["quantity"][i]))
    if cur is not None:
        yield cur


def book_grid(paths: list[Path], st: dict) -> pd.DataFrame:
    book = OrderBook()
    rows, next_k, last_E, upd, fresh = [], None, None, 0, None

    def emit(k: int) -> None:
        nonlocal upd
        if book.synced and not book.first_pending and last_E is not None and k * 100 - last_E <= STALE_MS:
            b, a = book.top(LEVELS)
            if len(b) == LEVELS and len(a) == LEVELS:
                rows.append([k * 100, *(p for p, _ in b), *(q for _, q in b),
                             *(p for p, _ in a), *(q for _, q in a), upd, k * 100 - last_E])
                upd = 0
                return
        st["grid_invalid"] += 1
        upd = 0

    for path in paths:
        for (etype, u), E, U, pu, bids, asks in _events(path):
            if etype == "snapshot":
                st["snapshots"] += 1
                if book.synced and not book.first_pending:
                    # mid-stream checkpoint: compare with our book when both are at the same id
                    if book.last_u == u:
                        sb = sorted(((float(p), float(q)) for p, q in bids if float(q) > 0), reverse=True)[:LEVELS]
                        sa = sorted((float(p), float(q)) for p, q in asks if float(q) > 0)[:LEVELS]
                        bt, at = book.top(LEVELS)
                        st["snapshot_check_match" if (bt == sb and at == sa) else "snapshot_check_MISMATCH"] += 1
                    continue
                book.load_snapshot({"lastUpdateId": u, "bids": bids, "asks": asks})
                st["syncs"] += 1
                fresh = u
                continue
            if fresh is not None:
                # CHD checkpoints sit exactly between two updates (next pu == snapshot id), which
                # Binance's REST rule (U <= id <= u) does not cover: continue the chain from it
                if pu == fresh:
                    book.first_pending, book.last_u = False, fresh
                fresh = None
            k = -(-int(E) // 100)
            if next_k is None:
                next_k = k
            if k - next_k > 600:
                next_k = k
            while next_k < k:
                emit(next_k)
                next_k += 1
            st["updates"] += 1
            s = book.apply({"U": U, "u": u, "pu": pu, "b": bids, "a": asks})
            if s == GAP:
                st["sequence_breaks"] += 1
            elif s == OK:
                last_E = int(E)
                upd += 1
        print(f"  {path.name}: {st['updates']:,} updates so far, breaks {st['sequence_breaks']}", flush=True)
    if next_k is not None:
        emit(next_k)
    cols = (["ts"] + [f"bp{i}" for i in range(LEVELS)] + [f"bq{i}" for i in range(LEVELS)]
            + [f"ap{i}" for i in range(LEVELS)] + [f"aq{i}" for i in range(LEVELS)]
            + ["n_book_updates", "stale_ms"])
    return pd.DataFrame(rows, columns=cols)


def trade_bins(paths: list[Path], st: dict) -> pd.DataFrame:
    parts, ids = [], []
    for path in paths:
        t = pq.read_table(path, columns=["trade_id", "price", "quantity", "trade_time", "is_buyer_maker", "order_type"])
        na = pc.equal(t["order_type"], "NA")
        st["na_placeholders_dropped"] += int(pc.sum(na).as_py() or 0)
        ids.append(t["trade_id"].to_numpy())  # before dropping: placeholders still use trade ids
        t = t.filter(pc.invert(na))
        q = pc.cast(t["quantity"], "float64").to_numpy()
        px = pc.cast(t["price"], "float64").to_numpy()
        k = -(-t["trade_time"].to_numpy().astype(np.int64) // 100)
        buy = ~t["is_buyer_maker"].to_numpy(zero_copy_only=False)  # buyer is maker -> taker sold
        parts.append(pd.DataFrame({"ts": k * 100, "buy_qty": np.where(buy, q, 0.0),
                                   "sell_qty": np.where(buy, 0.0, q), "n_trades": 1, "last_trade_px": px}))
    allid = np.sort(np.concatenate(ids))
    st["trades"] = int(len(allid))
    st["trade_ids_missing"] = int((allid[-1] - allid[0] + 1) - len(np.unique(allid))) if len(allid) else 0
    tr = pd.concat(parts)
    return tr.groupby("ts").agg(buy_qty=("buy_qty", "sum"), sell_qty=("sell_qty", "sum"),
                                n_trades=("n_trades", "sum"), last_trade_px=("last_trade_px", "last"))


def to_grid(hs: list[datetime], name: str, sym: str = "BTCUSDT") -> tuple[Path, dict]:
    st: dict = defaultdict(int)
    obs = [path_for(h, "orderbook", sym) for h in hs]
    trs = [path_for(h, "trades", sym) for h in hs]
    absent = [p.name for p in obs + trs if not p.exists()]
    if absent:
        raise FileNotFoundError(f"download first: {absent}")
    g = book_grid(obs, st)
    g = g.merge(trade_bins(trs, st), left_on="ts", right_index=True, how="left")
    g = finalize_grid(g, source="chd")
    out = Path("data/grid/chd") / f"{name}.feather"
    out.parent.mkdir(parents=True, exist_ok=True)
    g.to_feather(out, compression="zstd")
    st.update(hours_utc=[f"{h:%Y-%m-%dT%H}" for h in hs], grid_rows=len(g), grid_hours=round(len(g) / 36000, 3),
              first_ts=int(g["ts"].iloc[0]), last_ts=int(g["ts"].iloc[-1]),
              grid_breaks=int((np.diff(g["ts"].to_numpy()) != 100).sum()))
    return out, dict(st)


def features(name: str, cfg_path: str = "config/default.yaml") -> Path:
    from triage.build_features import build_one
    cfg = yaml.safe_load(open(cfg_path, encoding="utf-8"))
    out = Path("data/features/chd") / f"{name}.feather"
    build_one(Path("data/grid/chd") / f"{name}.feather", out, cfg["labels"])
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["download", "grid", "all"])
    ap.add_argument("frm", help="first UTC hour, e.g. 2026-12-04T20")
    ap.add_argument("to", help="last UTC hour (inclusive)")
    ap.add_argument("--name", help="output name for grid/features (default: <frm>_<to>)")
    ap.add_argument("--delete-raw", action="store_true", help="delete the hour files after gridding")
    a = ap.parse_args()
    hs = hours(a.frm, a.to)
    name = a.name or f"{a.frm}_{a.to}"
    if a.cmd in ("download", "all"):
        miss = download(hs)
        if miss:
            print(f"not downloaded: {miss}")
            if a.cmd == "all":
                return 1
    if a.cmd in ("grid", "all"):
        out, st = to_grid(hs, name)
        features(name)
        log = Path("results/chd/grid_log.json")
        log.parent.mkdir(parents=True, exist_ok=True)
        done = json.loads(log.read_text()) if log.exists() else {}
        done[name] = st
        log.write_text(json.dumps(done, indent=1))
        print(f"{name}: {json.dumps(st)}", flush=True)
        if a.delete_raw:
            for h in hs:
                for kind in ("orderbook", "trades"):
                    path_for(h, kind).unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

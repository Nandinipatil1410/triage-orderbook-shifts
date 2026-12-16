"""Restart-safe live recorder: Binance USDS-M futures diff-depth (100 ms) + aggTrades.

Run:   python -m triage.recorder                (until Ctrl+C)
       python -m triage.recorder --minutes 10   (fixed duration, for tests)

Design (see README "Recorder"):
  * Each run is a *session* with its own files; parts rotate every hour (aligned to
    the UTC hour), each part starts with a fresh REST snapshot, so any part can be
    replayed on its own. Stopping/crashing never corrupts earlier parts.
  * Everything Binance sends is written raw; the book is rebuilt offline by replay.
  * Live gap checks: the recorder keeps its own book with the official
    update-ID rules (triage.book). A broken `pu` chain -> `meta gap`, a new
    snapshot is fetched, recording continues. Replay excludes the gap period.
  * Trades: aggTrade ids are consecutive; after a reconnect the missing ids are
    backfilled over REST (channel `tradebf`).
  * gzip sync-flush every few seconds -> a crash loses at most a few seconds.
"""
from __future__ import annotations

import argparse
import asyncio
import gzip
import json
import logging
import math
import os
import platform
import shutil
import signal
import socket
import threading
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

import aiohttp
import websockets
import yaml

from triage.book import GAP, OK, STALE, OrderBook, sequence_id
from triage.paths import asset

log = logging.getLogger("recorder")


def utc_now_str(fmt: str = "%Y%m%dT%H%M%SZ") -> str:
    return datetime.now(timezone.utc).strftime(fmt)


class PartWriter:
    """Writes hourly gzip part files for one session."""

    def __init__(self, out_dir: Path, symbol: str, session_id: str) -> None:
        self.out_dir = out_dir
        self.symbol = symbol
        self.session_id = session_id
        self.seq = -1
        self.fh: gzip.GzipFile | None = None
        self.path: Path | None = None
        self.lines = 0
        self.first_U_in_part: int | None = None

    def open_next(self) -> Path:
        self.close()
        self.seq += 1
        day = utc_now_str("%Y-%m-%d")
        d = self.out_dir / self.symbol / day
        d.mkdir(parents=True, exist_ok=True)
        self.path = d / f"{self.session_id}_p{self.seq:04d}.jsonl.gz"
        self.fh = gzip.open(self.path, "wb", compresslevel=6)
        self.lines = 0
        self.first_U_in_part = None
        return self.path

    def write_raw(self, t_ns: int, channel: str, raw_json: str) -> None:
        self.fh.write(f'{{"t":{t_ns},"c":"{channel}","d":{raw_json}}}\n'.encode())
        self.lines += 1

    def write_obj(self, t_ns: int, channel: str, obj) -> None:
        self.write_raw(t_ns, channel, json.dumps(obj, separators=(",", ":")))

    def meta(self, event: str, **kw) -> None:
        self.write_obj(time.time_ns(), "meta", {"event": event, **kw})

    def flush(self) -> None:
        if self.fh is not None:
            self.fh.flush()  # Z_SYNC_FLUSH: everything so far is decodable

    def close(self) -> None:
        if self.fh is not None:
            self.meta("part_end", part=self.seq, lines=self.lines + 1)
            self.fh.close()
            self.fh = None


class Recorder:
    writes_to_disk = True

    def __init__(self, cfg: dict, duration_s: float | None = None) -> None:
        self.cfg = cfg
        self.symbol = cfg["symbol"]
        self.session_id = utc_now_str()
        self.out_dir = Path(cfg["out_dir"])
        self.writer = PartWriter(self.out_dir, self.symbol, self.session_id)
        self.book = OrderBook()
        self.duration_s = duration_s
        self.started = time.time()
        self.stop = asyncio.Event()
        self.resync_requested = False
        self.last_depth_t = 0.0
        self.valid_depth_at = 0.0
        self._next_family = {}
        self.last_trade_t = 0.0
        self.last_agg_id: int | None = None
        self.stats = dict(depth=0, trade=0, tradebf=0, snaps=0, gaps=0, trade_gaps=0,
                          trade_missing=0, disconnects=0, synced_since=None)
        self.http: aiohttp.ClientSession | None = None

    # ---------------------------------------------------------------- REST
    async def get_json(self, path: str, **params):
        url = self.cfg["rest_base"] + path
        async with self.http.get(url, params=params, timeout=aiohttp.ClientTimeout(total=10)) as r:
            r.raise_for_status()
            return await r.json(content_type=None), await r.text()

    async def clock_offset_ms(self) -> float | None:
        try:
            t0 = time.time()
            js, _ = await self.get_json("/fapi/v1/time")
            t1 = time.time()
            return js["serverTime"] - (t0 + t1) / 2 * 1000
        except Exception as e:  # noqa: BLE001
            log.warning("Binance REST clock check failed (%r). Continuing to the streams.", e)
            return None

    async def fetch_snapshot(self) -> tuple[dict, str]:
        return await self.get_json("/fapi/v1/depth", symbol=self.symbol,
                                   limit=self.cfg["snapshot_limit"])

    @asynccontextmanager
    async def _connect(self, stream: str, max_size: int):
        """Use the system default first. Retry stalled opens on each IP family.

        Keep normal TLS, DNS and proxy settings. A disconnect after a successful
        handshake is a separate condition and should start with the default again.
        """
        families = (socket.AF_UNSPEC, socket.AF_INET, socket.AF_INET6)
        labels = ("automatic", "IPv4", "IPv6")
        index = self._next_family.get(stream, 0)
        options = {"family": families[index]} if index else {}
        opened = False
        try:
            async with websockets.connect(self.cfg[f"{stream}_ws"], open_timeout=10,
                                          max_size=max_size, close_timeout=3, **options) as ws:
                opened = True
                self._next_family[stream] = 0
                yield ws
        except OSError as exc:
            if opened:
                raise
            next_index = (index + 1) % len(families)
            self._next_family[stream] = next_index
            if isinstance(exc, TimeoutError):
                raise TimeoutError(f"{labels[index]} opening handshake timed out after 10 s, "
                                   f"next attempt {labels[next_index]}") from exc
            raise

    # ---------------------------------------------------------------- depth
    async def depth_loop(self) -> None:
        backoff = 1
        while not self.stop.is_set():
            try:
                async with self._connect("depth", 2**24) as ws:
                    log.info("depth connected")
                    self.writer.meta("connect", stream="depth")
                    backoff = 1
                    await self._depth_session(ws)
            except asyncio.CancelledError:
                raise
            except Exception as e:  # noqa: BLE001
                self.stats["disconnects"] += 1
                self.book.invalidate()
                self.stats["synced_since"] = None
                self.writer.meta("disconnect", stream="depth", error=repr(e)[:300])
                log.warning("depth disconnected: %r; retry in %ss", e, backoff)
            if self.stop.is_set():
                break
            await asyncio.sleep(backoff)
            backoff = min(backoff * 2, self.cfg["max_backoff_seconds"])

    async def _depth_session(self, ws) -> None:
        self.book.invalidate()
        buffer: list[dict] = []
        snap_task: asyncio.Task | None = None
        stale = self.cfg["stale_seconds"]
        previous_ts = None
        while not self.stop.is_set():
            raw = await asyncio.wait_for(ws.recv(), timeout=stale)
            t = time.time_ns()
            self.last_depth_t = t / 1e9
            ev = json.loads(raw)
            timestamp = sequence_id(ev["T"])
            if previous_ts is not None and timestamp < previous_ts:
                raise ValueError("out of order depth")
            previous_ts = timestamp
            for field in ("U", "u", "pu"):
                sequence_id(ev[field])
            if self.writer.first_U_in_part is None:
                self.writer.first_U_in_part = ev["U"]
            self.writer.write_raw(t, "depth", raw)
            self.stats["depth"] += 1

            if self.resync_requested:  # new part file: re-seed so the part replays standalone
                self.resync_requested = False
                self.book.invalidate()
                buffer = []
                snap_task = None

            if self.book.synced:
                st = self.book.apply(ev)
                if st == OK:
                    self.valid_depth_at = time.monotonic()
                if st == GAP:
                    self.stats["gaps"] += 1
                    self.stats["synced_since"] = None
                    self.writer.meta("gap", U=ev["U"], u=ev["u"], pu=ev["pu"])
                    log.warning("depth sequence gap (pu=%s) -> resync", ev["pu"])
                    buffer = [ev]
                continue

            # ---- not synced: buffer events until a usable snapshot arrives
            buffer.append(ev)
            if snap_task is None:
                snap_task = asyncio.create_task(self.fetch_snapshot())
            elif snap_task.done():
                try:
                    snap, snap_raw = snap_task.result()
                except Exception as e:  # noqa: BLE001
                    log.warning("snapshot failed: %r", e)
                    self.writer.meta("snapshot_failed", error=repr(e)[:300])
                    snap_task = None
                    await asyncio.sleep(1)
                    continue
                snap_task = None
                self.writer.write_raw(time.time_ns(), "snap", snap_raw)
                self.stats["snaps"] += 1
                self.book.load_snapshot(snap)
                if not self.book.synced:
                    self.writer.meta("invalid_snapshot")
                    continue
                for i, b in enumerate(buffer):
                    was_first = self.book.first_pending
                    st = self.book.apply(b)
                    if st == OK:
                        self.valid_depth_at = time.monotonic()
                    if st == GAP:
                        # was_first: snapshot older than our buffer -> keep buffer, fetch newer.
                        # otherwise a real break inside the buffer -> keep events from the break.
                        if not was_first:
                            buffer = buffer[i:]
                        break
                if self.book.synced:
                    buffer = []
                    self.stats["synced_since"] = time.time()
                    self.writer.meta("synced", snapshot_id=snap["lastUpdateId"],
                                     last_u=self.book.last_u)
                    best = self.book.best()
                    log.info("book synced (snapshot %s, best %s)", snap["lastUpdateId"], best)
                else:
                    self.writer.meta("resync_retry", snapshot_id=snap["lastUpdateId"])

    # ---------------------------------------------------------------- trades
    async def trade_loop(self) -> None:
        backoff = 1
        while not self.stop.is_set():
            try:
                async with self._connect("trade", 2**22) as ws:
                    log.info("trades connected")
                    self.writer.meta("connect", stream="trade")
                    backoff = 1
                    while not self.stop.is_set():
                        # trades can be quiet for a few seconds; be lenient
                        raw = await asyncio.wait_for(ws.recv(), timeout=self.cfg["stale_seconds"] * 6)
                        t = time.time_ns()
                        self.last_trade_t = t / 1e9
                        ev = json.loads(raw)
                        a = ev["a"]
                        if self.last_agg_id is not None:
                            if a <= self.last_agg_id:
                                continue  # duplicate after reconnect
                            if a > self.last_agg_id + 1:
                                lo, hi = self.last_agg_id + 1, a - 1
                                self.stats["trade_gaps"] += 1
                                self.writer.meta("trade_gap", first_missing=lo, last_missing=hi)
                                asyncio.create_task(self.backfill_trades(lo, hi))
                        self.writer.write_raw(t, "trade", raw)
                        self.stats["trade"] += 1
                        self.last_agg_id = a
            except asyncio.CancelledError:
                raise
            except Exception as e:  # noqa: BLE001
                self.stats["disconnects"] += 1
                self.writer.meta("disconnect", stream="trade", error=repr(e)[:300])
                log.warning("trades disconnected: %r; retry in %ss", e, backoff)
            if self.stop.is_set():
                break
            await asyncio.sleep(backoff)
            backoff = min(backoff * 2, self.cfg["max_backoff_seconds"])

    async def backfill_trades(self, lo: int, hi: int) -> None:
        """Fetch missing aggTrade ids [lo, hi] over REST."""
        n_needed = hi - lo + 1
        if n_needed > self.cfg["trade_backfill_max"]:
            self.writer.meta("trade_backfill_skipped", first_missing=lo, last_missing=hi)
            self.stats["trade_missing"] += n_needed
            return
        got, frm = 0, lo
        try:
            while frm <= hi:
                rows, _ = await self.get_json("/fapi/v1/aggTrades", symbol=self.symbol,
                                              fromId=frm, limit=1000)
                if not rows:
                    break
                t = time.time_ns()
                for r in rows:
                    if r["a"] > hi:
                        break
                    self.writer.write_obj(t, "tradebf", r)
                    got += 1
                frm = rows[-1]["a"] + 1
                await asyncio.sleep(0.6)  # aggTrades weight 20; limit 2400/min -> <= 100 calls/min
        except Exception as e:  # noqa: BLE001
            log.warning("trade backfill failed: %r", e)
        self.stats["tradebf"] += got
        self.stats["trade_missing"] += n_needed - got
        self.writer.meta("trade_backfill", first=lo, last=hi, got=got)
        log.info("backfilled %d/%d trades", got, n_needed)

    # ---------------------------------------------------------------- housekeeping
    def next_rotation(self) -> float:
        step = self.cfg["rotate_minutes"] * 60
        return math.floor(time.time() / step) * step + step

    async def housekeeping(self) -> None:
        rot_at = self.next_rotation()
        last_flush = last_status = time.time()
        while not self.stop.is_set():
            await asyncio.sleep(0.5)
            now = time.time()
            if self.duration_s is not None and now - self.started >= self.duration_s:
                log.info("duration reached, stopping")
                self.stop.set()
                break
            if now >= rot_at:
                rot_at = self.next_rotation()
                p = self.writer.open_next()
                off = await self.clock_offset_ms()
                self.writer.meta("part_start", part=self.writer.seq, clock_offset_ms=off)
                self.resync_requested = True
                log.info("rotated to %s", p.name)
            if now - last_flush >= self.cfg["flush_seconds"]:
                self.writer.flush()
                last_flush = now
            if now - last_status >= self.cfg["status_every_seconds"]:
                last_status = now
                if not self.writes_to_disk:
                    continue
                self.write_status(now)
                free_gb = shutil.disk_usage(self.out_dir).free / 1e9
                if free_gb < self.cfg["min_free_gb"]:
                    log.error("disk free %.2f GB below limit -> stopping", free_gb)
                    self.writer.meta("stop_low_disk", free_gb=free_gb)
                    self.stop.set()

    def write_status(self, now: float) -> None:
        s = self.stats
        status = dict(
            session_id=self.session_id, pid=os.getpid(),
            updated_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            running_minutes=round((now - self.started) / 60, 1),
            current_file=str(self.writer.path),
            book_synced=self.book.synced,
            depth_msg_age_s=round(now - self.last_depth_t, 1) if self.last_depth_t else None,
            trade_msg_age_s=round(now - self.last_trade_t, 1) if self.last_trade_t else None,
            disk_free_gb=round(shutil.disk_usage(self.out_dir).free / 1e9, 2),
            **{k: v for k, v in s.items() if k != "synced_since"},
        )
        best = self.book.best() if self.book.synced else None
        if best:
            status["best_bid"], status["best_ask"] = best
        tmp = self.out_dir / "status.json.tmp"
        tmp.write_text(json.dumps(status, indent=1))
        os.replace(tmp, self.out_dir / "status.json")
        log.info("depth=%d trades=%d gaps=%d disconnects=%d synced=%s age=%ss file=%s",
                 s["depth"], s["trade"], s["gaps"], s["disconnects"], self.book.synced,
                 status["depth_msg_age_s"], self.writer.path.name)

    # ---------------------------------------------------------------- main
    async def run(self) -> None:
        if self.writes_to_disk:
            self.out_dir.mkdir(parents=True, exist_ok=True)
        if os.name != "nt" and threading.current_thread() is threading.main_thread() and hasattr(signal, "SIGTERM"):
            # systemd stop / VM shutdown -> close the file cleanly instead of being killed
            loop = asyncio.get_running_loop()
            loop.add_signal_handler(signal.SIGTERM, self.stop.set)
        async with aiohttp.ClientSession() as http:
            self.http = http
            self.writer.open_next()
            off = await self.clock_offset_ms()
            self.writer.meta("session_start", session_id=self.session_id, part=0,
                             host=socket.gethostname(), platform=platform.platform(),
                             clock_offset_ms=off, config=self.cfg)
            log.info("session %s -> %s (clock offset vs Binance: %s ms)",
                     self.session_id, self.writer.path, None if off is None else round(off, 1))
            tasks = [asyncio.create_task(c) for c in
                     (self.depth_loop(), self.trade_loop(), self.housekeeping())]
            try:
                await self.stop.wait()
            finally:
                for tk in tasks:
                    tk.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
                self.write_status(time.time())
                self.writer.meta("session_end", stats={k: v for k, v in self.stats.items()
                                                       if k != "synced_since"})
                self.writer.close()
                log.info("session %s closed cleanly", self.session_id)


def load_config(path: str) -> dict:
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", default=str(asset("config/default.yaml")))
    ap.add_argument("--minutes", type=float, default=None, help="stop after N minutes")
    args = ap.parse_args()
    cfg = load_config(args.config)["recorder"]
    Path(cfg["out_dir"], "logs").mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.StreamHandler(),
                  logging.FileHandler(Path(cfg["out_dir"], "logs", f"{utc_now_str()}.log"),
                                      encoding="utf-8")])
    rec = Recorder(cfg, duration_s=None if args.minutes is None else args.minutes * 60)
    try:
        asyncio.run(rec.run())
    except KeyboardInterrupt:
        pass  # run()'s finally already closed the file


if __name__ == "__main__":
    main()

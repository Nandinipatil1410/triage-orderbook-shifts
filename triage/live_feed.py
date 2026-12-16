"""Live Binance messages for the live engine, with nothing written to disk.

Public market data only (no account, no keys). It reuses the recorder's own connection code, so
sequence checks, snapshots, reconnects and trade backfill behave exactly as in our recordings. The
only change is where the messages go: into a queue here, into .jsonl.gz files there.
"""
from __future__ import annotations

import asyncio
import json
import queue
import threading
import time
from pathlib import Path
from typing import Iterator

from triage.recorder import Recorder


class FeedError(RuntimeError):
    """No usable live data within the allowed time."""


class _QueueWriter:
    """Takes the place of recorder.PartWriter; same methods, no files."""

    def __init__(self, q: queue.Queue, stop: asyncio.Event) -> None:
        self.q = q
        self.stop = stop
        self.overflow = False
        self.last_error = ""
        self.last_trade_at = 0.0
        self.first_U_in_part: int | None = None
        self.lines, self.seq, self.path = 0, 0, Path("live")

    def write_raw(self, t_ns: int, channel: str, raw_json: str) -> None:
        try:
            self.q.put_nowait((time.monotonic(), channel, raw_json))
        except queue.Full:
            self.overflow = True
            self.stop.set()
            return
        self.lines += 1
        if channel == "trade":
            self.last_trade_at = time.monotonic()

    def write_obj(self, t_ns: int, channel: str, obj) -> None:
        self.write_raw(t_ns, channel, json.dumps(obj, separators=(",", ":")))

    def meta(self, event: str, **kw) -> None:
        if event in ("disconnect", "snapshot_failed", "invalid_snapshot"):
            stream = kw.get("stream", "REST snapshot")
            self.last_error = f"{stream}: {kw.get('error', event)}"
            if stream == "trade":
                self.last_trade_at = 0.0
        self.write_obj(time.time_ns(), "meta", {"event": event, **kw})

    def open_next(self) -> Path:
        return self.path

    def flush(self) -> None:
        pass

    def close(self) -> None:
        pass


class _Feed(Recorder):
    writes_to_disk = False

    def __init__(self, cfg: dict, q: queue.Queue) -> None:
        super().__init__(cfg)
        self.writer = _QueueWriter(q, self.stop)

    async def clock_offset_ms(self) -> None:
        # Only the disk recorder uses this metadata. A slow time endpoint
        # should not delay either WebSocket or the actual book snapshot.
        return None

    def next_rotation(self) -> float:
        return float("inf")        # no hourly files, so no hourly resync

    def write_status(self, now: float) -> None:
        pass                       # never touch the real recorder's status file


class LiveFeed:
    """Runs the connections in a background thread. Iterate over `records()`."""

    def __init__(self, recorder_cfg: dict) -> None:
        self.cfg = recorder_cfg
        self.q: queue.Queue = queue.Queue(maxsize=50_000)
        self._closing = threading.Event()
        self.queue_delay_s = 0.0
        self.max_delay_s = 0.0
        self._task: asyncio.Task | None = None
        self.error: str | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._feed: _Feed | None = None
        self._thread = threading.Thread(target=self._run, name="binance-feed", daemon=True)

    def _run(self) -> None:
        async def go() -> None:
            self._loop = asyncio.get_running_loop()
            self._task = asyncio.current_task()
            self._feed = _Feed(self.cfg, self.q)
            if not self._closing.is_set():
                await self._feed.run()
                if self._feed.writer.overflow:
                    self.error = "live message queue full, stream discontinued"
        try:
            asyncio.run(go())
        except asyncio.CancelledError:
            pass  # explicit stop while connection setup is pending
        except Exception as e:  # noqa: BLE001
            self.error = repr(e)

    def start(self) -> "LiveFeed":
        self._thread.start()
        return self

    def stop(self) -> None:
        self._closing.set()
        if self._thread.is_alive():
            if self._loop is not None and self._feed is not None:
                try:
                    self._loop.call_soon_threadsafe(self._feed.stop.set)
                    if self._task is not None:
                        self._loop.call_soon_threadsafe(self._task.cancel)
                except RuntimeError:
                    pass  # event loop finished concurrently
            self._thread.join(timeout=5)

    def wait_until_synced(self, timeout_s: float = 60.0) -> None:
        """Require a synchronized, fresh book and a recent live trade."""
        end = time.monotonic() + timeout_s
        timeout_reason = "waiting for the feed thread"
        while time.monotonic() < end:
            if not self._thread.is_alive():
                raise FeedError(self.error or "feed stopped during startup")
            feed = self._feed
            if feed is not None:
                now = time.monotonic()
                stale = self.cfg["stale_seconds"]
                if feed.stats["depth"] <= 5:
                    timeout_reason = "waiting for Binance depth messages"
                elif not feed.book.synced or not feed.valid_depth_at or now - feed.valid_depth_at >= stale:
                    timeout_reason = "waiting for a REST snapshot synchronized with fresh depth"
                elif not feed.writer.last_trade_at or now - feed.writer.last_trade_at >= stale * 6:
                    timeout_reason = "book synchronized, waiting for Binance trades"
                else:
                    return
            time.sleep(0.1)
        detail = self._feed.writer.last_error if self._feed is not None else ""
        reason = f"{timeout_reason} after {timeout_s:g} s"
        if detail:
            reason += f". Last connection error: {detail}"
        raise FeedError(self.error or reason)

    def records(self, silence_s: float = 60.0) -> Iterator[tuple[str, str]]:
        """Only a synchronized depth update refreshes the deadline, never reconnect metadata."""
        started = time.monotonic()
        while not self._closing.is_set():
            if not self._thread.is_alive():
                raise FeedError(self.error or "feed thread stopped")
            last = self._feed.valid_depth_at if self._feed is not None else 0
            remaining = silence_s - (time.monotonic() - (last or started))
            if remaining <= 0:
                raise FeedError(f"no synchronized depth for {silence_s:g} s")
            try:
                queued, channel, payload = self.q.get(timeout=min(remaining, 0.2))
            except queue.Empty:
                continue
            self.queue_delay_s = time.monotonic() - queued
            self.max_delay_s = max(self.max_delay_s, self.queue_delay_s)
            if self.queue_delay_s >= silence_s:
                raise FeedError(f"queued data is {self.queue_delay_s:.1f} s old")
            yield channel, payload

    @property
    def backlog(self) -> int:
        return self.q.qsize()

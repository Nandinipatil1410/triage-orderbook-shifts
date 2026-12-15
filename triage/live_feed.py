"""Live Binance messages for the live engine, with nothing written to disk.

Public market data only (no account, no keys). It reuses the recorder's own connection code, so
sequence checks, snapshots, reconnects and trade backfill behave exactly as in our recordings. The
only change is where the messages go: into a queue here, into .jsonl.gz files there.
"""
from __future__ import annotations

import asyncio
import json
import logging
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

    def __init__(self, q: queue.Queue) -> None:
        self.q = q
        self.first_U_in_part: int | None = None
        self.lines, self.seq, self.path = 0, 0, Path("live")

    def write_raw(self, t_ns: int, channel: str, raw_json: str) -> None:
        self.q.put((channel, raw_json))
        self.lines += 1

    def write_obj(self, t_ns: int, channel: str, obj) -> None:
        self.write_raw(t_ns, channel, json.dumps(obj, separators=(",", ":")))

    def meta(self, event: str, **kw) -> None:
        self.write_obj(time.time_ns(), "meta", {"event": event, **kw})

    def open_next(self) -> Path:
        return self.path

    def flush(self) -> None:
        pass

    def close(self) -> None:
        pass


class _Feed(Recorder):
    def __init__(self, cfg: dict, q: queue.Queue) -> None:
        super().__init__(cfg)
        self.writer = _QueueWriter(q)

    def next_rotation(self) -> float:
        return float("inf")        # no hourly files, so no hourly resync

    def write_status(self, now: float) -> None:
        pass                       # never touch the real recorder's status file


class LiveFeed:
    """Runs the connections in a background thread. Iterate over `records()`."""

    def __init__(self, recorder_cfg: dict) -> None:
        self.cfg = recorder_cfg
        self.q: queue.Queue = queue.Queue()
        self.error: str | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._feed: _Feed | None = None
        self._thread = threading.Thread(target=self._run, name="binance-feed", daemon=True)

    def _run(self) -> None:
        async def go() -> None:
            self._loop = asyncio.get_running_loop()
            self._feed = _Feed(self.cfg, self.q)
            await self._feed.run()
        try:
            asyncio.run(go())
        except Exception as e:  # noqa: BLE001
            self.error = repr(e)

    def start(self) -> "LiveFeed":
        logging.getLogger("recorder").setLevel(logging.CRITICAL)   # reconnects show as a gap in the demo
        self._thread.start()
        return self

    def stop(self) -> None:
        if self._loop is not None and self._feed is not None and self._thread.is_alive():
            self._loop.call_soon_threadsafe(self._feed.stop.set)
            self._thread.join(timeout=5)

    def wait_until_synced(self, timeout_s: float = 60.0) -> None:
        """Raise FeedError unless a snapshot and a depth stream arrive in time."""
        end = time.time() + timeout_s
        while time.time() < end:
            if self._feed is not None and self._feed.book.synced and self._feed.stats["depth"] > 5:
                return
            if not self._thread.is_alive():
                break
            time.sleep(0.1)
        raise FeedError(self.error or f"no synced order book after {timeout_s:.0f} s")

    def records(self, silence_s: float = 60.0) -> Iterator[tuple[str, str]]:
        """(channel, raw payload) as they arrive. Ends after `silence_s` without any message."""
        while True:
            try:
                yield self.q.get(timeout=silence_s)
            except queue.Empty:
                return

    @property
    def backlog(self) -> int:
        return self.q.qsize()

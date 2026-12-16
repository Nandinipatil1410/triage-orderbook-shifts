"""The live engine: raw exchange messages in, TRIAGE forecasts and decisions out.

Two parts:

  LiveGrid     turns raw depth / trade messages into 100 ms ticks with the same rules as the offline
               pipeline (triage.replay + triage.grid): the tick at `ts` holds the book after every
               update with exchange time <= ts. A tick closes when the first later message arrives.
  LiveSession  feeds those ticks to `triage.stream.simulate`, the same function that produced the
               evaluation results. It computes the 20 streaming features, makes each forecast with
               the hot path (`FixedShareBank.predict_one`) the moment the tick closes, and labels a
               tick only once its 1-second outcome has been seen.

So a live run uses the evaluated checks, diagnosis, fixes and gate unchanged. The label of a row
that has not matured yet holds an impossible class number, so any look-ahead would crash the run.

One known difference from the offline grid: a trade can arrive after its own tick has closed. The
live engine counts it in the next open tick (if it is at most 1 s late); the offline pipeline places
it by exchange time. Book and price features are identical either way.
"""
from __future__ import annotations

import gc
import json
import math
import time
from typing import Callable, Iterable, Iterator

import numpy as np

from triage.book import GAP, OK, OrderBook, sequence_id
from triage.raw_io import iter_raw
from triage.stream import H, RPS
from triage.stream_features import StreamingFeatures

STALE_MS = 1000          # no book update for this long -> no tick (same as triage.replay)
LATE_TICKS = 10          # a trade up to 1 s late is counted in the next open tick
LEVELS = 10
VOL_5M = 18              # index of vol_5m in FEATURES, the last feature to warm up
WARMUP_TICKS = 3000      # 5 minutes
UNKNOWN = 99             # label of a row whose outcome is not known yet

_pc = time.perf_counter


def quiet_gc() -> None:
    """Keep Python's garbage collector out of the hot path. Objects are still freed as usual the
    moment nothing uses them; only the search for reference cycles moves to `LiveSession.end_second`,
    where no forecast is waiting. Undo with `gc.enable()`."""
    gc.collect()
    gc.freeze()
    gc.disable()


class LiveGrid:
    """Raw messages -> 100 ms book ticks. Iterate over `ticks(records)`.

    Each tick is (ts, bid_px, bid_qty, ask_px, ask_qty, buy_qty, sell_qty). The generator pauses at
    every tick, so whatever the caller does with a tick happens before the next message is applied.
    """

    def __init__(self, book: OrderBook | None = None) -> None:
        self.book = book if book is not None else OrderBook(hot_bps=5.0, prune_bps=200.0)
        self.trades: dict[int, list[float]] = {}
        self.next_k: int | None = None
        self.last_T: int | None = None
        self.t_message: list[float] = []   # work per depth message, seconds: parse + book + its ticks
        self.t_book: list[float] = []      # parse + book update only
        self.extra = 0.0                   # time the caller spent on ticks of the current message
        self.n = dict(depth=0, trades=0, late_trades=0, dropped_trades=0, gaps=0, syncs=0, invalid_ticks=0)

    def _trade(self, d: dict) -> None:
        self.n["trades"] += 1
        qty = float(d["q"])
        if not (math.isfinite(qty) and qty > 0 and isinstance(d["m"], bool)) or isinstance(d["q"], bool):
            raise ValueError("invalid trade")
        k = -(-sequence_id(d["T"]) // 100)
        if self.next_k is not None and k < self.next_k:   # its own tick has already closed
            if self.next_k - k > LATE_TICKS:
                self.n["dropped_trades"] += 1              # e.g. trades fetched again after a reconnect
                return
            self.n["late_trades"] += 1
            k = self.next_k
        slot = self.trades.get(k)
        if slot is None:
            slot = self.trades[k] = [0.0, 0.0]
        side = 1 if d["m"] else 0
        if not math.isfinite(slot[side] + qty):
            raise ValueError("trade volume overflow")
        slot[side] += qty          # m = buyer is maker, so the taker sold

    def _close(self, k: int):
        """Tick k, or None when the book is not usable at that moment."""
        buy, sell = self.trades.pop(k, (0.0, 0.0))
        if self.book.synced and self.last_T is not None and k * 100 - self.last_T <= STALE_MS:
            top = self.book.top_split(LEVELS)
            if top is not None and top[0][0] < top[2][0]:  # drop crossed / locked books
                return (k * 100, *top, buy, sell)
        self.n["invalid_ticks"] += 1
        return None

    def ticks(self, records: Iterable[tuple[str, str | dict]]) -> Iterator[tuple]:
        """`records` yields (channel, payload); a payload is raw JSON text or a parsed dict."""
        book, buffer = self.book, []
        for c, raw in records:
            t0 = _pc()
            try:
                d = json.loads(raw) if isinstance(raw, (str, bytes)) else raw
                if not isinstance(d, dict):
                    raise ValueError("invalid record")
                if c in ("trade", "tradebf"):
                    self._trade(d)
                    continue
                if c == "depth":
                    T = sequence_id(d["T"])
                    for field in ("U", "u", "pu"):
                        sequence_id(d[field])
                    if self.last_T is not None and T < self.last_T:
                        raise ValueError("out of order depth")
            except (ValueError, KeyError, TypeError, OverflowError):
                if c in ("trade", "tradebf"):
                    self.n["dropped_trades"] += 1
                elif c in ("depth", "snap", "meta"):
                    book.invalidate()
                    buffer, self.last_T = [], None
                    self.n["gaps"] += 1
                continue
            if c == "depth":
                self.extra = 0.0
                k = -(-T // 100)
                if self.next_k is None:
                    self.next_k = k
                t_ticks = 0.0
                if k > self.next_k:
                    if k - self.next_k > 600:               # over a minute without depth
                        self.next_k = k
                        self.trades = {q: v for q, v in self.trades.items() if q >= k}
                    t1 = _pc()
                    own = 0.0                               # time inside `yield` is the caller's
                    while self.next_k < k:
                        tick = self._close(self.next_k)
                        self.next_k += 1
                        if tick is not None:
                            ty = _pc()
                            yield tick
                            own += _pc() - ty
                    t_ticks = _pc() - t1
                    t0 += own                               # take it out; `extra` adds the timed part back
                    t_ticks -= own
                was_synced = book.synced
                if was_synced:
                    st = book.apply(d)
                    if st == GAP:
                        self.n["gaps"] += 1
                        buffer = [d]
                    elif st == OK:
                        self.last_T = T
                else:
                    buffer.append(d)
                total = _pc() - t0
                self.n["depth"] += 1
                if was_synced:
                    self.t_message.append(total + self.extra)
                    self.t_book.append(total - t_ticks)
            elif c == "snap":
                if book.synced:
                    continue
                book.load_snapshot(d)
                if not book.synced:
                    continue
                self.last_T = None
                for i, b in enumerate(buffer):
                    was_first = book.first_pending
                    state = book.apply(b)
                    if state == OK:
                        self.last_T = sequence_id(b["T"])
                    if state == GAP:
                        if not was_first:
                            buffer = buffer[i:]
                        break
                if book.synced:
                    buffer = []
                    self.n["syncs"] += 1
            elif c == "meta":
                if d.get("event") == "disconnect" and d.get("stream") == "depth":
                    book.invalidate()
                    self.last_T = None
                    buffer = []


class RawSource:
    """A raw message stream plus the book and feature state that lives as long as the stream."""

    def __init__(self, records: Iterable[tuple[str, str | dict]], book: OrderBook | None = None) -> None:
        self.grid = LiveGrid(book)
        self.features = StreamingFeatures()
        self.ticks = self.grid.ticks(records)


class LiveSession:
    """`hooks` object for `triage.stream.simulate`: one unbroken stretch of a raw stream.

    After `simulate` returns, `ended` says why: "end" (stream over), "gap" (the stream broke, the
    5-minute windows must refill), "stopped" (the view asked to stop) or "full" (buffers used up).
    """

    def __init__(self, source: RawSource, label_k: float, max_seconds: int = 4 * 3600,
                 view=None, flip_from_ms: int | None = None,
                 on_warmup: Callable[[int, int, float], None] | None = None) -> None:
        n = max_seconds * RPS
        self.src, self.label_k, self.view = source, label_k, view
        self.flip_from_ms, self.on_warmup = flip_from_ms, on_warmup
        self.X = np.zeros((n, 20), np.float64)
        self.y = np.full(n, UNKNOWN, np.int64)
        self.ts = np.zeros(n, np.int64)
        self.mid = np.zeros(n)
        self.P_live = np.zeros((n, 3))
        self._lmid = np.zeros(n)
        self.t_tick: list[float] = []      # features + forecast per tick, seconds
        self.slow_samples = []
        self.slow_s = 0.0                  # time the last slow-path pass took
        self._t_slow0 = 0.0
        self.rows = 0
        self.seconds = 0
        self.warm_ticks = 0
        self.first_message = 0             # grid.t_message index of the first message after warm-up
        self.ended = "full"

    # -------------------------------------------------------------- hooks
    def begin_second(self, s: int, bank, champ) -> bool:
        end = (s + 1) * RPS
        grid, sf = self.src.grid, self.src.features
        while self.rows < end:
            tick = next(self.src.ticks, None)
            if tick is None:
                self.ended = "end"
                return False
            t0 = _pc()
            ts, bp, bq, ap, aq, buy, sell = tick
            x = sf.update_into(ts, bp, bq, ap, aq, buy, sell)
            vol = float(x[0, VOL_5M])
            if vol != vol:                 # the 5-minute windows are not full yet
                if self.rows:
                    self.ended = "gap"
                    return False
                self.warm_ticks += 1
                if self.on_warmup is not None and self.warm_ticks % RPS == 0:
                    self.on_warmup(self.warm_ticks, ts, 0.5 * (bp[0] + ap[0]))
                continue
            P = bank.predict_one(x)
            dt = _pc() - t0
            if not self.rows:
                self.first_message = len(grid.t_message)
            grid.extra += dt
            self.t_tick.append(dt)
            self._store(ts, 0.5 * (bp[0] + ap[0]), x, P)
        self._t_slow0 = _pc()
        return True

    def end_second(self, s: int, log, bank, champ) -> None:
        self.slow_s = _pc() - self._t_slow0
        self.slow_samples.append(self.slow_s)
        self.seconds = s + 1
        if s % 10 == 0 and not gc.isenabled():
            gc.collect(1)
        if self.view is not None:
            self.view.second(s, self, log, bank, champ)

    # -------------------------------------------------------------- rows
    def _store(self, ts: int, mid: float, x: np.ndarray, P: np.ndarray) -> None:
        r = self.rows
        self.X[r] = x[0]
        self.ts[r], self.mid[r], self.P_live[r] = ts, mid, P[0]
        self._lmid[r] = math.log(mid)
        q = r - H
        if q >= 0:                         # the 1-second outcome of row q is known now
            fwd = (self._lmid[r] - self._lmid[q]) * 1e4
            band = max(self.label_k * self.X[q, VOL_5M], 0.0)
            lab = 2 if fwd > band else (0 if fwd < -band else 1)
            if self.flip_from_ms is not None and self.ts[q] >= self.flip_from_ms:
                lab = 2 - lab              # concept flip: up and down swap meaning
            self.y[q] = lab
        self.rows = r + 1


class StorySession:
    """`hooks` object that replays evaluated 100 ms rows (no raw messages) up to `stop_s`."""

    def __init__(self, story: dict, stop_s: int, view=None) -> None:
        self.X, self.y, self.ts, self.mid = story["X"], story["y"], story["ts"], story["mid"]
        self.stop_s, self.view = stop_s, view
        self.t_tick: list[float] = []
        self.slow_s = self._t0 = 0.0
        self.seconds = 0
        self.ended = "end"

    def begin_second(self, s: int, bank, champ) -> bool:
        self._t0 = _pc()
        return s < self.stop_s

    def end_second(self, s: int, log, bank, champ) -> None:
        self.slow_s = _pc() - self._t0
        self.seconds = s + 1
        if self.view is not None:
            self.view.second(s, self, log, bank, champ)


def recorded(parts: list, start_ms: int = 0, stop_ms: int | None = None) -> Iterator[tuple[str, str]]:
    """(channel, raw payload) from our own recordings, received between `start_ms` and `stop_ms`.
    Pick a `start_ms` just before a snapshot (every hourly part begins with one)."""
    for p in parts:
        for t_ns, c, raw in iter_raw(p):
            t = t_ns // 1_000_000
            if t < start_ms:
                continue
            if stop_ms is not None and t > stop_ms:
                return
            yield c, raw


def percentiles_ms(seconds: Iterable[float]) -> dict:
    a = np.asarray(list(seconds), dtype=np.float64) * 1e3
    if not len(a):
        return dict(n=0)
    return dict(p50_ms=round(float(np.percentile(a, 50)), 4), p95_ms=round(float(np.percentile(a, 95)), 4),
                p99_ms=round(float(np.percentile(a, 99)), 4), p999_ms=round(float(np.percentile(a, 99.9)), 4),
                max_ms=round(float(a.max()), 4), n=int(len(a)))

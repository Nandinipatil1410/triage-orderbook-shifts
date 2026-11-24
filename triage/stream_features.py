"""Streaming (one row at a time) version of triage.features.compute_features, for the live fast path.

Every 100 ms tick: push the top-10 book and the taker buy/sell volume of the last 100 ms; get the
20 features for that tick in O(1) (running sums over ring buffers, no look-back scans).
Gives the same numbers as the batch version (checked in tests/test_stream_features.py).
A tick whose ts is not exactly the previous ts + 100 ms starts a new segment (all windows reset),
exactly like triage.grid.segments.
"""
from __future__ import annotations

import math

from triage.features import FEATURES

NAN = float("nan")


class RollSum:
    """Sum of the last n pushed values (NaN pushed as 0); NaN until n values pushed in this segment."""
    __slots__ = ("n", "buf", "i", "count", "s", "nz")

    def __init__(self, n: int):
        self.n = n
        self.buf = [0.0] * n
        self.reset()

    def reset(self) -> None:
        self.buf[:] = [0.0] * self.n
        self.i = 0
        self.count = 0
        self.s = 0.0
        self.nz = 0  # non-zero values in the window

    def push(self, x: float) -> float:
        if x != x:  # NaN
            x = 0.0
        old = self.buf[self.i]
        self.nz += int(x != 0.0) - int(old != 0.0)
        self.s += x - old
        self.buf[self.i] = x
        self.i = (self.i + 1) % self.n
        if self.nz == 0:  # all zeros: exactly 0 (no float leftovers, e.g. no trades in the window)
            self.s = 0.0
        elif self.i == 0:  # once per window: exact re-sum, so float leftovers never build up
            self.s = math.fsum(self.buf)
        self.count += 1
        return self.s if self.count >= self.n else NAN


class Lag:
    """Value pushed n ticks ago (NaN until n+1 values pushed in this segment)."""
    __slots__ = ("n", "buf", "i", "count")

    def __init__(self, n: int):
        self.n = n
        self.buf = [NAN] * (n + 1)
        self.reset()

    def reset(self) -> None:
        self.buf[:] = [NAN] * (self.n + 1)
        self.i = 0
        self.count = 0

    def push(self, x: float) -> float:
        self.buf[self.i] = x
        self.i = (self.i + 1) % (self.n + 1)
        self.count += 1
        return self.buf[self.i] if self.count > self.n else NAN


class StreamingFeatures:
    def __init__(self):
        self.l1 = RollSum(300)
        self.ofi = {n: RollSum(n) for n in (10, 50, 300)}
        self.buy = {n: RollSum(n) for n in (10, 50, 300)}
        self.sell = {n: RollSum(n) for n in (10, 50, 300)}
        self.tvol5 = RollSum(50)
        self.lmid_lag = {n: Lag(n) for n in (1, 10, 50, 300)}
        self.r1s = {n: RollSum(n) for n in (300, 3000)}
        self.r1q = {n: RollSum(n) for n in (300, 3000)}
        self.upd = RollSum(50)
        self.prev = None  # previous tick's (b0, qb, a0, qa, book tuple)
        self.last_ts = None
        self.pos = -1

    def _reset(self) -> None:
        for d in (self.ofi, self.buy, self.sell, self.lmid_lag, self.r1s, self.r1q):
            for r in d.values():
                r.reset()
        for r in (self.l1, self.tvol5, self.upd):
            r.reset()
        self.prev = None
        self.pos = -1

    def update(self, ts: int, bp, bq, ap, aq, buy_qty: float, sell_qty: float) -> list[float]:
        """bp/bq: 10 bid prices/qtys best first; ap/aq: 10 ask prices/qtys best first."""
        if self.last_ts is None or ts - self.last_ts != 100:
            self._reset()
        self.last_ts = ts
        self.pos += 1
        b0, a0, qb, qa = bp[0], ap[0], bq[0], aq[0]
        mid = (b0 + a0) / 2
        lmid = math.log(mid)
        db5, da5 = sum(bq[:5]), sum(aq[:5])
        db10, da10 = sum(bq), sum(aq)
        f = {
            "spread_bps": (a0 - b0) / mid * 1e4,
            "qi1": (qb - qa) / (qb + qa),
            "depth_imb5": (db5 - da5) / (db5 + da5),
            "depth_imb10": (db10 - da10) / (db10 + da10),
            "log_depth_bid10": math.log(db10),
            "log_depth_ask10": math.log(da10),
            "micro_dev_bps": ((a0 * qb + b0 * qa) / (qb + qa) - mid) / mid * 1e4,
        }
        book = (*bp, *bq, *ap, *aq)
        if self.prev is None:
            e = NAN
            changed = NAN
        else:
            pb, pq_b, pa, pq_a, pbook = self.prev
            e = ((b0 >= pb) * qb - (b0 <= pb) * pq_b - (a0 <= pa) * qa + (a0 >= pa) * pq_a)
            changed = float(sum(x != y for x, y in zip(book, pbook)))
        self.prev = (b0, qb, a0, qa, book)

        l1d = self.l1.push((qb + qa) / 2) / 300
        for n in (10, 50, 300):
            f[f"ofi_{n // 10}s"] = self.ofi[n].push(e) / l1d
            sb, ss = self.buy[n].push(buy_qty), self.sell[n].push(sell_qty)
            tot = sb + ss
            f[f"tflow_{n // 10}s"] = NAN if tot != tot else ((sb - ss) / tot if tot > 0 else 0.0)
        f["log_tvol_5s"] = math.log1p(self.tvol5.push(buy_qty + sell_qty))

        lags = {n: self.lmid_lag[n].push(lmid) for n in (1, 10, 50, 300)}
        r1 = (lmid - lags[1]) * 1e4
        for n in (10, 50, 300):
            f[f"ret_{n // 10}s"] = (lmid - lags[n]) * 1e4
        for name, n in (("vol_30s", 300), ("vol_5m", 3000)):
            s1, s2 = self.r1s[n].push(r1), self.r1q[n].push(r1 * r1)
            if self.pos < n:
                f[name] = NAN
            else:
                f[name] = math.sqrt(max(s2 / n - (s1 / n) ** 2, 0.0) * 10)
        f["upd_rate_5s"] = self.upd.push(changed) / 50
        return [f[k] for k in FEATURES]

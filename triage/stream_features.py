"""Streaming (one row at a time) version of triage.features.compute_features, for the live fast path.

Every 100 ms tick: push the top-10 book and the taker buy/sell volume of the last 100 ms; get the
20 features for that tick in O(1) (running sums over ring buffers, no look-back scans).
Gives the same numbers as the batch version (checked in tests/test_stream_features.py).
A tick whose ts is not exactly the previous ts + 100 ms starts a new segment (all windows reset),
exactly like triage.grid.segments.
"""
from __future__ import annotations

import math

import numpy as np

from triage.features import FEATURES

NAN = float("nan")
assert len(FEATURES) == 20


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
        self.nz += (1 if x != 0.0 else 0) - (1 if old != 0.0 else 0)
        self.s += x - old
        self.buf[self.i] = x
        i = self.i + 1
        if i == self.n:
            i = 0
            if self.nz == 0:
                self.s = 0.0
            else:
                self.s = math.fsum(self.buf)
        elif self.nz == 0:
            self.s = 0.0
        self.i = i
        self.count += 1
        return self.s if self.count >= self.n else NAN


class Lag:
    """Value pushed n ticks ago (NaN until n+1 values pushed in this segment)."""
    __slots__ = ("n", "cap", "buf", "i", "count")

    def __init__(self, n: int):
        self.n = n
        self.cap = n + 1
        self.buf = [NAN] * self.cap
        self.reset()

    def reset(self) -> None:
        self.buf[:] = [NAN] * self.cap
        self.i = 0
        self.count = 0

    def push(self, x: float) -> float:
        self.buf[self.i] = x
        i = self.i + 1
        if i == self.cap:
            i = 0
        self.i = i
        self.count += 1
        return self.buf[i] if self.count > self.n else NAN


class StreamingFeatures:
    """Zero-allocation hot-path streaming feature calculator (exact match with batch compute_features)."""

    __slots__ = (
        "l1", "ofi10", "ofi50", "ofi300",
        "buy10", "buy50", "buy300", "sell10", "sell50", "sell300",
        "tvol5", "lag1", "lag10", "lag50", "lag300",
        "r1s300", "r1s3000", "r1q300", "r1q3000", "upd",
        "prev_b0", "prev_qb", "prev_a0", "prev_qa",
        "prev_bp", "prev_bq", "prev_ap", "prev_aq",
        "has_prev", "last_ts", "pos", "_out",
    )

    def __init__(self):
        self.l1 = RollSum(300)
        self.ofi10, self.ofi50, self.ofi300 = RollSum(10), RollSum(50), RollSum(300)
        self.buy10, self.buy50, self.buy300 = RollSum(10), RollSum(50), RollSum(300)
        self.sell10, self.sell50, self.sell300 = RollSum(10), RollSum(50), RollSum(300)
        self.tvol5 = RollSum(50)
        self.lag1, self.lag10, self.lag50, self.lag300 = Lag(1), Lag(10), Lag(50), Lag(300)
        self.r1s300, self.r1s3000 = RollSum(300), RollSum(3000)
        self.r1q300, self.r1q3000 = RollSum(300), RollSum(3000)
        self.upd = RollSum(50)
        self.prev_b0 = self.prev_qb = self.prev_a0 = self.prev_qa = 0.0
        self.prev_bp = self.prev_bq = self.prev_ap = self.prev_aq = None
        self.has_prev = False
        self.last_ts: int | None = None
        self.pos = -1
        self._out = np.empty((1, 20), dtype=np.float64)

    def _reset(self) -> None:
        for r in (self.l1, self.ofi10, self.ofi50, self.ofi300,
                  self.buy10, self.buy50, self.buy300, self.sell10, self.sell50, self.sell300,
                  self.tvol5, self.lag1, self.lag10, self.lag50, self.lag300,
                  self.r1s300, self.r1s3000, self.r1q300, self.r1q3000, self.upd):
            r.reset()
        self.has_prev = False
        self.prev_bp = self.prev_bq = self.prev_ap = self.prev_aq = None
        self.pos = -1

    def update_into(self, ts: int, bp, bq, ap, aq, buy_qty: float, sell_qty: float) -> np.ndarray:
        """Write 20 features directly into pre-allocated (1, 20) float64 buffer (zero dict/list alloc)."""
        if (any(len(side) < 10 or any(not math.isfinite(v) or v <= 0 for v in side[:10])
                for side in (bp, bq, ap, aq)) or bp[0] >= ap[0]
                or any(not math.isfinite(v) or v < 0 for v in (buy_qty, sell_qty))):
            raise ValueError("invalid top ten or trade volume")
        if self.last_ts is None or ts - self.last_ts != 100:
            self._reset()
        self.last_ts = ts
        pos = self.pos + 1
        self.pos = pos

        b0, a0, qb, qa = bp[0], ap[0], bq[0], aq[0]
        mid = 0.5 * (b0 + a0)
        inv_mid_bps = 1e4 / mid
        lmid = math.log(mid)
        q_tot = qb + qa

        db5 = bq[0] + bq[1] + bq[2] + bq[3] + bq[4]
        da5 = aq[0] + aq[1] + aq[2] + aq[3] + aq[4]
        db10 = db5 + bq[5] + bq[6] + bq[7] + bq[8] + bq[9]
        da10 = da5 + aq[5] + aq[6] + aq[7] + aq[8] + aq[9]

        out = self._out[0]
        # Exact FEATURES order:
        # 0:spread_bps, 1:qi1, 2:depth_imb5, 3:depth_imb10, 4:log_depth_bid10, 5:log_depth_ask10,
        # 6:micro_dev_bps, 7:ofi_1s, 8:ofi_5s, 9:ofi_30s, 10:tflow_1s, 11:tflow_5s, 12:tflow_30s,
        # 13:log_tvol_5s, 14:ret_1s, 15:ret_5s, 16:ret_30s, 17:vol_30s, 18:vol_5m, 19:upd_rate_5s
        out[0] = (a0 - b0) * inv_mid_bps
        out[1] = (qb - qa) / q_tot
        out[2] = (db5 - da5) / (db5 + da5)
        out[3] = (db10 - da10) / (db10 + da10)
        out[4] = math.log(db10)
        out[5] = math.log(da10)
        out[6] = ((a0 * qb + b0 * qa) / q_tot - mid) * inv_mid_bps

        if not self.has_prev:
            e = NAN
            changed = NAN
            self.has_prev = True
        else:
            pb, pq_b, pa, pq_a = self.prev_b0, self.prev_qb, self.prev_a0, self.prev_qa
            e = ((qb if b0 >= pb else 0.0) - (pq_b if b0 <= pb else 0.0)
                 - (qa if a0 <= pa else 0.0) + (pq_a if a0 >= pa else 0.0))
            pbp, pbq, pap, paq = self.prev_bp, self.prev_bq, self.prev_ap, self.prev_aq
            c = 0
            for j in range(10):
                if bp[j] != pbp[j]:
                    c += 1
                if bq[j] != pbq[j]:
                    c += 1
                if ap[j] != pap[j]:
                    c += 1
                if aq[j] != paq[j]:
                    c += 1
            changed = float(c)
        self.prev_b0, self.prev_qb, self.prev_a0, self.prev_qa = b0, qb, a0, qa
        self.prev_bp, self.prev_bq, self.prev_ap, self.prev_aq = bp, bq, ap, aq

        l1d = self.l1.push(0.5 * q_tot) / 300.0
        out[7] = self.ofi10.push(e) / l1d
        out[8] = self.ofi50.push(e) / l1d
        out[9] = self.ofi300.push(e) / l1d

        sb, ss = self.buy10.push(buy_qty), self.sell10.push(sell_qty)
        tot = sb + ss
        out[10] = NAN if tot != tot else ((sb - ss) / tot if tot > 0.0 else 0.0)
        sb, ss = self.buy50.push(buy_qty), self.sell50.push(sell_qty)
        tot = sb + ss
        out[11] = NAN if tot != tot else ((sb - ss) / tot if tot > 0.0 else 0.0)
        sb, ss = self.buy300.push(buy_qty), self.sell300.push(sell_qty)
        tot = sb + ss
        out[12] = NAN if tot != tot else ((sb - ss) / tot if tot > 0.0 else 0.0)

        out[13] = math.log1p(self.tvol5.push(buy_qty + sell_qty))

        l1_lag = self.lag1.push(lmid)
        r1 = (lmid - l1_lag) * 1e4
        out[14] = (lmid - self.lag10.push(lmid)) * 1e4
        out[15] = (lmid - self.lag50.push(lmid)) * 1e4
        out[16] = (lmid - self.lag300.push(lmid)) * 1e4

        r1_sq = r1 * r1
        s1_300, s2_300 = self.r1s300.push(r1), self.r1q300.push(r1_sq)
        if pos < 300:
            out[17] = NAN
        else:
            m1 = s1_300 / 300.0
            v = s2_300 / 300.0 - m1 * m1
            out[17] = math.sqrt((v if v > 0.0 else 0.0) * 10.0)

        s1_3k, s2_3k = self.r1s3000.push(r1), self.r1q3000.push(r1_sq)
        if pos < 3000:
            out[18] = NAN
        else:
            m1 = s1_3k / 3000.0
            v = s2_3k / 3000.0 - m1 * m1
            out[18] = math.sqrt((v if v > 0.0 else 0.0) * 10.0)

        out[19] = self.upd.push(changed) * 0.02
        if pos >= 3000 and not np.isfinite(out).all():
            self._reset()
            raise ValueError("non-finite feature after warm-up")
        return self._out

    def update(self, ts: int, bp, bq, ap, aq, buy_qty: float, sell_qty: float) -> list[float]:
        """Backward-compatible wrapper returning a Python list of 20 floats."""
        return self.update_into(ts, bp, bq, ap, aq, buy_qty, sell_qty)[0].tolist()

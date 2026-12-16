"""ADWIN change detector (Bifet & Gavalda 2007) in plain Python.

A line-by-line copy of river 0.27.0's ADWIN (river.drift.ADWIN, whose maths lives in the
compiled Rust file rust_src/adwin.rs), with the same order of floating-point operations, so
it gives the same results as river. We use our own copy because Windows Smart App Control
started blocking river's compiled part (_river_rust.*.pyd) on 10-11 Dec 2026, which stopped
the whole TRIAGE loop. Plain Python cannot be blocked that way.

Same interface as river.drift.ADWIN where TRIAGE uses it: ADWIN(delta, clock), .update(x),
.drift_detected, .estimation, .width, .total, .variance, .n_detections, .delta, .clock.
"""
from __future__ import annotations

import math


class _Row:
    """One row of the bucket list: up to max_buckets + 1 summaries, each of 2**row points."""

    __slots__ = ("n", "totals", "variances")

    def __init__(self, max_buckets: int):
        cap = max_buckets + 1
        self.n = 0
        self.totals = [0.0] * cap
        self.variances = [0.0] * cap

    def insert(self, total: float, variance: float) -> None:
        self.totals[self.n] = total
        self.variances[self.n] = variance
        self.n += 1

    def drop_oldest(self, k: int) -> None:
        """Remove the k oldest summaries (index 0..k-1) and shift the rest down."""
        cur, rem = self.n, self.n - k
        if rem > 0:
            self.totals[:rem] = self.totals[k:cur]
            self.variances[:rem] = self.variances[k:cur]
        for i in range(rem, cur):
            self.totals[i] = 0.0
            self.variances[i] = 0.0
        self.n = rem


def _div(a: float, b: float) -> float:
    """a / b with IEEE results for b == 0 (as in Rust), instead of a Python exception."""
    if b != 0.0:
        return a / b
    if a == 0.0 or math.isnan(a):
        return math.nan
    return math.copysign(math.inf, a) * math.copysign(1.0, b)


class _AdaptiveWindowing:
    def __init__(self, delta: float, clock: int, max_buckets: int, min_window_length: int,
                 grace_period: int):
        self.delta = float(delta)
        self.clock = int(clock)
        self.max_buckets = int(max_buckets)
        self.min_window_length = float(min_window_length)
        self.grace_period = float(grace_period)
        self.total = 0.0
        self.variance = 0.0
        self.width = 0.0
        self.total_width = 0.0
        self.n_buckets = 0
        self.max_n_buckets = 0
        self.tick = 0
        self.n_detections = 0
        self.rows = [_Row(self.max_buckets)]

    def update(self, value: float) -> bool:
        self._insert_element(float(value), 0.0)
        return self._detect_change()

    def _insert_element(self, value: float, variance: float) -> None:
        self.rows[0].insert(value, variance)
        self.n_buckets += 1
        if self.n_buckets > self.max_n_buckets:
            self.max_n_buckets = self.n_buckets
        self.width += 1.0
        incremental_variance = 0.0
        if self.width > 1.0:
            delta_v = value - self.total / (self.width - 1.0)
            incremental_variance = (self.width - 1.0) * delta_v * delta_v / self.width
        self.variance += incremental_variance
        self.total += value
        self._compress_buckets()

    def _delete_element(self) -> float:
        last = len(self.rows) - 1
        n = float(1 << last)
        u, v = self.rows[last].totals[0], self.rows[last].variances[0]
        mu = u / n
        self.width -= n
        self.total -= u
        mu_window = _div(self.total, self.width)
        inc = v + _div(n * self.width * (mu - mu_window) * (mu - mu_window), n + self.width)
        self.variance -= inc
        self.rows[last].drop_oldest(1)
        self.n_buckets -= 1
        if self.rows[last].n == 0:
            self.rows.pop()
        return n

    def _compress_buckets(self) -> None:
        idx = 0
        while True:
            row = self.rows[idx]
            if row.n != self.max_buckets + 1:
                break
            n1 = float(1 << idx)
            t0, t1 = row.totals[0], row.totals[1]
            v0, v1 = row.variances[0], row.variances[1]
            mu1 = t0 / n1
            mu2 = t1 / n1
            total12 = t0 + t1
            temp = n1 * 0.5 * (mu1 - mu2) * (mu1 - mu2)
            v12 = v0 + v1 + temp
            if idx + 1 >= len(self.rows):
                self.rows.append(_Row(self.max_buckets))
            self.rows[idx + 1].insert(total12, v12)
            self.n_buckets += 1
            row.drop_oldest(2)
            if self.rows[idx + 1].n <= self.max_buckets:
                break
            idx += 1

    def _detect_change(self) -> bool:
        change_detected = False
        self.tick += 1
        if self.tick % self.clock == 0 and self.width > self.grace_period:
            reduce_width = True
            while reduce_width:
                reduce_width = False
                exit_flag = False
                n0, n1 = 0.0, self.width
                u0, u1 = 0.0, self.total
                cut = False
                for idx in range(len(self.rows) - 1, -1, -1):
                    if exit_flag:
                        break
                    bucket_size = float(1 << idx)
                    row = self.rows[idx]
                    cur = row.n
                    for k in range(cur):
                        n0 += bucket_size
                        n1 -= bucket_size
                        total_at = row.totals[k]
                        u0 += total_at
                        u1 -= total_at
                        if idx == 0 and k == cur - 1:
                            exit_flag = True
                            break
                        delta_mean = _div(u0, n0) - _div(u1, n1)
                        if (n1 >= self.min_window_length and n0 >= self.min_window_length
                                and self._evaluate_cut(n0, n1, delta_mean, self.delta)):
                            reduce_width = True
                            change_detected = True
                            if self.width > 0.0:
                                self._delete_element()
                                cut = True
                                break
                    if cut:
                        break
        self.total_width += self.width
        if change_detected:
            self.n_detections += 1
        return change_detected

    def _evaluate_cut(self, n0: float, n1: float, delta_mean: float, delta: float) -> bool:
        delta_prime = math.log(2.0 * math.log(self.width) / delta)
        m_recip = (1.0 / (n0 - self.min_window_length + 1.0)
                   + 1.0 / (n1 - self.min_window_length + 1.0))
        epsilon = (math.sqrt(2.0 * m_recip * (self.variance / self.width) * delta_prime)
                   + 2.0 / 3.0 * delta_prime * m_recip)
        return abs(delta_mean) > epsilon


class ADWIN:
    """Drop-in for river.drift.ADWIN (same defaults, same reset-after-drift behaviour)."""

    def __init__(self, delta: float = 0.002, clock: int = 32, max_buckets: int = 5,
                 min_window_length: int = 5, grace_period: int = 10):
        self.delta = delta
        self.clock = clock
        self.max_buckets = max_buckets
        self.min_window_length = min_window_length
        self.grace_period = grace_period
        self._reset()

    def _reset(self) -> None:
        self._drift_detected = False
        self._helper = _AdaptiveWindowing(self.delta, self.clock, self.max_buckets,
                                          self.min_window_length, self.grace_period)

    @property
    def drift_detected(self) -> bool:
        return self._drift_detected

    @property
    def width(self) -> float:
        return self._helper.width

    @property
    def n_detections(self) -> int:
        return self._helper.n_detections

    @property
    def total(self) -> float:
        return self._helper.total

    @property
    def estimation(self) -> float:
        if self.width == 0:
            return 0.0
        return self.total / self.width

    def update(self, x: float) -> None:
        if not math.isfinite(x):
            raise ValueError("non-finite ADWIN input")
        if self._drift_detected:
            self._reset()
        self._drift_detected = self._helper.update(x)

"""Local order book for Binance USDS-M futures diff-depth streams.

Sync rules (Binance docs, "How to manage a local order book correctly", futures):
  1. Buffer stream events, then fetch a REST snapshot (gives lastUpdateId).
  2. Drop any event with u < lastUpdateId.
  3. The first applied event must satisfy U <= lastUpdateId <= u.
  4. After that, every event's `pu` must equal the previous event's `u`.
     If not, updates were missed: the book is invalid until a new snapshot.

The same class is used live by the recorder (to know when to resync) and
offline by the replay (to rebuild the book exactly the same way).
"""
from __future__ import annotations

from heapq import nlargest, nsmallest
from itertools import islice
from typing import Iterable

from sortedcontainers import SortedDict

OK = "ok"          # event applied
STALE = "stale"    # event older than snapshot, ignored (normal right after a snapshot)
GAP = "gap"        # sequence broken -> book invalid, need a new snapshot
NOT_SYNCED = "not_synced"  # no snapshot loaded yet / book invalid


class OrderBook:
    """Exact local order book for Binance USDS-M futures diff-depth streams.

    When `hot_bps` is set (default 20 bps), uses a two-tier structure:
      * `bids` / `asks`: plain O(1) dicts holding active levels within `prune_bps`
        (default +/-500 bps = +/-5% of touch, pruning stale deep levels so `_reseed_hot`
        stays O(1)-bounded with zero tail spikes; pass `prune_bps=None` to retain all).
      * `_hot_b` / `_hot_a`: tiny SortedDicts holding only levels within `hot_bps`
        of the touch (all bids >= _lo, all asks <= _hi).
    Because every level outside the hot zone is strictly worse than `_lo` / `_hi`,
    `top(n)` is mathematically identical to a full SortedDict whenever the hot zone
    holds >= n levels; if the touch drifts toward an edge, the hot zone re-centers
    automatically with zero approximation and zero extra resyncs.
    Pass `hot_bps=None` to use the legacy full-SortedDict mode.
    """
    __slots__ = ("bids", "asks", "_hot_b", "_hot_a", "snapshot_id", "last_u",
                 "synced", "first_pending", "hot_bps", "prune_bps",
                 "_lo", "_hi", "_prune_lo", "_prune_hi")

    def __init__(self, hot_bps: float | None = 5.0, prune_bps: float | None = 200.0) -> None:
        self.hot_bps = hot_bps
        self.prune_bps = prune_bps
        self.bids: dict | SortedDict = {} if hot_bps is not None else SortedDict()
        self.asks: dict | SortedDict = {} if hot_bps is not None else SortedDict()
        self._hot_b: SortedDict = SortedDict()
        self._hot_a: SortedDict = SortedDict()
        self.snapshot_id: int | None = None
        self.last_u: int | None = None
        self.synced = False
        self.first_pending = False
        self._lo: float = 0.0
        self._hi: float = float("inf")
        self._prune_lo: float = 0.0
        self._prune_hi: float = float("inf")

    # ------------------------------------------------------------------ sync
    def load_snapshot(self, snap: dict) -> None:
        if self.hot_bps is None:
            self.bids = SortedDict({float(p): float(q) for p, q in snap["bids"] if float(q) > 0})
            self.asks = SortedDict({float(p): float(q) for p, q in snap["asks"] if float(q) > 0})
        else:
            self.bids = {float(p): float(q) for p, q in snap["bids"] if float(q) > 0}
            self.asks = {float(p): float(q) for p, q in snap["asks"] if float(q) > 0}
            self._reseed_hot()
        self.snapshot_id = int(snap["lastUpdateId"])
        self.last_u = None
        self.synced = True
        self.first_pending = True

    def _reseed_hot(self) -> None:
        if self.bids:
            bb = max(self.bids)
            self._lo = bb * (1.0 - self.hot_bps / 1e4)
            if self.prune_bps is not None:
                self._prune_lo = bb * (1.0 - self.prune_bps / 1e4)
                if len(self.bids) > 256:
                    plo = self._prune_lo
                    self.bids = {p: q for p, q in self.bids.items() if p >= plo}
            else:
                self._prune_lo = 0.0
            lo = self._lo
            self._hot_b = SortedDict({p: q for p, q in self.bids.items() if p >= lo})
        else:
            self._lo = 0.0
            self._prune_lo = 0.0
            self._hot_b = SortedDict()
        if self.asks:
            ba = min(self.asks)
            self._hi = ba * (1.0 + self.hot_bps / 1e4)
            if self.prune_bps is not None:
                self._prune_hi = ba * (1.0 + self.prune_bps / 1e4)
                if len(self.asks) > 256:
                    phi = self._prune_hi
                    self.asks = {p: q for p, q in self.asks.items() if p <= phi}
            else:
                self._prune_hi = float("inf")
            hi = self._hi
            self._hot_a = SortedDict({p: q for p, q in self.asks.items() if p <= hi})
        else:
            self._hi = float("inf")
            self._prune_hi = float("inf")
            self._hot_a = SortedDict()

    def invalidate(self) -> None:
        self.synced = False
        self.first_pending = False
        self.last_u = None

    def apply(self, ev: dict) -> str:
        """Apply one depthUpdate event. Returns OK / STALE / GAP / NOT_SYNCED."""
        if not self.synced:
            return NOT_SYNCED
        U, u, pu = int(ev["U"]), int(ev["u"]), int(ev["pu"])
        if self.first_pending:
            if u < self.snapshot_id:
                return STALE
            if U > self.snapshot_id:
                # snapshot is older than the first event we have -> missed updates
                self.invalidate()
                return GAP
            self.first_pending = False
        else:
            if pu != self.last_u:
                self.invalidate()
                return GAP
        if self.hot_bps is None:
            self._update(self.bids, ev["b"])
            self._update(self.asks, ev["a"])
        else:
            self._update_two_tier_bids(self.bids, self._hot_b, ev["b"], self._lo, self._prune_lo)
            self._update_two_tier_asks(self.asks, self._hot_a, ev["a"], self._hi, self._prune_hi)
        self.last_u = u
        return OK

    @staticmethod
    def _update(side: SortedDict, levels: Iterable) -> None:
        for p, q in levels:
            p = float(p)
            q = float(q)
            if q == 0.0:
                side.pop(p, None)
            else:
                side[p] = q

    @staticmethod
    def _update_two_tier_bids(full: dict, hot: SortedDict, levels: Iterable, lo: float, prune_lo: float) -> None:
        flt = float
        pop_f = full.pop
        pop_h = hot.pop
        if prune_lo <= 0.0:
            for ps, qs in levels:
                p = flt(ps)
                q = flt(qs)
                if q == 0.0:
                    pop_f(p, None)
                    if p >= lo:
                        pop_h(p, None)
                else:
                    full[p] = q
                    if p >= lo:
                        hot[p] = q
        else:
            for ps, qs in levels:
                p = flt(ps)
                if p < prune_lo:
                    continue
                q = flt(qs)
                if q == 0.0:
                    pop_f(p, None)
                    if p >= lo:
                        pop_h(p, None)
                else:
                    full[p] = q
                    if p >= lo:
                        hot[p] = q

    @staticmethod
    def _update_two_tier_asks(full: dict, hot: SortedDict, levels: Iterable, hi: float, prune_hi: float) -> None:
        flt = float
        pop_f = full.pop
        pop_h = hot.pop
        if prune_hi == float("inf"):
            for ps, qs in levels:
                p = flt(ps)
                q = flt(qs)
                if q == 0.0:
                    pop_f(p, None)
                    if p <= hi:
                        pop_h(p, None)
                else:
                    full[p] = q
                    if p <= hi:
                        hot[p] = q
        else:
            for ps, qs in levels:
                p = flt(ps)
                if p > prune_hi:
                    continue
                q = flt(qs)
                if q == 0.0:
                    pop_f(p, None)
                    if p <= hi:
                        pop_h(p, None)
                else:
                    full[p] = q
                    if p <= hi:
                        hot[p] = q

    # ----------------------------------------------------------------- query
    def top(self, n: int = 10) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
        """Best n bid levels (high->low) and best n ask levels (low->high)."""
        if self.hot_bps is None:
            bids = list(islice(reversed(self.bids.items()), n))
            asks = list(islice(self.asks.items(), n))
            return bids, asks
        if (len(self._hot_b) < n and len(self._hot_b) < len(self.bids)) or (
                len(self._hot_a) < n and len(self._hot_a) < len(self.asks)):
            self._reseed_hot()
        if len(self._hot_b) >= n or len(self._hot_b) == len(self.bids):
            bids = list(islice(reversed(self._hot_b.items()), n))
        else:
            bids = nlargest(n, self.bids.items())
        if len(self._hot_a) >= n or len(self._hot_a) == len(self.asks):
            asks = list(islice(self._hot_a.items(), n))
        else:
            asks = nsmallest(n, self.asks.items())
        return bids, asks

    def top_split(self, n: int = 10) -> tuple[list[float], list[float], list[float], list[float]] | None:
        """Fast-path query returning (bp, bq, ap, aq) directly; returns None if < n levels."""
        bids, asks = self.top(n)
        if len(bids) < n or len(asks) < n:
            return None
        bp = [p for p, _ in bids]
        bq = [q for _, q in bids]
        ap = [p for p, _ in asks]
        aq = [q for _, q in asks]
        return bp, bq, ap, aq

    def best(self) -> tuple[float, float] | None:
        if not self.bids or not self.asks:
            return None
        if self.hot_bps is None:
            return self.bids.peekitem(-1)[0], self.asks.peekitem(0)[0]
        if not self._hot_b or not self._hot_a:
            self._reseed_hot()
        return self._hot_b.peekitem(-1)[0], self._hot_a.peekitem(0)[0]

    def crossed(self) -> bool:
        b = self.best()
        return b is not None and b[0] >= b[1]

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
from math import isfinite
from typing import Iterable

from sortedcontainers import SortedDict

OK = "ok"          # event applied
STALE = "stale"    # event older than snapshot, ignored (normal right after a snapshot)
GAP = "gap"        # sequence broken -> book invalid, need a new snapshot
NOT_SYNCED = "not_synced"  # no snapshot loaded yet / book invalid


def sequence_id(value) -> int:
    if type(value) is int and value >= 0:
        return value
    if isinstance(value, str) and value.isascii() and value.isdecimal():
        return int(value)
    raise ValueError("expected a non-negative integer")


def _levels(rows):
    # Parse both sides completely before changing prices, quantities or sequence state.
    if not isinstance(rows, (list, tuple)):
        raise ValueError("invalid depth levels")
    result = []
    for pair in rows:
        if not isinstance(pair, (tuple, list)) or len(pair) != 2:
            raise ValueError("invalid price/quantity pair")
        price, qty = pair
        if isinstance(price, bool) or isinstance(qty, bool):
            raise ValueError("boolean depth field")
        p, q = float(price), float(qty)
        if not (isfinite(p) and isfinite(q) and p > 0 and q >= 0):
            raise ValueError("invalid depth value")
        result.append((p, q))
    return result


class OrderBook:
    """Exact local order book for Binance USDS-M futures diff-depth streams.

    When `hot_bps` is set (default 5 bps), uses a two-tier structure:
      * `bids` / `asks`: plain O(1) dicts holding active levels within `prune_bps`
        (default +/-200 bps = +/-2% of touch, pruning stale deep levels so `_reseed_hot`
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
        try:
            snapshot_id = sequence_id(snap["lastUpdateId"])
            bids = {p: q for p, q in _levels(snap["bids"]) if q}
            asks = {p: q for p, q in _levels(snap["asks"]) if q}
        except (ValueError, TypeError, KeyError, OverflowError):
            self.invalidate()
            return
        if self.hot_bps is None:
            self.bids, self.asks = SortedDict(bids), SortedDict(asks)
        else:
            self.bids, self.asks = bids, asks
            self._hot_b, self._hot_a = SortedDict(), SortedDict()   # forget the old book's zones
            self._prune_lo, self._prune_hi = 0.0, float("inf")
            self._reseed_hot()
        self.snapshot_id = snapshot_id
        self.last_u = None
        self.synced = True
        self.first_pending = True

    def _reseed_hot(self) -> None:
        self._reseed_bids()
        self._reseed_asks()

    def _reseed_bids(self) -> None:
        """Re-centre the bid hot zone on the best bid, and drop bids beyond `prune_bps`."""
        if not self.bids:
            self._lo = self._prune_lo = 0.0
            self._hot_b = SortedDict()
            return
        # every bid >= _lo is in the hot zone, so its best price is the best bid
        bb = self._hot_b.peekitem(-1)[0] if self._hot_b else max(self.bids)
        self._lo = lo = bb * (1.0 - self.hot_bps / 1e4)
        if len(self.bids) <= 256:
            self._prune_lo = 0.0           # a thin book keeps every level and every update
        elif self.prune_bps is not None:
            # Levels within `prune_bps` of the touch are always kept. The limit is set 20% further out
            # so it only has to move now and then. The limit and the clean-up always move together:
            # updates beyond the limit are ignored, so a level left behind there would go stale.
            keep = bb * self.prune_bps / 1e4
            if not bb - 1.6 * keep <= self._prune_lo <= bb - keep:
                self._prune_lo = plo = bb - 1.2 * keep
                for p in [p for p in self.bids if p < plo]:
                    del self.bids[p]
        self._hot_b = SortedDict([(p, q) for p, q in self.bids.items() if p >= lo])

    def _reseed_asks(self) -> None:
        """Re-centre the ask hot zone on the best ask, and drop asks beyond `prune_bps`."""
        if not self.asks:
            self._hi = self._prune_hi = float("inf")
            self._hot_a = SortedDict()
            return
        ba = self._hot_a.peekitem(0)[0] if self._hot_a else min(self.asks)
        self._hi = hi = ba * (1.0 + self.hot_bps / 1e4)
        if len(self.asks) <= 256:
            self._prune_hi = float("inf")
        elif self.prune_bps is not None:
            keep = ba * self.prune_bps / 1e4
            if not ba + keep <= self._prune_hi <= ba + 1.6 * keep:
                self._prune_hi = phi = ba + 1.2 * keep
                for p in [p for p in self.asks if p > phi]:
                    del self.asks[p]
        self._hot_a = SortedDict([(p, q) for p, q in self.asks.items() if p <= hi])

    def _trim_hot(self, best_bid: float, best_ask: float) -> None:
        """The price moved away from one edge, so that side's hot zone has grown wider than needed.
        Cut it back from its own levels (no scan of the full book)."""
        lo = best_bid * (1.0 - self.hot_bps / 1e4)
        if best_bid - self._lo > 2.0 * (best_bid - lo):
            self._lo = lo
            self._hot_b = SortedDict([(p, q) for p, q in dict.items(self._hot_b) if p >= lo])
        hi = best_ask * (1.0 + self.hot_bps / 1e4)
        if self._hi - best_ask > 2.0 * (hi - best_ask):
            self._hi = hi
            self._hot_a = SortedDict([(p, q) for p, q in dict.items(self._hot_a) if p <= hi])

    def invalidate(self) -> None:
        self.synced = False
        self.first_pending = False
        self.last_u = None

    def apply(self, ev: dict) -> str:
        """Apply one depthUpdate event. Returns OK / STALE / GAP / NOT_SYNCED."""
        if not self.synced:
            return NOT_SYNCED
        try:
            U, u, pu = sequence_id(ev["U"]), sequence_id(ev["u"]), sequence_id(ev["pu"])
            if U > u:
                raise ValueError("reversed sequence range")
            if self.first_pending and u < self.snapshot_id:
                return STALE
            bids, asks = _levels(ev["b"]), _levels(ev["a"])
        except (TypeError, ValueError, KeyError, OverflowError):
            self.invalidate()
            return GAP
        if self.first_pending:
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
            self._update(self.bids, bids)
            self._update(self.asks, asks)
        else:
            self._update_two_tier_bids(self.bids, self._hot_b, bids, self._lo, self._prune_lo)
            self._update_two_tier_asks(self.asks, self._hot_a, asks, self._hi, self._prune_hi)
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
        put = dict.__setitem__             # new quantity at a price already in the hot zone
        if prune_lo <= 0.0:
            for ps, qs in levels:
                p = flt(ps)
                q = flt(qs)
                if q == 0.0:
                    pop_f(p, None)
                    if p >= lo and p in hot:
                        pop_h(p)
                else:
                    full[p] = q
                    if p >= lo:
                        if p in hot:
                            put(hot, p, q)
                        else:
                            hot[p] = q
        else:
            for ps, qs in levels:
                p = flt(ps)
                if p < prune_lo:
                    continue
                q = flt(qs)
                if q == 0.0:
                    pop_f(p, None)
                    if p >= lo and p in hot:
                        pop_h(p)
                else:
                    full[p] = q
                    if p >= lo:
                        if p in hot:
                            put(hot, p, q)
                        else:
                            hot[p] = q

    @staticmethod
    def _update_two_tier_asks(full: dict, hot: SortedDict, levels: Iterable, hi: float, prune_hi: float) -> None:
        flt = float
        pop_f = full.pop
        pop_h = hot.pop
        put = dict.__setitem__             # new quantity at a price already in the hot zone
        if prune_hi == float("inf"):
            for ps, qs in levels:
                p = flt(ps)
                q = flt(qs)
                if q == 0.0:
                    pop_f(p, None)
                    if p <= hi and p in hot:
                        pop_h(p)
                else:
                    full[p] = q
                    if p <= hi:
                        if p in hot:
                            put(hot, p, q)
                        else:
                            hot[p] = q
        else:
            for ps, qs in levels:
                p = flt(ps)
                if p > prune_hi:
                    continue
                q = flt(qs)
                if q == 0.0:
                    pop_f(p, None)
                    if p <= hi and p in hot:
                        pop_h(p)
                else:
                    full[p] = q
                    if p <= hi:
                        if p in hot:
                            put(hot, p, q)
                        else:
                            hot[p] = q

    # ----------------------------------------------------------------- query
    def top(self, n: int = 10) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
        """Best n bid levels (high->low) and best n ask levels (low->high)."""
        if self.hot_bps is None:
            bids = list(islice(reversed(self.bids.items()), n))
            asks = list(islice(self.asks.items(), n))
            return bids, asks
        if len(self._hot_b) < n and len(self._hot_b) < len(self.bids):
            self._reseed_bids()
        if len(self._hot_a) < n and len(self._hot_a) < len(self.asks):
            self._reseed_asks()
        if len(self._hot_b) >= n or len(self._hot_b) == len(self.bids):
            bids = list(islice(reversed(self._hot_b.items()), n))
        else:
            bids = nlargest(n, self.bids.items())
        if len(self._hot_a) >= n or len(self._hot_a) == len(self.asks):
            asks = list(islice(self._hot_a.items(), n))
        else:
            asks = nsmallest(n, self.asks.items())
        if bids and asks:
            self._trim_hot(bids[0][0], asks[0][0])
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

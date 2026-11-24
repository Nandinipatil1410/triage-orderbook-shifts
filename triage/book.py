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

from itertools import islice
from typing import Iterable

from sortedcontainers import SortedDict

OK = "ok"          # event applied
STALE = "stale"    # event older than snapshot, ignored (normal right after a snapshot)
GAP = "gap"        # sequence broken -> book invalid, need a new snapshot
NOT_SYNCED = "not_synced"  # no snapshot loaded yet / book invalid


class OrderBook:
    __slots__ = ("bids", "asks", "snapshot_id", "last_u", "synced", "first_pending")

    def __init__(self) -> None:
        self.bids: SortedDict = SortedDict()   # price -> qty, ascending
        self.asks: SortedDict = SortedDict()
        self.snapshot_id: int | None = None
        self.last_u: int | None = None
        self.synced = False
        self.first_pending = False

    # ------------------------------------------------------------------ sync
    def load_snapshot(self, snap: dict) -> None:
        self.bids = SortedDict({float(p): float(q) for p, q in snap["bids"] if float(q) > 0})
        self.asks = SortedDict({float(p): float(q) for p, q in snap["asks"] if float(q) > 0})
        self.snapshot_id = int(snap["lastUpdateId"])
        self.last_u = None
        self.synced = True
        self.first_pending = True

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
        self._update(self.bids, ev["b"])
        self._update(self.asks, ev["a"])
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

    # ----------------------------------------------------------------- query
    def top(self, n: int = 10) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
        """Best n bid levels (high->low) and best n ask levels (low->high)."""
        bids = [(p, self.bids[p]) for p in islice(reversed(self.bids), n)]
        asks = [(p, self.asks[p]) for p in islice(self.asks, n)]
        return bids, asks

    def best(self) -> tuple[float, float] | None:
        if not self.bids or not self.asks:
            return None
        return self.bids.peekitem(-1)[0], self.asks.peekitem(0)[0]

    def crossed(self) -> bool:
        b = self.best()
        return b is not None and b[0] >= b[1]

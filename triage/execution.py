"""Fill accounting for the research simulators. Quantities are in base units."""
from dataclasses import dataclass
from math import inf, isfinite


def queue_ahead(displayed, back):
    """Beyond visible depth, require trade-through or new depth evidence."""
    if not back:
        return 0.0
    return inf if displayed is None else displayed


@dataclass
class Ledger:
    size: float
    cap: int
    inventory: float = 0.0
    cash: float = 0.0
    notional: float = 0.0
    spread: float = 0.0
    fills: int = 0
    volume: float = 0.0

    def __post_init__(self):
        if not isfinite(self.size) or self.size <= 0 or self.cap <= 0:
            raise ValueError("invalid size or inventory cap")

    def execute(self, order, sign, trades, opposite_touch, mid):
        """Return remaining [price, queue, filled] and newly signed quantity.

        An at-price print consumes queue first. A print or touch through the
        price completes the remainder. Cancellation never reverses booked fills.
        """
        if order is None:
            return None, 0.0
        price, ahead, filled = order
        capacity = self.cap * self.size - sign * self.inventory
        remaining = min(self.size - filled, capacity)
        if remaining <= 1e-12:
            return None, 0.0
        quantity = 0.0
        if sign * (opposite_touch - price) <= 0:
            quantity = remaining
        else:
            for px, volume in trades:
                if sign * (px - price) < 0:
                    quantity = remaining
                    break
                if px == price:
                    used = min(ahead, volume)
                    ahead -= used
                    quantity = min(remaining, quantity + volume - used)
        signed = sign * quantity
        if quantity > 0:
            self.cash -= signed * price
            self.inventory += signed
            self.notional += quantity * price
            self.spread += signed * (mid - price)
            self.volume += quantity
            self.fills += 1
        if remaining - quantity <= 1e-12:
            return None, signed
        return [price, ahead, filled + quantity], signed

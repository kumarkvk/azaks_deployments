"""Approximate, date-aware transaction costs for NSE index options.

Rates are configurable approximations; reconcile against your broker's contract note.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Iterable

# (effective_from, STT rate on option premium, charged on the sell side)
STT_SCHEDULE = [
    (date(2000, 1, 1), 0.00050),
    (date(2023, 4, 1), 0.000625),
    (date(2024, 10, 1), 0.00100),
    (date(2026, 4, 1), 0.00150),
]


@dataclass(frozen=True)
class Leg:
    """One option leg. side=+1 long, -1 short. Prices are per unit (index point)."""

    strike: float
    opt_type: str
    side: int
    entry: float = 0.0
    exit: float = 0.0


@dataclass(frozen=True)
class CostModel:
    brokerage_per_order: float = 20.0  # flat per executed options order, as most discount brokers charge
    brokerage_cap_rate: float | None = None  # e.g. 0.0003 for brokers charging min(Rs 20, 0.03%)
    exchange_txn_rate: float = 0.0003503
    sebi_rate: float = 10 / 1e7  # Rs 10 per crore of turnover
    stamp_rate: float = 0.00003  # buy side
    gst_rate: float = 0.18
    slippage_per_unit: float = 0.5  # rupees per unit, per order

    def stt_rate(self, on: date) -> float:
        rate = STT_SCHEDULE[0][1]
        for start, r in STT_SCHEDULE:
            if on >= start:
                rate = r
        return rate

    def order_cost(self, side: int, price: float, qty: int, on: date) -> dict[str, float]:
        """Statutory + broker charges for one order (side=+1 buy, -1 sell)."""
        turnover = price * qty
        brokerage = self.brokerage_per_order if turnover > 0 else 0.0
        if self.brokerage_cap_rate is not None:
            brokerage = min(brokerage, self.brokerage_cap_rate * turnover)
        stt = self.stt_rate(on) * turnover if side < 0 else 0.0
        exch = self.exchange_txn_rate * turnover
        sebi = self.sebi_rate * turnover
        stamp = self.stamp_rate * turnover if side > 0 else 0.0
        gst = self.gst_rate * (brokerage + exch + sebi)
        slippage = self.slippage_per_unit * qty
        return {
            "brokerage": brokerage,
            "stt": stt,
            "exchange": exch,
            "sebi": sebi,
            "stamp": stamp,
            "gst": gst,
            "slippage": slippage,
        }

    def round_trip(self, legs: Iterable[Leg], qty: int, entry_date: date, exit_date: date) -> dict[str, float]:
        """Total cost of opening every leg at entry_date and closing it at exit_date."""
        total: dict[str, float] = {}
        for leg in legs:
            for side, price, on in ((leg.side, leg.entry, entry_date), (-leg.side, leg.exit, exit_date)):
                for k, v in self.order_cost(side, price, qty, on).items():
                    total[k] = total.get(k, 0.0) + v
        total["total"] = sum(total.values())
        return total

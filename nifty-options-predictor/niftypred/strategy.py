"""Defined-risk option structures: strike selection, payoff profile and the decision rule.

Strikes are placed in multiples of the model's predicted one-day move
(forward * predicted daily sigma), then snapped to the nearest listed strike.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np

from .config import STRIKE_STEP
from .costs import Leg
from .options import nearest_available, round_to_step

DIRECTIONAL = ("long_atm", "debit_spread", "credit_spread")
STRUCTURES = (*DIRECTIONAL, "iron_condor")

Target = tuple[str, int, float]  # (option type, side, strike)


def target_strikes(name: str, bias: int, forward: float, move: float, step: float = STRIKE_STEP) -> list[Target]:
    """Ideal legs for a structure. bias=+1 bullish, -1 bearish (ignored by the iron condor)."""
    atm = round_to_step(forward, step)

    def up(x: float) -> float:
        return round_to_step(forward + x * move, step)

    def dn(x: float) -> float:
        return round_to_step(forward - x * move, step)

    if name == "long_atm":
        return [("CE" if bias > 0 else "PE", +1, atm)]
    if name == "debit_spread":
        if bias > 0:
            return [("CE", +1, atm), ("CE", -1, up(1.0))]
        return [("PE", +1, atm), ("PE", -1, dn(1.0))]
    if name == "credit_spread":
        if bias > 0:
            return [("PE", -1, dn(0.75)), ("PE", +1, dn(1.5))]
        return [("CE", -1, up(0.75)), ("CE", +1, up(1.5))]
    if name == "iron_condor":
        return [("CE", -1, up(0.75)), ("CE", +1, up(1.5)), ("PE", -1, dn(0.75)), ("PE", +1, dn(1.5))]
    raise ValueError(f"unknown structure {name!r}")


def snap_legs(targets: Sequence[Target], available: Mapping[str, np.ndarray]) -> list[Target] | None:
    """Move each target strike to the nearest listed strike; None if the structure degenerates."""
    snapped: list[Target] = []
    for opt_type, side, strike in targets:
        listed = available.get(opt_type)
        if listed is None or len(listed) == 0:
            return None
        snapped.append((opt_type, side, nearest_available(strike, listed)))
    for opt_type in ("CE", "PE"):
        idx = [i for i, t in enumerate(targets) if t[0] == opt_type]
        if len(idx) == 2:
            a, b = idx
            if snapped[a][2] == snapped[b][2]:
                return None
            if np.sign(targets[a][2] - targets[b][2]) != np.sign(snapped[a][2] - snapped[b][2]):
                return None
    return snapped


def net_premium(legs: Sequence[Leg]) -> float:
    """Per-unit cash received at entry (positive = credit, negative = debit)."""
    return -float(sum(leg.side * leg.entry for leg in legs))


def payoff_profile(legs: Sequence[Leg]) -> dict[str, float | list[float]]:
    """Per-unit profit/loss at expiry. P&L is piecewise linear, so kinks plus the tails are exact."""
    strikes = sorted({leg.strike for leg in legs})
    far = max(strikes) * 4.0
    pts = np.array([0.0, *strikes, far])

    def pnl(s: np.ndarray) -> np.ndarray:
        out = np.zeros_like(s, dtype=float)
        for leg in legs:
            intrinsic = np.maximum(s - leg.strike, 0.0) if leg.opt_type == "CE" else np.maximum(leg.strike - s, 0.0)
            out += leg.side * (intrinsic - leg.entry)
        return out

    vals = pnl(pts)
    upside_slope = float(sum(leg.side for leg in legs if leg.opt_type == "CE"))
    breakevens = []
    for (a, b), (fa, fb) in zip(zip(pts[:-1], pts[1:]), zip(vals[:-1], vals[1:])):
        if fa == 0:
            breakevens.append(float(a))
        elif fa * fb < 0:
            breakevens.append(float(a + (b - a) * fa / (fa - fb)))
    return {
        "max_profit": float("inf") if upside_slope > 0 else float(vals.max()),
        "max_loss": float("inf") if upside_slope < 0 else float(-vals.min()),
        "breakevens": sorted(set(round(b, 2) for b in breakevens)),
        "net_premium": net_premium(legs),
    }


@dataclass(frozen=True)
class Decision:
    action: str  # "TRADE" or "NO TRADE"
    bias: int
    structure: str | None
    reason: str


def decide(
    p_up: float,
    edge_pct: float | None,
    hi: float = 0.55,
    lo: float = 0.45,
    edge_hi: float = 0.60,
    directional: str = "debit_spread",
) -> Decision:
    """Pre-registered rule: trade a direction only on a confident model view, else sell
    premium only when implied vol is rich versus the vol forecast, otherwise stand aside."""
    if p_up >= hi:
        return Decision("TRADE", +1, directional, f"P(up)={p_up:.3f} >= {hi}")
    if p_up <= lo:
        return Decision("TRADE", -1, directional, f"P(up)={p_up:.3f} <= {lo}")
    if edge_pct is not None and np.isfinite(edge_pct) and edge_pct >= edge_hi:
        return Decision(
            "TRADE", 0, "iron_condor",
            f"no directional view (P(up)={p_up:.3f}) but implied/forecast vol is in its top {1 - edge_hi:.0%} range",
        )
    return Decision("NO TRADE", 0, None, f"P(up)={p_up:.3f} inside ({lo}, {hi}) and vol not rich")

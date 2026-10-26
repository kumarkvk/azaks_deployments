"""Real-price backtest of the option structures on NSE F&O bhavcopy closes.

Each session t the structure is opened at the day's closing option prices and closed at the
close of session t+horizon. Both bias directions are simulated for every day (net of costs), so
any signal can be evaluated afterwards - including against shuffled signals (permutation tests).
"""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from . import config
from .costs import CostModel, Leg
from .options import forward_from_parity, implied_vol, nearest_available
from .strategy import DIRECTIONAL, STRUCTURES, payoff_profile, net_premium, snap_legs, target_strikes

ChainMap = dict[date, dict[tuple[date, str], pd.Series]]


def index_chains(opts: pd.DataFrame) -> ChainMap:
    """date -> (expiry, 'CE'/'PE') -> Series(strike -> close)."""
    df = opts.assign(date=opts["date"].dt.date, expiry=opts["expiry"].dt.date)
    chains: ChainMap = {}
    for (d, e, t), g in df.groupby(["date", "expiry", "type"], sort=False):
        chains.setdefault(d, {})[(e, t)] = g.drop_duplicates("strike").set_index("strike")["close"].sort_index()
    return chains


def _legs_text(legs: list[Leg]) -> str:
    return " ".join(f"{'+' if leg.side > 0 else '-'}{int(leg.strike)}{leg.opt_type}" for leg in legs)


def simulate(
    opts: pd.DataFrame, market: pd.DataFrame, oos: pd.DataFrame, horizon: int = 1
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (trades, day_info). trades has one row per date x structure x bias."""
    chains = index_chains(opts)
    cal = [d.date() for d in market.index]
    pos_of = {d: i for i, d in enumerate(cal)}
    spot_of = dict(zip(cal, market["close"].to_numpy()))
    lot = config.LOT_SIZE
    # Brokerage and slippage are applied later (net_pnl) so cost scenarios need no re-simulation.
    statutory_only = CostModel(brokerage_per_order=0.0, slippage_per_unit=0.0)

    trades: list[dict] = []
    info: list[dict] = []
    for ts, var in oos["var_har"].dropna().items():
        d = ts.date()
        if d not in chains or d not in pos_of or pos_of[d] + horizon >= len(cal):
            continue
        exit_day = cal[pos_of[d] + horizon]
        if exit_day not in chains:
            continue
        today, later = chains[d], chains[exit_day]
        expiry = next((e for e in sorted({e for e, _ in today}) if e > exit_day), None)
        if expiry is None or (expiry, "CE") not in today or (expiry, "PE") not in today:
            continue
        calls, puts = today[(expiry, "CE")], today[(expiry, "PE")]
        both = calls.index.intersection(puts.index)
        if len(both) < 5:
            continue
        t_years = (expiry - d).days / 365.0
        spot = float(spot_of[d])
        fwd = forward_from_parity(both.to_numpy(), calls.loc[both].to_numpy(), puts.loc[both].to_numpy(),
                                  t_years, config.RISK_FREE_RATE)
        if not np.isfinite(fwd) or abs(fwd / spot - 1) > 0.03:
            fwd = spot
        move = fwd * float(np.sqrt(var))
        atm = nearest_available(fwd, both.to_numpy())
        ivs = [
            implied_vol(float(calls[atm]), fwd, atm, t_years, config.RISK_FREE_RATE, True),
            implied_vol(float(puts[atm]), fwd, atm, t_years, config.RISK_FREE_RATE, False),
        ]
        info.append(
            {
                "date": d, "expiry": expiry, "forward": fwd, "spot": spot, "move": move,
                "atm_straddle": float(calls[atm] + puts[atm]), "atm_iv": float(np.nanmean(ivs)) if np.isfinite(ivs).any() else np.nan,
            }
        )
        available = {"CE": calls.index.to_numpy(), "PE": puts.index.to_numpy()}

        for name in STRUCTURES:
            for bias in ((+1, -1) if name in DIRECTIONAL else (0,)):
                snapped = snap_legs(target_strikes(name, bias, fwd, move), available)
                if snapped is None:
                    continue
                legs: list[Leg] = []
                for opt_type, side, strike in snapped:
                    entry = today[(expiry, opt_type)].get(strike)
                    exit_series = later.get((expiry, opt_type))
                    exit_ = None if exit_series is None else exit_series.get(strike)
                    if entry is None or exit_ is None:
                        legs = []
                        break
                    legs.append(Leg(strike, opt_type, side, float(entry), float(exit_)))
                if not legs:
                    continue
                profile = payoff_profile(legs)
                trades.append(
                    {
                        "date": d, "structure": name, "bias": bias, "expiry": expiry, "legs": _legs_text(legs),
                        "gross": lot * sum(leg.side * (leg.exit - leg.entry) for leg in legs),
                        "cost_statutory": statutory_only.round_trip(legs, lot, d, exit_day)["total"],
                        "n_orders": 2 * len(legs),
                        "entry_premium": net_premium(legs) * lot,
                        "max_loss": profile["max_loss"] * lot,
                    }
                )
    # Explicit columns keep the result well-formed when no session could be traded.
    trades_df = pd.DataFrame(
        trades,
        columns=["date", "structure", "bias", "expiry", "legs", "gross", "cost_statutory", "n_orders", "entry_premium", "max_loss"],
    )
    trades_df["date"] = pd.to_datetime(trades_df["date"])
    info_df = pd.DataFrame(info, columns=["date", "expiry", "forward", "spot", "move", "atm_straddle", "atm_iv"])
    info_df["date"] = pd.to_datetime(info_df["date"])
    return trades_df, info_df.set_index("date")


def net_pnl(trades: pd.DataFrame, slippage: float = 0.5, brokerage: float = 20.0) -> pd.Series:
    """Per-lot rupee P&L after statutory charges, brokerage (+GST) and slippage, per executed order."""
    broker = brokerage * (1 + CostModel().gst_rate) * trades["n_orders"]
    slip = slippage * config.LOT_SIZE * trades["n_orders"]
    return trades["gross"] - trades["cost_statutory"] - broker - slip


def pivot_pnl(trades: pd.DataFrame, slippage: float = 0.5, brokerage: float = 20.0, gross: bool = False) -> pd.DataFrame:
    """date x ('long_atm_up', ..., 'iron_condor') matrix of per-lot rupee P&L."""
    key = np.where(
        trades["structure"] == "iron_condor", "iron_condor",
        trades["structure"] + np.where(trades["bias"] > 0, "_up", "_dn"),
    )
    value = trades["gross"] if gross else net_pnl(trades, slippage, brokerage)
    return pd.DataFrame({"date": trades["date"], "key": key, "v": value}).pivot(index="date", columns="key", values="v")


def summarize(pnl: pd.Series | np.ndarray, window_years: float, n_boot: int = 2000, seed: int = 1) -> dict[str, float]:
    x = np.asarray(pnl, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n == 0:
        return {"trades": 0}
    cum = np.cumsum(x)
    peak = np.maximum.accumulate(np.concatenate([[0.0], cum]))[1:]
    wins, losses = x[x > 0].sum(), -x[x < 0].sum()
    rng = np.random.default_rng(seed)
    boot = rng.choice(x, size=(n_boot, n)).mean(axis=1) if n > 1 else np.array([x.mean()])
    per_year = n / window_years
    return {
        "trades": n,
        "win_rate": float((x > 0).mean()),
        "avg_net": float(x.mean()),
        "ci_low": float(np.percentile(boot, 2.5)),
        "ci_high": float(np.percentile(boot, 97.5)),
        "total_net": float(x.sum()),
        "profit_factor": float(wins / losses) if losses > 0 else float("inf"),
        "max_drawdown": float((peak - cum).max()),
        "sharpe": float(x.mean() / x.std(ddof=1) * np.sqrt(per_year)) if n > 1 and x.std(ddof=1) > 0 else float("nan"),
        "worst_trade": float(x.min()),
    }


def bias_from_p(p: np.ndarray, hi: float, lo: float) -> np.ndarray:
    return np.where(p >= hi, 1, np.where(p <= lo, -1, 0))


def directional_pnl(up: np.ndarray, dn: np.ndarray, bias: np.ndarray) -> np.ndarray:
    """Per-day P&L (NaN = no trade) of following `bias` with one structure."""
    return np.where(bias > 0, up, np.where(bias < 0, dn, np.nan))


def combined_rule(
    wide: pd.DataFrame, p: np.ndarray, edge: np.ndarray, hi: float = 0.55, lo: float = 0.45, edge_hi: float = 0.60
) -> np.ndarray:
    """The pre-registered rule, per day (NaN = no trade).

    A debit spread in the model's direction when P(up) is decisive; otherwise an iron condor when implied
    volatility ranks rich against the volatility forecast. `wide` is a `pivot_pnl` matrix aligned with p and edge.
    """
    bias = bias_from_p(p, hi, lo)
    directional = directional_pnl(wide["debit_spread_up"].to_numpy(), wide["debit_spread_dn"].to_numpy(), bias)
    neutral_rich = np.isfinite(p) & (bias == 0) & np.isfinite(edge) & (edge >= edge_hi)
    return np.where(np.isfinite(directional), directional, np.where(neutral_rich, wide["iron_condor"].to_numpy(), np.nan))


def family_permutation_test(
    up: dict[str, np.ndarray],
    dn: dict[str, np.ndarray],
    p: np.ndarray,
    configs: list[tuple[float, float, str]],
    n_perm: int = 2000,
    seed: int = 7,
) -> pd.DataFrame:
    """Shuffle P(up) across days: does the model's direction beat random direction?

    Reports a per-configuration p-value and a family-wise p-value that corrects for having
    tried every configuration (max total P&L over the family under the shuffled null).
    """
    rng = np.random.default_rng(seed)
    n = len(p)
    biases = {c: bias_from_p(p, c[0], c[1]) for c in configs}

    def total(c: tuple[float, float, str], b: np.ndarray) -> float:
        return float(np.where(b > 0, up[c[2]], np.where(b < 0, dn[c[2]], 0.0)).sum())

    observed = {c: total(c, biases[c]) for c in configs}
    best = max(observed.values())
    exceed = dict.fromkeys(configs, 0)
    family = 0
    for _ in range(n_perm):
        perm = rng.permutation(n)
        totals = {c: total(c, biases[c][perm]) for c in configs}
        for c in configs:
            exceed[c] += totals[c] >= observed[c]
        family += max(totals.values()) >= best
    rows = [
        {"hi": c[0], "lo": c[1], "structure": c[2], "total_net": observed[c],
         "p_value": (exceed[c] + 1) / (n_perm + 1)}
        for c in configs
    ]
    out = pd.DataFrame(rows)
    out["p_value_familywise"] = (family + 1) / (n_perm + 1)
    return out


def mask_permutation_pvalue(pnl: np.ndarray, mask: np.ndarray, n_perm: int = 5000, seed: int = 11) -> float:
    """P(random selection of the same number of days earns at least as much as `mask`)."""
    rng = np.random.default_rng(seed)
    observed = pnl[mask].sum()
    k = int(mask.sum())
    exceed = sum(pnl[rng.permutation(len(pnl))[:k]].sum() >= observed for _ in range(n_perm))
    return (exceed + 1) / (n_perm + 1)

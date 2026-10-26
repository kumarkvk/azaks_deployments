"""Synthetic data builders shared by the tests (no network, no cached NSE files)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

RATE = 0.065


def bs76(forward, strike, t, vol, is_call: bool, rate: float = RATE):
    """Vectorised Black-76, used only to manufacture test prices."""
    forward, strike, vol = (np.asarray(x, dtype=float) for x in (forward, strike, vol))
    sd = vol * np.sqrt(t)
    d1 = (np.log(forward / strike) + 0.5 * sd**2) / sd
    d2 = d1 - sd
    disc = np.exp(-rate * t)
    if is_call:
        return disc * (forward * norm.cdf(d1) - strike * norm.cdf(d2))
    return disc * (strike * norm.cdf(-d2) - forward * norm.cdf(-d1))


def random_market(n: int = 420, seed: int = 42) -> pd.DataFrame:
    """Random-walk Nifty-like OHLC plus a positive VIX series."""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2022-01-03", periods=n)
    close = 17_000 * np.exp(np.cumsum(rng.normal(0.0003, 0.01, n)))
    prev = np.concatenate([[17_000.0], close[:-1]])
    open_ = prev * np.exp(rng.normal(0, 0.003, n))
    high = np.maximum(open_, close) * np.exp(np.abs(rng.normal(0, 0.003, n)))
    low = np.minimum(open_, close) * np.exp(-np.abs(rng.normal(0, 0.003, n)))
    vix = 14 + 4 * np.abs(np.sin(np.arange(n) / 30)) + rng.normal(0, 0.5, n)
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close, "vix": vix}, index=idx)


def option_frame(
    spots: dict,
    expiries: list,
    vol: float = 0.15,
    skew: float = 0.0,
    step: float = 50.0,
    oi: tuple = (100.0, 150.0),
    volume: tuple = (10.0, 20.0),
    oi_fn=None,
    max_days: int = 45,
) -> pd.DataFrame:
    """Black-76 closes for every strike within 10% of spot, for each expiry on or after the session.

    vol(K) = vol - skew * ln(K / F), so skew > 0 makes low strikes (puts) richer than high strikes (calls).
    `oi` and `volume` are constant (call, put) values per strike; `oi_fn(date, expiry, strikes, type)` overrides OI.
    """
    frames = []
    for d, spot in spots.items():
        for e in expiries:
            if e < d or (e - d).days > max_days:
                continue
            t = max((e - d).days, 0.04) / 365.0
            fwd = spot * np.exp(RATE * t)
            strikes = np.arange(np.floor(spot * 0.9 / step) * step, spot * 1.1, step)
            sigma = vol - skew * np.log(strikes / fwd)
            for k, typ in enumerate(("CE", "PE")):
                open_interest = np.full(len(strikes), oi[k]) if oi_fn is None else oi_fn(d, e, strikes, typ)
                frames.append(
                    pd.DataFrame(
                        {
                            "date": d,
                            "expiry": e,
                            "strike": strikes,
                            "type": typ,
                            "close": bs76(fwd, strikes, t, sigma, typ == "CE"),
                            "oi": open_interest,
                            "volume": float(volume[k]),
                        }
                    )
                )
    return pd.concat(frames, ignore_index=True)

"""Black-76 pricing, implied volatility and chain analytics helpers."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import norm

MIN_T = 1.0 / (365.0 * 24.0)  # floor of one hour so expiry-day maths stays finite


def _d1_d2(forward: float, strike: float, t: float, vol: float) -> tuple[float, float]:
    sd = vol * math.sqrt(t)
    d1 = (math.log(forward / strike) + 0.5 * sd * sd) / sd
    return d1, d1 - sd


def black76(forward: float, strike: float, t: float, vol: float, rate: float, is_call: bool) -> float:
    """Discounted Black-76 price for a European option on a forward."""
    t = max(t, MIN_T)
    df = math.exp(-rate * t)
    if vol <= 0:
        intrinsic = max(forward - strike, 0.0) if is_call else max(strike - forward, 0.0)
        return df * intrinsic
    d1, d2 = _d1_d2(forward, strike, t, vol)
    if is_call:
        return df * (forward * norm.cdf(d1) - strike * norm.cdf(d2))
    return df * (strike * norm.cdf(-d2) - forward * norm.cdf(-d1))


def implied_vol(price: float, forward: float, strike: float, t: float, rate: float, is_call: bool) -> float:
    """Annualised implied vol, NaN when the price violates no-arbitrage bounds."""
    t = max(t, MIN_T)
    df = math.exp(-rate * t)
    intrinsic = df * (max(forward - strike, 0.0) if is_call else max(strike - forward, 0.0))
    upper = df * (forward if is_call else strike)
    if not (price > intrinsic + 1e-9 and price < upper):
        return float("nan")
    try:
        return brentq(lambda v: black76(forward, strike, t, v, rate, is_call) - price, 1e-4, 5.0, xtol=1e-6)
    except ValueError:
        return float("nan")


def delta(forward: float, strike: float, t: float, vol: float, is_call: bool) -> float:
    t = max(t, MIN_T)
    if vol <= 0:
        return float(forward > strike) if is_call else -float(forward < strike)
    d1, _ = _d1_d2(forward, strike, t, vol)
    return float(norm.cdf(d1)) if is_call else float(norm.cdf(d1) - 1.0)


def forward_from_parity(strikes: np.ndarray, calls: np.ndarray, puts: np.ndarray, t: float, rate: float) -> float:
    """Forward implied by put-call parity at the strike where |C-P| is smallest."""
    strikes, calls, puts = map(np.asarray, (strikes, calls, puts))
    ok = np.isfinite(calls) & np.isfinite(puts) & (calls > 0) & (puts > 0)
    if not ok.any():
        return float("nan")
    k, c, p = strikes[ok], calls[ok], puts[ok]
    i = int(np.argmin(np.abs(c - p)))
    return float(k[i] + math.exp(rate * max(t, MIN_T)) * (c[i] - p[i]))


def max_pain(strikes: np.ndarray, call_oi: np.ndarray, put_oi: np.ndarray) -> float:
    """Strike at which total option-buyer payout (hence writer loss) is smallest."""
    strikes, call_oi, put_oi = (np.asarray(x, dtype=float) for x in (strikes, call_oi, put_oi))
    payouts = [
        float((call_oi * np.maximum(k - strikes, 0.0)).sum() + (put_oi * np.maximum(strikes - k, 0.0)).sum())
        for k in strikes
    ]
    return float(strikes[int(np.argmin(payouts))])


def round_to_step(x: float, step: float) -> float:
    return float(round(x / step) * step)


def nearest_available(strike: float, available: pd.Series | np.ndarray) -> float:
    arr = np.asarray(available, dtype=float)
    return float(arr[int(np.argmin(np.abs(arr - strike)))])

"""Leak-free feature engineering.

Every feature in row t is computed from data available at the close of session t.
Targets look forward and are kept in a separate frame.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS = 252
WARMUP = 260  # rows needed before every rolling feature is populated


def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    d = close.diff()
    gain = d.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    loss = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    out = 100 - 100 / (1 + gain / loss.replace(0, np.nan))
    return out.where(~((loss == 0) & (gain > 0)), 100.0)


def day_variance(m: pd.DataFrame) -> pd.Series:
    """Close-to-close variance proxy: overnight gap squared plus Parkinson range variance."""
    gap = np.log(m["open"] / m["close"].shift(1))
    parkinson = np.log(m["high"] / m["low"]) ** 2 / (4 * np.log(2))
    return (gap**2 + parkinson).clip(lower=1e-8)


def build_features(m: pd.DataFrame) -> pd.DataFrame:
    c, o, h, lo = m["close"], m["open"], m["high"], m["low"]
    r1 = np.log(c / c.shift(1))
    f = pd.DataFrame(index=m.index)

    for n in (1, 2, 3, 5, 10, 21, 63):
        f[f"ret_{n}"] = np.log(c / c.shift(n))
    f["gap"] = np.log(o / c.shift(1))
    f["intraday"] = np.log(c / o)
    f["range_pct"] = (h - lo) / c
    f["close_pos"] = ((c - lo) / (h - lo).replace(0, np.nan)).clip(0, 1)

    for n in (20, 50, 200):
        f[f"dist_sma{n}"] = np.log(c / c.rolling(n).mean())
    f["rsi14"] = rsi(c, 14)
    macd = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    f["macd_hist"] = (macd - macd.ewm(span=9, adjust=False).mean()) / c
    f["bb_pctb"] = (c - c.rolling(20).mean()) / (2 * c.rolling(20).std())
    f["dd_252"] = c / c.rolling(TRADING_DAYS, min_periods=60).max() - 1

    sign = np.sign(r1).fillna(0)
    f["streak"] = sign.groupby((sign != sign.shift()).cumsum()).cumsum().clip(-6, 6)

    for n in (5, 10, 21):
        f[f"rv_{n}"] = r1.rolling(n).std() * np.sqrt(TRADING_DAYS)
    dv = day_variance(m)
    f["rv_day_5"] = np.sqrt(dv.rolling(5).mean() * TRADING_DAYS)
    f["rv_day_21"] = np.sqrt(dv.rolling(21).mean() * TRADING_DAYS)
    tr = pd.concat([h - lo, (h - c.shift(1)).abs(), (lo - c.shift(1)).abs()], axis=1).max(axis=1)
    f["atr14_pct"] = tr.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean() / c

    v = m["vix"]
    lv = np.log(v)
    f["vix"] = v
    f["vix_chg_1"] = lv.diff(1)
    f["vix_chg_5"] = lv.diff(5)
    f["vix_z252"] = (lv - lv.rolling(TRADING_DAYS, min_periods=120).mean()) / lv.rolling(TRADING_DAYS, min_periods=120).std()
    f["vix_minus_rv21"] = v / 100 - f["rv_21"]
    f["ret1_vs_implied"] = r1 / (v / 100 / np.sqrt(TRADING_DAYS))

    dow = m.index.dayofweek
    for d in range(5):
        f[f"dow_{d}"] = (dow == d).astype(float)
    return f.replace([np.inf, -np.inf], np.nan)


def build_targets(m: pd.DataFrame, horizon: int = 1) -> pd.DataFrame:
    c = m["close"]
    fwd = np.log(c.shift(-horizon) / c)
    t = pd.DataFrame(index=m.index)
    t["fwd_ret"] = fwd
    t["up"] = (fwd > 0).astype(float).where(fwd.notna())
    t["fwd_var1"] = day_variance(m).shift(-1)
    return t


def prepare_dataset(m: pd.DataFrame, horizon: int = 1) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Aligned (features, targets); rows with an incomplete feature set are dropped."""
    f = build_features(m)
    t = build_targets(m, horizon)
    ok = f.notna().all(axis=1)
    f, t = f[ok], t[ok]
    return f, t

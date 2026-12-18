"""
NIFTY 50 Reversal Price Detector
Educational market-analysis tool. No trade execution or guaranteed predictions.

Data source: Yahoo Finance via yfinance (^NSEI).
Note: Yahoo Finance intraday data can be delayed, incomplete, or unavailable.
"""

import time
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt

SYMBOL = "^NSEI"
INTERVAL = "1m"
PERIOD = "1d"
REFRESH_SECONDS = 300
IST = ZoneInfo("Asia/Kolkata")


def fetch_data():
    df = yf.download(
        SYMBOL, period=PERIOD, interval=INTERVAL,
        auto_adjust=False, progress=False, prepost=False
    )
    if df.empty:
        raise RuntimeError("No market data returned. Check internet/data availability.")

    # yfinance may return MultiIndex columns depending on its version.
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    needed = ["Open", "High", "Low", "Close", "Volume"]
    df = df[needed].copy()
    df = df.dropna(subset=["Open", "High", "Low", "Close"])
    df.index = pd.to_datetime(df.index)
    return df


def calculate_indicators(df):
    d = df.copy()

    # EMA
    d["EMA9"] = d["Close"].ewm(span=9, adjust=False).mean()
    d["EMA21"] = d["Close"].ewm(span=21, adjust=False).mean()

    # RSI (Wilder-style smoothing)
    delta = d["Close"].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1/14, min_periods=14, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1/14, min_periods=14, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    d["RSI"] = 100 - (100 / (1 + rs))
    d["RSI"] = d["RSI"].fillna(50)

    # MACD
    ema12 = d["Close"].ewm(span=12, adjust=False).mean()
    ema26 = d["Close"].ewm(span=26, adjust=False).mean()
    d["MACD"] = ema12 - ema26
    d["MACD_signal"] = d["MACD"].ewm(span=9, adjust=False).mean()
    d["MACD_hist"] = d["MACD"] - d["MACD_signal"]

    # Intraday VWAP, reset each trading date
    typical = (d["High"] + d["Low"] + d["Close"]) / 3
    vol = d["Volume"].fillna(0)
    dates = pd.Series(d.index.date, index=d.index)
    cum_pv = (typical * vol).groupby(dates).cumsum()
    cum_vol = vol.groupby(dates).cumsum().replace(0, np.nan)
    d["VWAP"] = cum_pv / cum_vol

    # Classic pivot levels from the previous completed trading session
    daily = d.resample("1D").agg(
        High=("High", "max"), Low=("Low", "min"), Close=("Close", "last")
    ).dropna()
    daily["P"] = (daily["High"] + daily["Low"] + daily["Close"]) / 3
    daily["R1"] = 2 * daily["P"] - daily["Low"]
    daily["S1"] = 2 * daily["P"] - daily["High"]
    daily["R2"] = daily["P"] + (daily["High"] - daily["Low"])
    daily["S2"] = daily["P"] - (daily["High"] - daily["Low"])
    for col in ["P", "R1", "S1", "R2", "S2"]:
        d[col] = np.nan
        for day in daily.index:
            # Apply only the previous day's completed levels to the next date.
            pass
    daily.index = pd.to_datetime(daily.index).date
    level_map = {}
    dates_sorted = list(daily.index)
    for i in range(1, len(dates_sorted)):
        level_map[dates_sorted[i]] = daily.iloc[i - 1][["P", "R1", "S1", "R2", "S2"]].to_dict()
    for idx in d.index:
        vals = level_map.get(idx.date())
        if vals:
            for col, value in vals.items():
                d.at[idx, col] = value

    return d


def detect_signal(d):
    """Score the latest completed candle using transparent rule-based conditions."""
    last = d.iloc[-1]
    prev = d.iloc[-2]
    bull = 0
    bear = 0
    bull_reasons, bear_reasons = [], []

    # Momentum reversal / oversold recovery
    if prev["RSI"] < 35 and last["RSI"] > prev["RSI"]:
        bull += 2
        bull_reasons.append("RSI recovering from oversold zone")
    if prev["RSI"] > 65 and last["RSI"] < prev["RSI"]:
        bear += 2
        bear_reasons.append("RSI turning down from overbought zone")

    # MACD momentum shift
    if prev["MACD_hist"] <= 0 and last["MACD_hist"] > 0:
        bull += 2
        bull_reasons.append("MACD bullish crossover")
    elif last["MACD_hist"] > prev["MACD_hist"] and last["MACD_hist"] < 0:
        bull += 1
        bull_reasons.append("MACD bearish momentum weakening")

    if prev["MACD_hist"] >= 0 and last["MACD_hist"] < 0:
        bear += 2
        bear_reasons.append("MACD bearish crossover")
    elif last["MACD_hist"] < prev["MACD_hist"] and last["MACD_hist"] > 0:
        bear += 1
        bear_reasons.append("MACD bullish momentum weakening")

    # EMA trend shift
    if last["EMA9"] > last["EMA21"] and prev["EMA9"] <= prev["EMA21"]:
        bull += 2
        bull_reasons.append("EMA 9 crossed above EMA 21")
    if last["EMA9"] < last["EMA21"] and prev["EMA9"] >= prev["EMA21"]:
        bear += 2
        bear_reasons.append("EMA 9 crossed below EMA 21")

    # VWAP reclaim / rejection
    if prev["Close"] <= prev["VWAP"] and last["Close"] > last["VWAP"]:
        bull += 1
        bull_reasons.append("Price reclaimed VWAP")
    if prev["Close"] >= prev["VWAP"] and last["Close"] < last["VWAP"]:
        bear += 1
        bear_reasons.append("Price fell below VWAP")

    # Candle confirmation
    candle_range = max(last["High"] - last["Low"], 0.01)
    close_location = (last["Close"] - last["Low"]) / candle_range
    if last["Close"] > last["Open"] and close_location >= 0.70:
        bull += 1
        bull_reasons.append("Strong bullish candle close")
    if last["Close"] < last["Open"] and close_location <= 0.30:
        bear += 1
        bear_reasons.append("Strong bearish candle close")

    if bull >= 4 and bull >= bear + 2:
        label = "POTENTIAL BULLISH REVERSAL"
        reasons = bull_reasons
        score = bull
    elif bear >= 4 and bear >= bull + 2:
        label = "POTENTIAL BEARISH REVERSAL"
        reasons = bear_reasons
        score = bear
    else:
        label = "NO CONFIRMED REVERSAL"
        reasons = ["Signals are mixed or below the confirmation threshold"]
        score = max(bull, bear)

    return label, score, reasons, bull, bear


def print_report(d):
    last = d.iloc[-1]
    label, score, reasons, bull, bear = detect_signal(d)

    print("\n" + "=" * 72)
    print("NIFTY 50 REVERSAL PRICE DETECTOR | 5-MINUTE")
    print("=" * 72)
    print("Updated:", datetime.now(IST).strftime("%d-%b-%Y %H:%M:%S IST"))
    print(f"Latest candle: {d.index[-1]}")
    print(f"Close:          {last['Close']:,.2f}")
    print(f"RSI(14):        {last['RSI']:.2f}")
    print(f"EMA 9 / 21:     {last['EMA9']:,.2f} / {last['EMA21']:,.2f}")
    print(f"VWAP:           {last['VWAP']:,.2f}")
    print(f"MACD histogram: {last['MACD_hist']:.3f}")

    print("\n--- PREVIOUS SESSION PIVOT LEVELS ---")
    for name in ["S2", "S1", "P", "R1", "R2"]:
        value = last.get(name, np.nan)
        print(f"{name:4}: {value:,.2f}" if pd.notna(value) else f"{name:4}: unavailable")

    print("\n--- REVERSAL ASSESSMENT ---")
    print(label)
    print(f"Bullish score: {bull} | Bearish score: {bear}")
    for reason in reasons:
        print(" •", reason)

    print("\nNote: A signal is a technical condition, not a forecast or trade instruction.")
    print("=" * 72)

    return label


def plot_chart(d, label):
    view = d.tail(100)
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(13, 8), sharex=True,
        gridspec_kw={"height_ratios": [3, 1]}
    )
    ax1.plot(view.index, view["Close"], label="NIFTY Close", linewidth=1.5)
    ax1.plot(view.index, view["EMA9"], label="EMA 9", linewidth=1)
    ax1.plot(view.index, view["EMA21"], label="EMA 21", linewidth=1)
    ax1.plot(view.index, view["VWAP"], label="VWAP", linewidth=1)
    for level, name in [("P", "Pivot"), ("S1", "S1"), ("R1", "R1")]:
        if view[level].notna().any():
            ax1.axhline(view[level].dropna().iloc[-1], linestyle="--",
                        linewidth=0.8, label=name)
    ax1.set_title(f"NIFTY 50 | {label}")
    ax1.set_ylabel("Index value")
    ax1.grid(True, alpha=0.25)
    ax1.legend(loc="best", ncol=3)

    ax2.plot(view.index, view["RSI"], label="RSI 14")
    ax2.axhline(70, linestyle="--", linewidth=0.8)
    ax2.axhline(30, linestyle="--", linewidth=0.8)
    ax2.set_ylim(0, 100)
    ax2.set_ylabel("RSI")
    ax2.grid(True, alpha=0.25)
    plt.tight_layout()
    plt.show()


def main():
    print("Starting NIFTY 50 reversal detector. Press Ctrl+C to stop.")
    while True:
        try:
            data = fetch_data()
            if len(data) < 50:
                raise RuntimeError("Not enough candles yet to calculate indicators.")
            data = calculate_indicators(data)
            label = print_report(data)
            plot_chart(data, label)
        except KeyboardInterrupt:
            print("\nStopped.")
            break
        except Exception as exc:
            print(f"\nUnable to update: {exc}")
            print("Will retry after the refresh interval.")

        print(f"\nNext refresh in {REFRESH_SECONDS // 60} minutes...")
        time.sleep(REFRESH_SECONDS)


if __name__ == "__main__":
    main()

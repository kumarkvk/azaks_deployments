"""
NIFTY 50 Direction Estimator (educational)
Uses recent 5-minute candles and technical indicators to estimate:
UP / DOWN / SIDEWAYS over an approximate next-15-minute horizon.

This is a rule-based signal score, NOT a trained predictive model and NOT a
statistical probability. Yahoo Finance data may be delayed, incomplete, or
unavailable. No orders are placed.
"""

from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd
import yfinance as yf
from ta.momentum import RSIIndicator
from ta.trend import EMAIndicator, MACD, ADXIndicator
from ta.volatility import AverageTrueRange

IST = ZoneInfo("Asia/Kolkata")
TICKER = "^NSEI"       # NIFTY 50 index on Yahoo Finance
INTERVAL = "5m"
PERIOD = "5d"


def get_data() -> pd.DataFrame:
    df = yf.download(
        TICKER,
        period=PERIOD,
        interval=INTERVAL,
        auto_adjust=True,
        progress=False,
        threads=False,
    )

    if df is None or df.empty:
        raise RuntimeError(
            "No candles returned. Check internet access or try again later. "
            "Yahoo Finance may temporarily restrict intraday data."
        )

    # yfinance may return MultiIndex columns depending on its version.
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    required = ["Open", "High", "Low", "Close"]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise RuntimeError(f"Missing required market-data columns: {missing}")

    df = df.copy()
    for col in required:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    if "Volume" not in df.columns:
        df["Volume"] = 0
    df["Volume"] = pd.to_numeric(df["Volume"], errors="coerce").fillna(0)
    df = df.dropna(subset=required)

    if len(df) < 35:
        raise RuntimeError("Not enough 5-minute candles to calculate indicators.")

    return df


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df["EMA9"] = EMAIndicator(df["Close"], window=9).ema_indicator()
    df["EMA21"] = EMAIndicator(df["Close"], window=21).ema_indicator()
    df["RSI14"] = RSIIndicator(df["Close"], window=14).rsi()

    macd = MACD(df["Close"], window_fast=12, window_slow=26, window_sign=9)
    df["MACD"] = macd.macd()
    df["MACD_SIGNAL"] = macd.macd_signal()

    adx = ADXIndicator(df["High"], df["Low"], df["Close"], window=14)
    df["ADX"] = adx.adx()
    df["DI_PLUS"] = adx.adx_pos()
    df["DI_MINUS"] = adx.adx_neg()

    atr = AverageTrueRange(df["High"], df["Low"], df["Close"], window=14)
    df["ATR"] = atr.average_true_range()

    # VWAP is only meaningful if the data feed provides usable volume.
    typical_price = (df["High"] + df["Low"] + df["Close"]) / 3
    if df["Volume"].sum() > 0:
        # Intraday cumulative VWAP, reset each trading date.
        dates = pd.Index(df.index.date)
        pv = typical_price * df["Volume"]
        df["VWAP"] = pv.groupby(dates).cumsum() / df["Volume"].groupby(dates).cumsum().replace(0, pd.NA)
    else:
        df["VWAP"] = pd.NA

    df["MOMENTUM_3"] = df["Close"].pct_change(3) * 100
    return df.dropna(subset=["EMA21", "RSI14", "MACD", "MACD_SIGNAL", "ADX", "DI_PLUS", "DI_MINUS"])


def estimate_direction(df: pd.DataFrame) -> dict:
    last = df.iloc[-1]
    prev = df.iloc[-2]

    score = 0
    signals = []

    def add_signal(name: str, direction: int, detail: str):
        nonlocal score
        if direction:
            score += direction
        signals.append((name, detail, direction))

    add_signal(
        "EMA trend",
        1 if last["EMA9"] > last["EMA21"] else -1,
        "EMA 9 above EMA 21" if last["EMA9"] > last["EMA21"] else "EMA 9 below EMA 21",
    )
    add_signal(
        "Price vs EMA 21",
        1 if last["Close"] > last["EMA21"] else -1,
        "Price above EMA 21" if last["Close"] > last["EMA21"] else "Price below EMA 21",
    )

    rsi = float(last["RSI14"])
    if rsi >= 55:
        add_signal("RSI", 1, f"RSI {rsi:.1f}: positive momentum")
    elif rsi <= 45:
        add_signal("RSI", -1, f"RSI {rsi:.1f}: negative momentum")
    else:
        add_signal("RSI", 0, f"RSI {rsi:.1f}: neutral zone")

    add_signal(
        "MACD",
        1 if last["MACD"] > last["MACD_SIGNAL"] else -1,
        "MACD above signal" if last["MACD"] > last["MACD_SIGNAL"] else "MACD below signal",
    )

    adx_value = float(last["ADX"])
    if adx_value >= 20:
        di_direction = 1 if last["DI_PLUS"] > last["DI_MINUS"] else -1
        add_signal(
            "Trend strength / DI",
            di_direction,
            f"ADX {adx_value:.1f}: trend present; " +
            ("+DI above -DI" if di_direction > 0 else "-DI above +DI"),
        )
    else:
        add_signal("Trend strength", 0, f"ADX {adx_value:.1f}: weak trend; sideways risk")

    vwap_value = last.get("VWAP")
    if pd.notna(vwap_value):
        add_signal(
            "VWAP",
            1 if last["Close"] > vwap_value else -1,
            "Price above VWAP" if last["Close"] > vwap_value else "Price below VWAP",
        )
    else:
        signals.append(("VWAP", "Unavailable: index volume missing/zero", 0))

    momentum = float(last["MOMENTUM_3"]) if pd.notna(last["MOMENTUM_3"]) else 0.0
    if momentum > 0.05:
        add_signal("3-candle momentum", 1, f"+{momentum:.3f}% over 15 minutes")
    elif momentum < -0.05:
        add_signal("3-candle momentum", -1, f"{momentum:.3f}% over 15 minutes")
    else:
        add_signal("3-candle momentum", 0, f"{momentum:.3f}%: flat")

    active = sum(1 for _, _, direction in signals if direction != 0)
    score_strength = abs(score)

    # This threshold intentionally favours neutral when signals disagree.
    if adx_value < 15 or score_strength <= 1:
        direction = "SIDEWAYS"
    elif score >= 3:
        direction = "UP"
    elif score <= -3:
        direction = "DOWN"
    else:
        direction = "SIDEWAYS"

    # Agreement score, explicitly not a probability of the market moving.
    agreement = (score_strength / max(active, 1)) * 100

    return {
        "direction": direction,
        "score": score,
        "active_signals": active,
        "agreement": agreement,
        "signals": signals,
        "last": last,
        "previous": prev,
    }


def main():
    print("\nFetching NIFTY 50 5-minute candles...\n")
    data = add_indicators(get_data())
    result = estimate_direction(data)
    last = result["last"]

    print("=" * 68)
    print("NIFTY 50 DIRECTION ESTIMATOR | APPROX. NEXT 15 MINUTES")
    print("=" * 68)
    print(f"Latest candle : {data.index[-1]}")
    print(f"Spot / close  : {last['Close']:,.2f}")
    print(f"EMA 9 / 21    : {last['EMA9']:,.2f} / {last['EMA21']:,.2f}")
    print(f"RSI (14)      : {last['RSI14']:.2f}")
    print(f"MACD          : {last['MACD']:.3f} | Signal: {last['MACD_SIGNAL']:.3f}")
    print(f"ADX (14)      : {last['ADX']:.2f}")
    print(f"ATR (14)      : {last['ATR']:.2f}")
    if pd.notna(last.get("VWAP")):
        print(f"VWAP          : {last['VWAP']:,.2f}")
    else:
        print("VWAP          : unavailable (index volume missing/zero)")

    print("\nSIGNAL BREAKDOWN")
    print("-" * 68)
    for name, detail, direction in result["signals"]:
        marker = "BULLISH" if direction > 0 else "BEARISH" if direction < 0 else "NEUTRAL"
        print(f"{name:<24} {marker:<9} {detail}")

    print("\n" + "=" * 68)
    print(f"ESTIMATED DIRECTION : {result['direction']}")
    print(f"Signal score        : {result['score']:+d}")
    print(f"Signal agreement    : {result['agreement']:.0f}% (NOT prediction probability)")
    print("=" * 68)
    print(
        "\nImportant: This is a simple indicator-based estimate, not a reliable "
        "forecast. Signals can reverse quickly, especially in sideways markets. "
        "Do not use this output alone to make financial decisions."
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\nERROR: {exc}")
        print("Check your internet connection, package installation, and data availability.")

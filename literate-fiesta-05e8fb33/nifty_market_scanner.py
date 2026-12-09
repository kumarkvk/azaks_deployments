
import os
import time
import warnings
import requests
import numpy as np
import pandas as pd
import yfinance as yf

from datetime import datetime

warnings.filterwarnings("ignore")

# -----------------------------------------
# CONFIGURATION
# -----------------------------------------

INDEX_URLS = {
    "NIFTY50": "https://nsearchives.nseindia.com/content/indices/ind_nifty50list.csv",
    "NIFTY100": "https://nsearchives.nseindia.com/content/indices/ind_nifty100list.csv",
    "NIFTY200": "https://nsearchives.nseindia.com/content/indices/ind_nifty200list.csv"
}

OUTPUT_DIR = "market_scanner_output"

LOOKBACK = 20
VOLUME_MULTIPLIER = 1.5
BREAKOUT_LOOKBACK = 10
RETEST_TOLERANCE = 0.02

os.makedirs(OUTPUT_DIR, exist_ok=True)


# -----------------------------------------
# 1. GET INDEX CONSTITUENTS
# -----------------------------------------

def get_constituents():

    stocks = {}

    headers = {
        "User-Agent": "Mozilla/5.0",
        "Accept": "text/csv,*/*",
        "Referer": "https://www.nseindia.com/"
    }

    for index, url in INDEX_URLS.items():

        try:
            response = requests.get(
                url, headers=headers, timeout=20
            )
            response.raise_for_status()

            from io import StringIO

            df = pd.read_csv(StringIO(response.text))

            if "Symbol" not in df.columns:
                raise ValueError("Symbol column missing")

            symbols = (
                df["Symbol"]
                .dropna()
                .astype(str)
                .str.strip()
                .tolist()
            )

            for symbol in symbols:
                stocks.setdefault(symbol, []).append(index)

            print(f"{index}: {len(symbols)} stocks loaded")

        except Exception as e:
            print(f"Could not load {index}: {e}")

    if not stocks:
        raise RuntimeError(
            "Could not download index constituents. "
            "Check internet access or NSE availability."
        )

    return stocks


# -----------------------------------------
# 2. DOWNLOAD STOCK DATA
# -----------------------------------------

def get_stock_data(symbol):

    ticker = symbol + ".NS"

    try:
        df = yf.download(
            ticker,
            period="1y",
            interval="1d",
            auto_adjust=False,
            progress=False,
            threads=False
        )

        if df.empty:
            return None

        # Handle Yahoo Finance MultiIndex columns
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

        required = ["Open", "High", "Low", "Close", "Volume"]

        if not all(col in df.columns for col in required):
            return None

        df = df[required].copy()

        df = df.dropna()
        df = df[df["Volume"] > 0]

        if len(df) < 60:
            return None

        return df

    except Exception as e:
        print(f"Data error {symbol}: {e}")
        return None


# -----------------------------------------
# 3. CALCULATE INDICATORS
# -----------------------------------------

def calculate_indicators(df):

    df = df.copy()

    df["SMA20"] = df["Close"].rolling(20).mean()
    df["SMA50"] = df["Close"].rolling(50).mean()
    df["SMA200"] = df["Close"].rolling(200).mean()

    # RSI 14
    delta = df["Close"].diff()

    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(
        alpha=1/14, min_periods=14, adjust=False
    ).mean()

    avg_loss = loss.ewm(
        alpha=1/14, min_periods=14, adjust=False
    ).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)

    df["RSI"] = 100 - (100 / (1 + rs))

    # Volume analysis
    df["AVG_VOLUME"] = df["Volume"].rolling(20).mean()

    df["REL_VOLUME"] = (
        df["Volume"] / df["AVG_VOLUME"]
    )

    # Previous 20-day resistance
    df["PREV_20_HIGH"] = (
        df["High"].shift(1).rolling(20).max()
    )

    # Daily candle strength
    day_range = (df["High"] - df["Low"]).replace(0, np.nan)

    df["CLOSE_POSITION"] = (
        (df["Close"] - df["Low"]) / day_range
    )

    df["DISTANCE_HIGH"] = (
        (df["High"] - df["Close"]) / df["High"] * 100
    )

    df["DAILY_CHANGE"] = df["Close"].pct_change() * 100

    # Fresh breakout
    df["BREAKOUT"] = (
        (df["Close"] > df["PREV_20_HIGH"]) &
        (df["Close"].shift(1) <= df["PREV_20_HIGH"].shift(1))
    )

    return df


# -----------------------------------------
# 4. IDENTIFY SIGNALS
# -----------------------------------------

def scan_stock(symbol, indices, df):

    df = calculate_indicators(df)

    today = df.iloc[-1]
    previous = df.iloc[-2]

    result = {
        "Stock": symbol,
        "Indices": ", ".join(indices),
        "Date": df.index[-1].strftime("%Y-%m-%d"),
        "Close": round(today["Close"], 2),
        "Change %": round(today["DAILY_CHANGE"], 2),
        "Day High": round(today["High"], 2),
        "Day Low": round(today["Low"], 2),
        "RSI": round(today["RSI"], 2),
        "Volume": int(today["Volume"]),
        "Avg Volume": int(today["AVG_VOLUME"]),
        "Relative Volume": round(today["REL_VOLUME"], 2),
        "SMA20": round(today["SMA20"], 2),
        "SMA50": round(today["SMA50"], 2),
        "SMA200": round(today["SMA200"], 2),
        "Close Position": round(today["CLOSE_POSITION"], 2),
        "Distance from High %": round(
            today["DISTANCE_HIGH"], 2
        )
    }

    signals = {}

    # A. FRESH BREAKOUT
    signals["Fresh_Breakouts"] = bool(
        today["BREAKOUT"]
    )

    # B. BREAKOUT RETEST
    # Find a previous breakout within the last 10 sessions.
    recent = df.iloc[-(BREAKOUT_LOOKBACK + 1):-1]

    breakout_rows = recent[recent["BREAKOUT"]]

    retest = False

    if not breakout_rows.empty:

        breakout = breakout_rows.iloc[-1]

        resistance = breakout["PREV_20_HIGH"]

        if pd.notna(resistance):

            near_resistance = (
                today["Low"] <= resistance * (1 + RETEST_TOLERANCE)
                and
                today["Close"] >= resistance * (1 - RETEST_TOLERANCE)
            )

            bullish_confirmation = (
                today["Close"] > today["Open"]
            )

            retest = bool(
                near_resistance and bullish_confirmation
            )

            result["Retest Level"] = round(resistance, 2)
            result["Breakout Date"] = (
                breakout_rows.index[-1].strftime("%Y-%m-%d")
            )

    signals["Breakout_Retests"] = retest

    # C. STRONG CLOSING NEAR DAY HIGH
    strong_close = (
        today["DAILY_CHANGE"] > 0
        and today["CLOSE_POSITION"] >= 0.80
        and today["DISTANCE_HIGH"] <= 1.5
    )

    signals["Strong_Closing"] = bool(strong_close)

    # D. HIGH VOLUME WITH POSITIVE PRICE MOVEMENT
    high_volume = (
        today["REL_VOLUME"] >= VOLUME_MULTIPLIER
        and today["DAILY_CHANGE"] > 0
    )

    signals["High_Volume"] = bool(high_volume)

    # Additional trend context
    result["Above SMA20"] = bool(
        today["Close"] > today["SMA20"]
    )

    result["Above SMA50"] = bool(
        today["Close"] > today["SMA50"]
    )

    result["Above SMA200"] = bool(
        today["Close"] > today["SMA200"]
    )

    return result, signals


# -----------------------------------------
# 5. MAIN SCANNER
# -----------------------------------------

def main():

    print("\n====================================")
    print(" NIFTY AFTER MARKET STOCK SCANNER")
    print("====================================\n")

    constituents = get_constituents()

    print(f"\nTotal unique stocks: {len(constituents)}")

    reports = {
        "Fresh_Breakouts": [],
        "Breakout_Retests": [],
        "Strong_Closing": [],
        "High_Volume": []
    }

    all_stocks = []

    for count, (symbol, indices) in enumerate(
        constituents.items(), start=1
    ):

        print(
            f"[{count}/{len(constituents)}] "
            f"Scanning {symbol}"
        )

        df = get_stock_data(symbol)

        if df is None:
            continue

        try:
            result, signals = scan_stock(
                symbol, indices, df
            )

            all_stocks.append(result)

            for category, matched in signals.items():

                if matched:
                    reports[category].append(result)

        except Exception as e:
            print(f"Analysis error {symbol}: {e}")

        # Avoid sending requests too quickly
        time.sleep(0.15)

    # -------------------------------------
    # 6. EXPORT RESULTS
    # -------------------------------------

    excel_path = os.path.join(
        OUTPUT_DIR,
        "NIFTY_After_Market_Scanner.xlsx"
    )

    with pd.ExcelWriter(
        excel_path, engine="openpyxl"
    ) as writer:

        pd.DataFrame(all_stocks).to_excel(
            writer,
            sheet_name="All_Stocks",
            index=False
        )

        for category, records in reports.items():

            report_df = pd.DataFrame(records)

            if not report_df.empty:
                report_df = report_df.sort_values(
                    by="Relative Volume",
                    ascending=False
                )

            report_df.to_excel(
                writer,
                sheet_name=category[:31],
                index=False
            )

            csv_path = os.path.join(
                OUTPUT_DIR,
                category + ".csv"
            )

            report_df.to_csv(csv_path, index=False)

    print("\n====================================")
    print(" SCAN COMPLETED")
    print("====================================")

    for category, records in reports.items():
        print(f"{category}: {len(records)} stocks")

    print(f"\nExcel Report: {excel_path}")


if __name__ == "__main__":
    main()
"""
NSE Technical Analysis Pro
Educational market-analysis tool. It does not place orders or provide personalized
investment advice.

Install:
    python -m pip install yfinance pandas numpy matplotlib ta

Examples:
    python stock_analyzer_pro.py AKUMS --period 1y
    python stock_analyzer_pro.py TCS.NS --period 6mo
    python stock_analyzer_pro.py ^NSEI --period 1y
    python stock_analyzer_pro.py RELIANCE --period 5d --interval 15m
"""

import argparse
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yfinance as yf
from ta.momentum import RSIIndicator
from ta.trend import ADXIndicator, MACD
from ta.volatility import AverageTrueRange, BollingerBands

warnings.filterwarnings("ignore", category=FutureWarning)


class StockAnalyzer:
    REQUIRED_COLUMNS = ["Open", "High", "Low", "Close", "Volume"]

    def __init__(self, symbol, period="1y", interval="1d"):
        self.symbol = symbol
        self.period = period
        self.interval = interval
        self.data = self.fetch_data()

    @staticmethod
    def _to_series(value):
        """Convert a one-column yfinance result to a numeric Series."""
        if isinstance(value, pd.DataFrame):
            value = value.iloc[:, 0]
        return pd.to_numeric(value, errors="coerce")

    def fetch_data(self):
        print(f"Fetching {self.symbol} ({self.period}, {self.interval})...")
        try:
            raw = yf.download(
                self.symbol,
                period=self.period,
                interval=self.interval,
                auto_adjust=True,
                progress=False,
                threads=False,
            )
            if raw is None or raw.empty:
                print("No data returned. Check the ticker, period and interval.")
                return None

            # yfinance may return MultiIndex columns, even for one ticker.
            if isinstance(raw.columns, pd.MultiIndex):
                ticker_level = None
                for level in range(raw.columns.nlevels):
                    values = raw.columns.get_level_values(level)
                    if self.symbol in values:
                        ticker_level = level
                        break
                if ticker_level is not None:
                    raw = raw.xs(self.symbol, axis=1, level=ticker_level)
                if isinstance(raw.columns, pd.MultiIndex):
                    raw.columns = raw.columns.get_level_values(0)

            raw = raw.loc[:, ~raw.columns.duplicated()].copy()
            missing = [c for c in self.REQUIRED_COLUMNS if c not in raw.columns]
            if missing:
                print(f"Missing required Yahoo Finance columns: {missing}")
                return None

            for col in self.REQUIRED_COLUMNS:
                raw[col] = self._to_series(raw[col])

            raw = raw.dropna(subset=["Open", "High", "Low", "Close"])
            raw["Volume"] = raw["Volume"].fillna(0)
            if len(raw) < 30:
                print(f"Only {len(raw)} data rows returned; at least 30 are needed.")
                return None

            print(f"Loaded {len(raw)} rows.")
            return raw

        except Exception as exc:
            print(f"Download failed: {exc}")
            return None

    def calculate_indicators(self):
        if self.data is None:
            return None

        df = self.data.copy()
        close, high, low, volume = df["Close"], df["High"], df["Low"], df["Volume"]

        # Trend and moving averages
        for window in (20, 50, 200):
            df[f"SMA_{window}"] = close.rolling(window).mean()
        for window in (9, 21, 12, 26):
            df[f"EMA_{window}"] = close.ewm(span=window, adjust=False).mean()

        # Momentum
        df["RSI"] = RSIIndicator(close=close, window=14).rsi()
        macd = MACD(close=close, window_slow=26, window_fast=12, window_sign=9)
        df["MACD"] = macd.macd()
        df["MACD_Signal"] = macd.macd_signal()
        df["MACD_Hist"] = macd.macd_diff()

        # Trend strength and direction
        adx = ADXIndicator(high=high, low=low, close=close, window=14, fillna=False)
        df["ADX"] = adx.adx()
        df["+DI"] = adx.adx_pos()
        df["-DI"] = adx.adx_neg()

        # Volatility
        bb = BollingerBands(close=close, window=20, window_dev=2)
        df["BB_Upper"] = bb.bollinger_hband()
        df["BB_Middle"] = bb.bollinger_mavg()
        df["BB_Lower"] = bb.bollinger_lband()
        atr = AverageTrueRange(high=high, low=low, close=close, window=14)
        df["ATR"] = atr.average_true_range()
        df["ATR_Pct"] = (df["ATR"] / close) * 100

        # Volume confirmation
        df["Volume_MA20"] = volume.rolling(20).mean()
        df["Relative_Volume"] = volume / df["Volume_MA20"].replace(0, np.nan)

        # Support/resistance: previous 20 completed bars, excluding current bar.
        df["Support_20"] = low.rolling(20).min().shift(1)
        df["Resistance_20"] = high.rolling(20).max().shift(1)

        # Potential divergence: new 20-bar price extreme not confirmed by RSI.
        prior_price_high = close.shift(1).rolling(20).max()
        prior_price_low = close.shift(1).rolling(20).min()
        prior_rsi_high = df["RSI"].shift(1).rolling(20).max()
        prior_rsi_low = df["RSI"].shift(1).rolling(20).min()
        df["Bearish_Divergence"] = (close > prior_price_high) & (df["RSI"] < prior_rsi_high)
        df["Bullish_Divergence"] = (close < prior_price_low) & (df["RSI"] > prior_rsi_low)

        # Session VWAP is meaningful on intraday bars. Daily bars cannot provide
        # a true intraday VWAP, so do not present a misleading multi-day value.
        intraday = self.interval.endswith("m") or self.interval.endswith("h")
        if intraday and volume.sum() > 0:
            typical_price = (high + low + close) / 3
            dates = pd.Index(df.index.date)
            pv = typical_price * volume
            df["VWAP"] = pv.groupby(dates).cumsum() / volume.groupby(dates).cumsum().replace(0, np.nan)
        else:
            df["VWAP"] = np.nan

        return df

    @staticmethod
    def _valid(value):
        return pd.notna(value) and np.isfinite(float(value))

    def score_signals(self, df):
        """Create a transparent weighted score; this is a research aid, not a forecast."""
        latest = df.iloc[-1]
        score = 0
        details = []

        def add(label, points, explanation):
            nonlocal score
            score += points
            details.append((label, points, explanation))

        # Trend: maximum +/-45
        if self._valid(latest["SMA_50"]):
            if latest["Close"] > latest["SMA_50"]:
                add("Price vs SMA 50", 20, "Price is above the 50-period average")
            else:
                add("Price vs SMA 50", -20, "Price is below the 50-period average")
        if self._valid(latest["SMA_20"]) and self._valid(latest["SMA_50"]):
            if latest["SMA_20"] > latest["SMA_50"]:
                add("SMA 20 vs SMA 50", 15, "Shorter average is above longer average")
            else:
                add("SMA 20 vs SMA 50", -15, "Shorter average is below longer average")
        if self._valid(latest["SMA_200"]):
            if latest["SMA_50"] > latest["SMA_200"]:
                add("SMA 50 vs SMA 200", 10, "Medium-term trend is above long-term trend")
            else:
                add("SMA 50 vs SMA 200", -10, "Medium-term trend is below long-term trend")

        # Momentum: maximum +/-25
        if self._valid(latest["MACD"]) and self._valid(latest["MACD_Signal"]):
            if latest["MACD"] > latest["MACD_Signal"]:
                add("MACD", 15, "MACD is above its signal line")
            else:
                add("MACD", -15, "MACD is below its signal line")
        rsi = latest["RSI"]
        if self._valid(rsi):
            if 50 <= rsi <= 70:
                add("RSI", 10, "Positive momentum without an overbought reading")
            elif 70 < rsi <= 80:
                add("RSI", 4, "Strong momentum; extended/overbought zone")
            elif rsi > 80:
                add("RSI", -5, "Very extended momentum; caution")
            elif rsi < 30:
                add("RSI", -2, "Oversold; a reversal is not confirmed")
            elif rsi < 40:
                add("RSI", -10, "Weak momentum")
            else:
                add("RSI", 0, "Momentum is broadly neutral")

        # ADX confirms strength; DI determines direction.
        if self._valid(latest["ADX"]) and latest["ADX"] >= 20:
            if latest["+DI"] > latest["-DI"]:
                add("ADX / Direction", 10, f"Trend strength {latest['ADX']:.1f}; +DI leads")
            else:
                add("ADX / Direction", -10, f"Trend strength {latest['ADX']:.1f}; -DI leads")
        elif self._valid(latest["ADX"]):
            add("ADX", 0, f"ADX {latest['ADX']:.1f}: trend strength is weak")

        # Volume only contributes when it is unusually high and direction is clear.
        rel_vol = latest["Relative_Volume"]
        daily_change = df["Close"].pct_change().iloc[-1]
        if self._valid(rel_vol) and rel_vol >= 1.5:
            if daily_change > 0:
                add("Relative volume", 10, f"{rel_vol:.2f}x average volume on an up bar")
            elif daily_change < 0:
                add("Relative volume", -10, f"{rel_vol:.2f}x average volume on a down bar")

        # Bollinger location is a modest trend input, not an automatic contrarian signal.
        if self._valid(latest["BB_Middle"]):
            if latest["Close"] > latest["BB_Middle"] and latest["Close"] <= latest["BB_Upper"]:
                add("Bollinger position", 5, "Price is in the upper half of the bands")
            elif latest["Close"] < latest["BB_Middle"] and latest["Close"] >= latest["BB_Lower"]:
                add("Bollinger position", -5, "Price is in the lower half of the bands")

        score = int(max(-100, min(100, score)))
        if score >= 40:
            label = "Bullish alignment"
        elif score >= 15:
            label = "Moderately bullish"
        elif score <= -40:
            label = "Bearish alignment"
        elif score <= -15:
            label = "Moderately bearish"
        else:
            label = "Mixed / neutral"

        return score, label, details

    def _latest_context(self, df):
        latest = df.iloc[-1]
        rsi = latest["RSI"]
        if not self._valid(rsi):
            rsi_text = "Not available"
        elif rsi > 70:
            rsi_text = f"{rsi:.1f} (overbought zone; not an automatic sell)"
        elif rsi < 30:
            rsi_text = f"{rsi:.1f} (oversold zone; reversal not confirmed)"
        else:
            rsi_text = f"{rsi:.1f} (neutral/normal range)"

        if self._valid(latest["ADX"]):
            strength = "strong" if latest["ADX"] >= 25 else ("developing" if latest["ADX"] >= 20 else "weak")
            adx_text = f"{latest['ADX']:.1f} ({strength})"
        else:
            adx_text = "Not available"

        if self._valid(latest["Relative_Volume"]):
            volume_text = f"{latest['Relative_Volume']:.2f}x 20-bar average"
        else:
            volume_text = "Not available"

        if self._valid(latest["VWAP"]):
            vwap_text = f"₹{latest['VWAP']:.2f} ({'above' if latest['Close'] > latest['VWAP'] else 'below'} VWAP)"
        else:
            vwap_text = "Not available for daily/weekly/monthly bars"

        return rsi_text, adx_text, volume_text, vwap_text

    def generate_report(self, df=None):
        df = df if df is not None else self.calculate_indicators()
        if df is None or df.empty:
            print("No analysis available.")
            return

        latest = df.iloc[-1]
        score, label, details = self.score_signals(df)
        rsi_text, adx_text, volume_text, vwap_text = self._latest_context(df)

        first_close = df["Close"].dropna().iloc[0]
        period_return = (latest["Close"] / first_close - 1) * 100
        day_return = df["Close"].pct_change().iloc[-1] * 100

        print("\n" + "=" * 76)
        print(f"TECHNICAL ANALYSIS REPORT: {self.symbol}")
        print("=" * 76)
        print(f"Latest bar: {df.index[-1]}")
        print("\nPRICE")
        print(f"  Close:             ₹{latest['Close']:.2f}")
        print(f"  Open / High / Low: ₹{latest['Open']:.2f} / ₹{latest['High']:.2f} / ₹{latest['Low']:.2f}")
        print(f"  Latest bar change: {day_return:+.2f}%")
        print(f"  Period return:     {period_return:+.2f}% ({self.period})")

        print("\nTREND")
        for col in ("SMA_20", "SMA_50", "SMA_200", "EMA_9", "EMA_21"):
            if self._valid(latest[col]):
                print(f"  {col.replace('_', ' '):18} ₹{latest[col]:.2f}")
        print(f"  ADX:               {adx_text}")
        if self._valid(latest["+DI"]) and self._valid(latest["-DI"]):
            print(f"  +DI / -DI:         {latest['+DI']:.1f} / {latest['-DI']:.1f}")

        print("\nMOMENTUM & VOLATILITY")
        print(f"  RSI (14):          {rsi_text}")
        if self._valid(latest["MACD"]):
            print(f"  MACD / Signal:     {latest['MACD']:.3f} / {latest['MACD_Signal']:.3f}")
        if self._valid(latest["ATR_Pct"]):
            print(f"  ATR (14):          ₹{latest['ATR']:.2f} ({latest['ATR_Pct']:.2f}% of price)")
        if self._valid(latest["BB_Upper"]):
            band_note = "above upper band" if latest["Close"] > latest["BB_Upper"] else (
                "below lower band" if latest["Close"] < latest["BB_Lower"] else "inside bands"
            )
            print(f"  Bollinger Bands:   {band_note}")
        print(f"  VWAP:              {vwap_text}")

        print("\nVOLUME & PRICE LEVELS")
        print(f"  Relative volume:   {volume_text}")
        if self._valid(latest["Support_20"]):
            print(f"  20-bar support:    ₹{latest['Support_20']:.2f}")
        if self._valid(latest["Resistance_20"]):
            print(f"  20-bar resistance: ₹{latest['Resistance_20']:.2f}")

        divergence = []
        if bool(latest["Bearish_Divergence"]):
            divergence.append("possible bearish RSI divergence")
        if bool(latest["Bullish_Divergence"]):
            divergence.append("possible bullish RSI divergence")
        print("  RSI divergence:    " + (", ".join(divergence) if divergence else "no simple 20-bar divergence detected"))

        print("\nCOMBINED INDICATOR SCORE")
        print(f"  Score: {score:+d} / 100")
        print(f"  Reading: {label}")
        for name, points, reason in details:
            print(f"  {name:23} {points:+4d}  {reason}")

        print("\nIMPORTANT")
        print("  This is a rules-based indicator summary, not a prediction or trade instruction.")
        print("  Scores are heuristic and should be tested with historical data before use.")
        print("=" * 76)

    def plot_analysis(self, df=None, save=True):
        df = df if df is not None else self.calculate_indicators()
        if df is None or df.empty:
            return None

        chart = df.tail(150)
        fig, axes = plt.subplots(4, 1, figsize=(15, 13), sharex=True,
                                 gridspec_kw={"height_ratios": [3, 1, 1, 1]})

        ax = axes[0]
        ax.plot(chart.index, chart["Close"], label="Close", linewidth=1.8)
        for col, label in (("SMA_20", "SMA 20"), ("SMA_50", "SMA 50"),
                           ("SMA_200", "SMA 200"), ("BB_Upper", "BB upper"),
                           ("BB_Lower", "BB lower")):
            ax.plot(chart.index, chart[col], label=label, linewidth=1, alpha=0.8)
        ax.set_title(f"{self.symbol} — price, moving averages and Bollinger Bands")
        ax.set_ylabel("Price (₹)")
        ax.legend(loc="best", ncol=3)
        ax.grid(True, alpha=0.25)

        axes[1].plot(chart.index, chart["RSI"], label="RSI 14")
        axes[1].axhline(70, linestyle="--", alpha=0.6)
        axes[1].axhline(50, linestyle=":", alpha=0.6)
        axes[1].axhline(30, linestyle="--", alpha=0.6)
        axes[1].set_ylim(0, 100)
        axes[1].set_ylabel("RSI")
        axes[1].legend(loc="upper left")
        axes[1].grid(True, alpha=0.25)

        axes[2].plot(chart.index, chart["MACD"], label="MACD")
        axes[2].plot(chart.index, chart["MACD_Signal"], label="Signal")
        axes[2].bar(chart.index, chart["MACD_Hist"], label="Histogram", alpha=0.3)
        axes[2].set_ylabel("MACD")
        axes[2].legend(loc="upper left")
        axes[2].grid(True, alpha=0.25)

        axes[3].bar(chart.index, chart["Volume"], label="Volume", alpha=0.45)
        axes[3].plot(chart.index, chart["Volume_MA20"], label="Volume MA 20", linewidth=1.2)
        axes[3].set_ylabel("Volume")
        axes[3].legend(loc="upper left")
        axes[3].grid(True, alpha=0.25)

        fig.tight_layout()
        if save:
            filename = f"{self.symbol.replace('^', '').replace('.', '_')}_analysis.png"
            fig.savefig(filename, dpi=160, bbox_inches="tight")
            print(f"\nChart saved: {Path(filename).resolve()}")
        return fig


def normalize_symbol(symbol):
    symbol = symbol.strip().upper()
    if not symbol.startswith("^") and "." not in symbol:
        symbol += ".NS"
    return symbol


def main():
    parser = argparse.ArgumentParser(
        description="NSE technical analysis with trend, momentum, ADX, volume and score"
    )
    parser.add_argument("symbol", nargs="?", default="^NSEI",
                        help="Ticker, e.g. AKUMS, TCS.NS, ^NSEI")
    parser.add_argument("--period", default="1y",
                        help="Yahoo period, e.g. 3mo, 6mo, 1y, 2y")
    parser.add_argument("--interval", default="1d",
                        help="Bar interval: 1d, 1wk, 1mo, 5m, 15m, 30m, 60m")
    parser.add_argument("--no-chart", action="store_true",
                        help="Print report without opening/saving a chart")
    args = parser.parse_args()

    symbol = normalize_symbol(args.symbol)
    analyzer = StockAnalyzer(symbol, period=args.period, interval=args.interval)
    if analyzer.data is None:
        raise SystemExit(1)

    df = analyzer.calculate_indicators()
    if df is None:
        raise SystemExit(1)

    analyzer.generate_report(df)
    if not args.no_chart:
        analyzer.plot_analysis(df)
        plt.show()


if __name__ == "__main__":
    main()

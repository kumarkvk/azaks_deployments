"""
NIFTY 50 Reversal Dashboard
Educational market-analysis dashboard. It does not place trades or predict with certainty.

Data source: Yahoo Finance (^NSEI) through yfinance.
Yahoo Finance intraday data may be delayed, incomplete, or unavailable.
"""

from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from streamlit_autorefresh import st_autorefresh
import yfinance as yf

IST = ZoneInfo("Asia/Kolkata")
SYMBOL = "^NSEI"

st.set_page_config(
    page_title="NIFTY 50 Reversal Dashboard",
    page_icon="📈",
    layout="wide",
)

st.title("📈 NIFTY 50 Reversal Dashboard")
st.caption("5-minute technical analysis • Educational use only • No trade execution")

with st.sidebar:
    st.header("Dashboard settings")
    refresh_seconds = st.selectbox(
        "Auto-refresh interval",
        [60, 180, 300, 600],
        index=2,
        format_func=lambda x: f"{x // 60} minute(s)" if x >= 60 else f"{x} seconds",
    )
    candle_count = st.slider("Candles to display", 30, 150, 75, 5)
    st.caption("Data: Yahoo Finance (^NSEI). Intraday availability and timing are not guaranteed.")

@st.cache_data(ttl=60, show_spinner=False)
def fetch_data():
    df = yf.download(
        SYMBOL,
        period="5d",
        interval="5m",
        auto_adjust=False,
        progress=False,
        prepost=False,
    )
    if df.empty:
        raise RuntimeError("Yahoo Finance returned no data. Try again during market hours.")

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    cols = ["Open", "High", "Low", "Close", "Volume"]
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise RuntimeError(f"Missing columns from data source: {missing}")

    df = df[cols].copy().dropna(subset=["Open", "High", "Low", "Close"])
    df.index = pd.to_datetime(df.index)
    return df


def add_indicators(df):
    d = df.copy()
    close = d["Close"].astype(float)

    d["EMA9"] = close.ewm(span=9, adjust=False).mean()
    d["EMA21"] = close.ewm(span=21, adjust=False).mean()

    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    d["RSI"] = (100 - 100 / (1 + rs)).fillna(50)

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    d["MACD"] = ema12 - ema26
    d["MACD_Signal"] = d["MACD"].ewm(span=9, adjust=False).mean()
    d["MACD_Hist"] = d["MACD"] - d["MACD_Signal"]

    # NIFTY spot index commonly has no meaningful traded volume.
    # Calculate VWAP only if actual non-zero volume is present.
    volume = pd.to_numeric(d["Volume"], errors="coerce").fillna(0)
    d["VWAP"] = np.nan
    if (volume > 0).any():
        typical = (d["High"] + d["Low"] + d["Close"]) / 3
        day_key = pd.Series(d.index.date, index=d.index)
        pv = (typical * volume).groupby(day_key).cumsum()
        vv = volume.groupby(day_key).cumsum().replace(0, np.nan)
        d["VWAP"] = pv / vv

    # Previous completed session's classic pivot levels.
    daily = d.resample("1D").agg(
        High=("High", "max"),
        Low=("Low", "min"),
        Close=("Close", "last"),
    ).dropna()
    daily["P"] = (daily["High"] + daily["Low"] + daily["Close"]) / 3
    daily["R1"] = 2 * daily["P"] - daily["Low"]
    daily["S1"] = 2 * daily["P"] - daily["High"]
    daily["R2"] = daily["P"] + (daily["High"] - daily["Low"])
    daily["S2"] = daily["P"] - (daily["High"] - daily["Low"])

    for col in ["P", "R1", "S1", "R2", "S2"]:
        d[col] = np.nan

    daily_dates = list(daily.index.date)
    for i in range(1, len(daily_dates)):
        current_date = daily_dates[i]
        previous_levels = daily.iloc[i - 1][["P", "R1", "S1", "R2", "S2"]]
        mask = np.array([x.date() == current_date for x in d.index])
        d.loc[mask, ["P", "R1", "S1", "R2", "S2"]] = previous_levels.values

    return d


def assess_reversal(d):
    last, prev = d.iloc[-1], d.iloc[-2]
    bullish, bearish = 0, 0
    bull_reasons, bear_reasons = [], []

    if prev["RSI"] < 35 and last["RSI"] > prev["RSI"]:
        bullish += 2
        bull_reasons.append("RSI recovering from below 35")
    if prev["RSI"] > 65 and last["RSI"] < prev["RSI"]:
        bearish += 2
        bear_reasons.append("RSI turning down from above 65")

    if prev["MACD_Hist"] <= 0 < last["MACD_Hist"]:
        bullish += 2
        bull_reasons.append("MACD histogram crossed positive")
    elif last["MACD_Hist"] > prev["MACD_Hist"] and last["MACD_Hist"] < 0:
        bullish += 1
        bull_reasons.append("Bearish MACD momentum weakening")

    if prev["MACD_Hist"] >= 0 > last["MACD_Hist"]:
        bearish += 2
        bear_reasons.append("MACD histogram crossed negative")
    elif last["MACD_Hist"] < prev["MACD_Hist"] and last["MACD_Hist"] > 0:
        bearish += 1
        bear_reasons.append("Bullish MACD momentum weakening")

    if prev["EMA9"] <= prev["EMA21"] and last["EMA9"] > last["EMA21"]:
        bullish += 2
        bull_reasons.append("EMA 9 crossed above EMA 21")
    if prev["EMA9"] >= prev["EMA21"] and last["EMA9"] < last["EMA21"]:
        bearish += 2
        bear_reasons.append("EMA 9 crossed below EMA 21")

    if pd.notna(last["VWAP"]) and pd.notna(prev["VWAP"]):
        if prev["Close"] <= prev["VWAP"] and last["Close"] > last["VWAP"]:
            bullish += 1
            bull_reasons.append("Price reclaimed VWAP")
        if prev["Close"] >= prev["VWAP"] and last["Close"] < last["VWAP"]:
            bearish += 1
            bear_reasons.append("Price moved below VWAP")

    candle_range = max(float(last["High"] - last["Low"]), 0.01)
    close_position = float((last["Close"] - last["Low"]) / candle_range)
    if last["Close"] > last["Open"] and close_position >= 0.70:
        bullish += 1
        bull_reasons.append("Strong bullish candle close")
    if last["Close"] < last["Open"] and close_position <= 0.30:
        bearish += 1
        bear_reasons.append("Strong bearish candle close")

    if bullish >= 4 and bullish >= bearish + 2:
        label = "Potential bullish reversal"
        explanation = bull_reasons
        score = bullish
        direction = "Bullish"
    elif bearish >= 4 and bearish >= bullish + 2:
        label = "Potential bearish reversal"
        explanation = bear_reasons
        score = bearish
        direction = "Bearish"
    else:
        label = "No confirmed reversal"
        explanation = ["Signals are mixed or below the confirmation threshold."]
        score = max(bullish, bearish)
        direction = "Neutral"

    return label, direction, score, bullish, bearish, explanation


def make_price_chart(d, count):
    view = d.tail(count)
    fig = go.Figure()
    fig.add_trace(go.Candlestick(
        x=view.index, open=view["Open"], high=view["High"],
        low=view["Low"], close=view["Close"], name="NIFTY",
    ))
    fig.add_trace(go.Scatter(x=view.index, y=view["EMA9"], name="EMA 9", line=dict(width=1.3)))
    fig.add_trace(go.Scatter(x=view.index, y=view["EMA21"], name="EMA 21", line=dict(width=1.3)))
    if view["VWAP"].notna().any():
        fig.add_trace(go.Scatter(x=view.index, y=view["VWAP"], name="VWAP", line=dict(width=1.2, dash="dot")))

    latest = view.iloc[-1]
    for col, label in [("P", "Pivot"), ("S1", "Support 1"), ("R1", "Resistance 1")]:
        if pd.notna(latest[col]):
            fig.add_hline(y=latest[col], line_dash="dash", opacity=0.5, annotation_text=label)

    fig.update_layout(
        height=520, xaxis_rangeslider_visible=False,
        margin=dict(l=10, r=10, t=35, b=10),
        legend=dict(orientation="h", y=1.02, x=0),
        yaxis_title="NIFTY index value",
    )
    return fig


def make_rsi_chart(d, count):
    view = d.tail(count)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=view.index, y=view["RSI"], name="RSI (14)", line=dict(width=1.6)))
    fig.add_hline(y=70, line_dash="dash")
    fig.add_hline(y=30, line_dash="dash")
    fig.update_layout(height=230, yaxis=dict(range=[0, 100]), margin=dict(l=10, r=10, t=25, b=10))
    return fig


st_autorefresh(interval=int(refresh_seconds * 1000), key="nifty_refresh")

try:
    data = add_indicators(fetch_data())
    if len(data) < 30:
        st.warning("Not enough candles yet. Check again after more 5-minute data is available.")
        st.stop()

    last = data.iloc[-1]
    label, direction, score, bull_score, bear_score, reasons = assess_reversal(data)

    st.caption(
        f"Last data candle: {data.index[-1]} | "
        f"Dashboard checked: {datetime.now(IST).strftime('%d-%b-%Y %H:%M:%S IST')}"
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("NIFTY 50", f"{last['Close']:,.2f}")
    c2.metric("RSI (14)", f"{last['RSI']:.1f}")
    c3.metric("EMA 9", f"{last['EMA9']:,.2f}")
    c4.metric("EMA 21", f"{last['EMA21']:,.2f}")

    if direction == "Bullish":
        st.success(f"🟢 {label}")
    elif direction == "Bearish":
        st.error(f"🔴 {label}")
    else:
        st.info(f"⚪ {label}")

    st.write(f"**Signal scores:** Bullish {bull_score} | Bearish {bear_score}")
    st.write("**Conditions detected:**")
    for reason in reasons:
        st.write(f"- {reason}")

    st.subheader("NIFTY price and reversal levels")
    st.plotly_chart(make_price_chart(data, candle_count), use_container_width=True)

    left, right = st.columns([1, 1])
    with left:
        st.subheader("RSI momentum")
        st.plotly_chart(make_rsi_chart(data, candle_count), use_container_width=True)
    with right:
        st.subheader("MACD momentum")
        macd_fig = go.Figure()
        macd_view = data.tail(candle_count)
        macd_fig.add_trace(go.Scatter(x=macd_view.index, y=macd_view["MACD"], name="MACD"))
        macd_fig.add_trace(go.Scatter(x=macd_view.index, y=macd_view["MACD_Signal"], name="Signal"))
        macd_fig.add_hline(y=0, line_dash="dash")
        macd_fig.update_layout(height=230, margin=dict(l=10, r=10, t=25, b=10))
        st.plotly_chart(macd_fig, use_container_width=True)

    st.subheader("Previous-session pivot levels")
    levels = []
    for key, title in [("S2", "S2"), ("S1", "S1"), ("P", "Pivot"), ("R1", "R1"), ("R2", "R2")]:
        value = last[key]
        levels.append({"Level": title, "Price": round(float(value), 2) if pd.notna(value) else "Unavailable"})
    st.dataframe(pd.DataFrame(levels), hide_index=True, use_container_width=True)

    if not data["VWAP"].notna().any():
        st.warning("VWAP is unavailable because Yahoo Finance did not provide meaningful NIFTY spot volume. VWAP-based checks are skipped.")

    with st.expander("Latest indicator data"):
        st.dataframe(
            data[["Open", "High", "Low", "Close", "RSI", "EMA9", "EMA21", "MACD", "MACD_Signal", "VWAP"]]
            .tail(20).round(2),
            use_container_width=True,
        )

    st.caption(
        "Important: This is a rule-based technical screen, not a statistically calibrated probability. "
        "Signals can fail, data may be delayed, and pivot levels are calculated from the available prior session."
    )

except Exception as e:
    st.error(f"Unable to load or analyze market data: {e}")
    st.info("Check your internet connection and try again during an NSE trading session.")


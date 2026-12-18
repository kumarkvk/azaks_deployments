import time
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf

IST = ZoneInfo("Asia/Kolkata")

st.set_page_config(page_title="NIFTY Support/Resistance Detector", layout="wide")
st.title("NIFTY 50 — Support / Resistance Breakout Detector")
st.caption("Educational market-monitoring tool. It does not provide investment advice or place orders.")

# Levels from the TradingView chart shared for 16-Dec-2026.
# Update these levels as market structure changes; they are not permanent levels.
with st.sidebar:
    st.header("Market settings")
    symbol = st.text_input("Yahoo Finance symbol", "^NSEI")
    refresh_seconds = st.selectbox("Auto-refresh interval", [60, 180, 300, 600], index=2)
    st.subheader("Chart levels (editable)")
    resistance_1_low = st.number_input("Immediate resistance — lower", value=25915.0, step=5.0)
    resistance_1_high = st.number_input("Immediate resistance — upper", value=25935.0, step=5.0)
    major_resistance = st.number_input("Major resistance R1", value=26050.0, step=5.0)
    resistance_2 = st.number_input("Major resistance R2", value=26140.0, step=5.0)
    support_0_low = st.number_input("Immediate support — lower", value=25790.0, step=5.0)
    support_0_high = st.number_input("Immediate support — upper", value=25810.0, step=5.0)
    support_1_low = st.number_input("Support S1 — lower", value=25690.0, step=5.0)
    support_1_high = st.number_input("Support S1 — upper", value=25715.0, step=5.0)
    support_2 = st.number_input("Support S2", value=25630.0, step=5.0)
    support_3 = st.number_input("Support S3", value=25555.0, step=5.0)
    st.caption("The default levels are transcribed from your 16-Dec-2026 chart. Replace them with current levels when needed.")

@st.cache_data(ttl=45, show_spinner=False)
def load_data(ticker: str):
    raw = yf.download(
        ticker, period="5d", interval="5m",
        auto_adjust=False, progress=False, threads=False
    )
    if raw is None or raw.empty:
        return pd.DataFrame()
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)
    raw.columns = [str(c).title() for c in raw.columns]
    required = ["Open", "High", "Low", "Close"]
    if not all(c in raw.columns for c in required):
        return pd.DataFrame()
    keep = required + (["Volume"] if "Volume" in raw.columns else [])
    df = raw[keep].copy().dropna(subset=required)
    df.index = pd.to_datetime(df.index)
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC").tz_convert(IST)
    else:
        df.index = df.index.tz_convert(IST)
    return df[~df.index.duplicated(keep="last")].sort_index()

def add_indicators(df):
    x = df.copy()
    x["EMA9"] = x["Close"].ewm(span=9, adjust=False).mean()
    x["EMA21"] = x["Close"].ewm(span=21, adjust=False).mean()
    delta = x["Close"].diff()
    gain = delta.clip(lower=0).ewm(alpha=1/14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1/14, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    x["RSI14"] = 100 - (100 / (1 + rs))
    x["RSI14"] = x["RSI14"].fillna(50)
    x["VolAvg20"] = x["Volume"].rolling(20).mean() if "Volume" in x else np.nan
    x["VolRatio"] = x["Volume"] / x["VolAvg20"].replace(0, np.nan) if "Volume" in x else np.nan
    return x

def candle_is_closed(df):
    # A 5-minute bar is considered complete only after its timestamp + 5 minutes.
    now = pd.Timestamp.now(tz=IST)
    return df[df.index + pd.Timedelta(minutes=5) <= now]

def detect_state(df, levels):
    last = df.iloc[-1]
    prev = df.iloc[-2] if len(df) > 1 else last
    close, high, low = float(last.Close), float(last.High), float(last.Low)
    vol_ratio = last.get("VolRatio", np.nan)
    vol_valid = pd.notna(vol_ratio) and np.isfinite(vol_ratio) and vol_ratio > 0
    volume_text = f"{vol_ratio:.2f}× 20-bar average" if vol_valid else "Unavailable / not meaningful"
    ema_bull = last.EMA9 > last.EMA21
    rsi = float(last.RSI14)

    # A close beyond a zone is required; a wick alone is not a breakout.
    if close > levels["res_high"]:
        state = "BULLISH BREAKOUT"
        reason = "Completed 5-minute candle closed above the immediate resistance zone."
        if vol_valid and vol_ratio >= 1.2:
            confirmation = "Volume expansion present (>= 1.2× average)."
        elif vol_valid:
            confirmation = "Breakout volume is below the 1.2× confirmation threshold."
        else:
            confirmation = "Price breakout only; index volume is unavailable or unreliable."
    elif close < levels["sup_low"]:
        state = "BEARISH BREAKDOWN"
        reason = "Completed 5-minute candle closed below the immediate support zone."
        if vol_valid and vol_ratio >= 1.2:
            confirmation = "Volume expansion present (>= 1.2× average)."
        elif vol_valid:
            confirmation = "Breakdown volume is below the 1.2× confirmation threshold."
        else:
            confirmation = "Price breakdown only; index volume is unavailable or unreliable."
    elif low <= levels["sup_high"] and close > levels["sup_high"]:
        state = "SUPPORT REACTION"
        reason = "Price tested the immediate support area and the candle closed back above it."
        confirmation = "Wait for follow-through; one candle does not confirm a reversal."
    elif high >= levels["res_low"] and close < levels["res_low"]:
        state = "RESISTANCE REJECTION"
        reason = "Price tested the immediate resistance area and the candle closed back below it."
        confirmation = "Wait for follow-through; one candle does not confirm a reversal."
    else:
        state = "NEUTRAL / RANGE"
        reason = "Price has not produced a confirmed close beyond the immediate support/resistance zones."
        confirmation = "Monitor the next completed 5-minute candle."

    trend = "Bullish EMA alignment" if ema_bull else "Bearish EMA alignment"
    if rsi >= 70:
        momentum = "RSI overbought zone"
    elif rsi <= 30:
        momentum = "RSI oversold zone"
    else:
        momentum = "RSI neutral range"
    return state, reason, confirmation, trend, momentum, volume_text

levels = {
    "res_low": resistance_1_low, "res_high": resistance_1_high,
    "major_res": major_resistance, "res2": resistance_2,
    "sup_low": support_0_low, "sup_high": support_0_high,
    "s1_low": support_1_low, "s1_high": support_1_high,
    "s2": support_2, "s3": support_3,
}

with st.spinner("Fetching latest 5-minute NIFTY candles..."):
    data = load_data(symbol)

if data.empty or len(data) < 30:
    st.error("No usable 5-minute data received. Yahoo Finance may be temporarily unavailable or may not return enough candles.")
    st.info("This starter version uses Yahoo Finance for price candles. NIFTY spot volume is often unavailable or not meaningful, so volume confirmation and VWAP are intentionally not treated as reliable.")
    st.stop()

data = add_indicators(data)
closed = candle_is_closed(data)
if len(closed) < 25:
    st.warning("Not enough completed 5-minute candles yet. Showing the latest available data, but signal status may be limited.")
    closed = data.iloc[:-1] if len(data) > 1 else data

latest = closed.iloc[-1]
state, reason, confirmation, trend, momentum, volume_text = detect_state(closed, levels)

col1, col2, col3, col4 = st.columns(4)
col1.metric("Latest completed close", f"{latest.Close:,.2f}")
col2.metric("RSI (14)", f"{latest.RSI14:.1f}")
col3.metric("EMA 9 / EMA 21", "Bullish" if latest.EMA9 > latest.EMA21 else "Bearish")
col4.metric("5-min volume", volume_text)

if state == "BULLISH BREAKOUT":
    st.success(f"{state} — {reason}")
elif state == "BEARISH BREAKDOWN":
    st.error(f"{state} — {reason}")
elif state in ("SUPPORT REACTION", "RESISTANCE REJECTION"):
    st.warning(f"{state} — {reason}")
else:
    st.info(f"{state} — {reason}")

st.write(f"**Confirmation:** {confirmation}")
st.write(f"**Trend filter:** {trend}  |  **Momentum:** {momentum}")
st.caption(f"Signal candle: {closed.index[-1].strftime('%d-%b-%Y %H:%M %Z')} | Last refresh: {datetime.now(IST).strftime('%d-%b-%Y %H:%M:%S %Z')}")

# Candlestick chart with user-editable levels
plot_df = closed.tail(120)
fig = go.Figure()
fig.add_trace(go.Candlestick(
    x=plot_df.index, open=plot_df.Open, high=plot_df.High,
    low=plot_df.Low, close=plot_df.Close, name="NIFTY 5-min"
))
fig.add_trace(go.Scatter(x=plot_df.index, y=plot_df.EMA9, name="EMA 9", line=dict(width=1.5)))
fig.add_trace(go.Scatter(x=plot_df.index, y=plot_df.EMA21, name="EMA 21", line=dict(width=1.5)))
for y, name, dash in [
    (resistance_1_low, "Immediate resistance lower", "dash"),
    (resistance_1_high, "Immediate resistance upper", "dash"),
    (major_resistance, "R1", "dot"), (resistance_2, "R2", "dot"),
    (support_0_low, "Immediate support lower", "dash"),
    (support_0_high, "Immediate support upper", "dash"),
    (support_1_low, "S1 lower", "dot"), (support_1_high, "S1 upper", "dot"),
    (support_2, "S2", "dot"), (support_3, "S3", "dot"),
]:
    fig.add_hline(y=y, line_dash=dash, annotation_text=f"{name}: {y:,.0f}", annotation_position="right")
fig.update_layout(
    height=620, xaxis_rangeslider_visible=False,
    title="NIFTY 50 — 5-minute candles, EMA and support/resistance",
    margin=dict(l=20, r=100, t=55, b=20), legend=dict(orientation="h")
)
st.plotly_chart(fig, use_container_width=True)

rsi_fig = go.Figure()
rsi_fig.add_trace(go.Scatter(x=plot_df.index, y=plot_df.RSI14, name="RSI 14"))
rsi_fig.add_hline(y=70, line_dash="dash")
rsi_fig.add_hline(y=30, line_dash="dash")
rsi_fig.update_layout(height=220, title="RSI (14)", yaxis=dict(range=[0, 100]), margin=dict(l=20, r=20, t=45, b=15))
st.plotly_chart(rsi_fig, use_container_width=True)

st.subheader("Recent completed candles")
show = closed.tail(12)[["Open", "High", "Low", "Close", "EMA9", "EMA21", "RSI14"]].copy()
st.dataframe(show.round(2), use_container_width=True)

st.subheader("How the detector classifies price")
st.markdown("""
- **Bullish breakout:** a completed 5-minute close above the immediate resistance zone.
- **Bearish breakdown:** a completed 5-minute close below the immediate support zone.
- **Support reaction / resistance rejection:** candle tests a zone and closes back on the other side.
- **Neutral:** no qualifying close. Wicks alone do not count as breakouts.
- **Volume:** only shown as confirmation when usable volume is returned. NIFTY spot volume from Yahoo may be missing or unsuitable; no synthetic volume or VWAP is fabricated.
""")
st.warning("This is a rule-based educational monitor, not a validated prediction system. Check data quality and current levels independently. It does not generate buy/sell instructions or place trades.")

# Streamlit rerun-based refresh
time.sleep(0.1)
st.markdown(f"<meta http-equiv='refresh' content='{refresh_seconds}'>", unsafe_allow_html=True)
st.caption(f"Page refreshes approximately every {refresh_seconds // 60 if refresh_seconds >= 60 else refresh_seconds} {'minutes' if refresh_seconds >= 60 else 'seconds'}.")

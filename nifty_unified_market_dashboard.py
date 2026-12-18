"""
NIFTY Options Flow Dashboard
Educational market-data visualizer. No orders, trade calls, or guaranteed predictions.

Data source: NSE public option-chain endpoints.
NSE may rate-limit or block automated requests. Use a modest refresh interval.
"""

from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo
from typing import Any
import math

import numpy as np
import yfinance as yf
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st
from streamlit_autorefresh import st_autorefresh

IST = ZoneInfo("Asia/Kolkata")
NSE_HOME = "https://www.nseindia.com/option-chain"
NSE_API = "https://www.nseindia.com/api"
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/128.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "en-US,en;q=0.9",
    "Referer": NSE_HOME,
    "Connection": "keep-alive",
}


@st.cache_resource
def nse_session() -> requests.Session:
    session = requests.Session()
    session.headers.update(HEADERS)
    session.get("https://www.nseindia.com", timeout=15)
    session.get(NSE_HOME, timeout=15)
    return session


def nse_get(path: str, params: dict | None = None) -> dict:
    session = nse_session()
    url = f"{NSE_API}/{path}"
    response = session.get(url, params=params, timeout=20)
    if response.status_code in (401, 403, 429):
        # Refresh cookies once; do not hammer NSE.
        session.get("https://www.nseindia.com", timeout=15)
        session.get(NSE_HOME, timeout=15)
        response = session.get(url, params=params, timeout=20)
    response.raise_for_status()
    return response.json()


@st.cache_data(ttl=300, show_spinner=False)
def get_expiries(symbol: str) -> list[str]:
    payload = nse_get("option-chain-contract-info", {"symbol": symbol})
    expiries = payload.get("expiryDates") or payload.get("records", {}).get("expiryDates") or []
    if not expiries:
        raise RuntimeError(f"NSE did not return expiry dates for {symbol}.")
    return expiries


def get_chain(symbol: str, expiry: str) -> tuple[pd.DataFrame, float, str]:
    # NSE's newer endpoint is option-chain-v3. Keep the response parser tolerant
    # of minor changes in the wrapper structure.
    payload = nse_get(
        "option-chain-v3",
        {"type": "Indices", "symbol": symbol, "expiry": expiry},
    )

    records_obj = payload.get("records", {})
    rows = records_obj.get("data") or payload.get("data") or payload.get("filtered", {}).get("data") or []
    spot = (
        records_obj.get("underlyingValue")
        or payload.get("underlyingValue")
        or payload.get("underlying")
        or 0
    )
    timestamp = records_obj.get("timestamp") or payload.get("timestamp") or ""

    parsed = []
    for item in rows:
        strike = item.get("strikePrice") or item.get("strike")
        if strike is None:
            continue
        ce = item.get("CE") or item.get("ce") or item.get("call") or {}
        pe = item.get("PE") or item.get("pe") or item.get("put") or {}

        def val(obj: dict, *keys: str, default: float = 0.0) -> float:
            for key in keys:
                value = obj.get(key)
                if value is not None:
                    try:
                        return float(value)
                    except (TypeError, ValueError):
                        return default
            return default

        parsed.append({
            "Strike": float(strike),
            "CE_OI": val(ce, "openInterest", "oi"),
            "CE_ChgOI": val(ce, "changeinOpenInterest", "changeInOI", "oiChange"),
            "CE_Volume": val(ce, "totalTradedVolume", "totalTradedVolume", "volume"),
            "CE_LTP": val(ce, "lastPrice", "ltp"),
            "CE_Change": val(ce, "change"),
            "CE_IV": val(ce, "impliedVolatility", "iv"),
            "CE_BidQty": val(ce, "totalBuyQuantity", "bidQty", "bidQuantity"),
            "CE_AskQty": val(ce, "totalSellQuantity", "askQty", "askQuantity"),
            "PE_OI": val(pe, "openInterest", "oi"),
            "PE_ChgOI": val(pe, "changeinOpenInterest", "changeInOI", "oiChange"),
            "PE_Volume": val(pe, "totalTradedVolume", "volume"),
            "PE_LTP": val(pe, "lastPrice", "ltp"),
            "PE_Change": val(pe, "change"),
            "PE_IV": val(pe, "impliedVolatility", "iv"),
            "PE_BidQty": val(pe, "totalBuyQuantity", "bidQty", "bidQuantity"),
            "PE_AskQty": val(pe, "totalSellQuantity", "askQty", "askQuantity"),
        })

    df = pd.DataFrame(parsed).sort_values("Strike").reset_index(drop=True)
    if df.empty:
        raise RuntimeError("NSE returned an empty option chain. Try again later.")
    if not spot:
        # Some response variants place the underlying value in the first row.
        spot = records_obj.get("underlyingValue", 0) or 0
    return df, float(spot), str(timestamp)


def fmt_indian(value: float) -> str:
    value = float(value)
    if abs(value) >= 10_000_000:
        return f"{value / 10_000_000:.2f}Cr"
    if abs(value) >= 100_000:
        return f"{value / 100_000:.2f}L"
    return f"{value:,.0f}"


def classify_buildup(price_change: float, oi_change: float) -> str:
    if oi_change > 0 and price_change > 0:
        return "Long buildup"
    if oi_change > 0 and price_change < 0:
        return "Short buildup"
    if oi_change < 0 and price_change > 0:
        return "Short covering"
    if oi_change < 0 and price_change < 0:
        return "Long unwinding"
    return "Neutral"


def make_analysis(df: pd.DataFrame, spot: float, window: int) -> tuple[pd.DataFrame, dict]:
    atm = round(spot / 50) * 50
    view = df[(df["Strike"] >= atm - window * 50) & (df["Strike"] <= atm + window * 50)].copy()
    if view.empty:
        view = df.copy()

    ce_vol = view["CE_Volume"].sum()
    pe_vol = view["PE_Volume"].sum()
    ce_oi = view["CE_OI"].sum()
    pe_oi = view["PE_OI"].sum()
    ce_coi = view["CE_ChgOI"].sum()
    pe_coi = view["PE_ChgOI"].sum()

    ce_above = view[view["Strike"] >= spot]
    pe_below = view[view["Strike"] <= spot]
    max_ce_oi = ce_above.loc[ce_above["CE_OI"].idxmax()] if not ce_above.empty else None
    max_pe_oi = pe_below.loc[pe_below["PE_OI"].idxmax()] if not pe_below.empty else None
    max_ce_vol = view.loc[view["CE_Volume"].idxmax()]
    max_pe_vol = view.loc[view["PE_Volume"].idxmax()]
    max_ce_coi = view.loc[view["CE_ChgOI"].idxmax()]
    max_pe_coi = view.loc[view["PE_ChgOI"].idxmax()]

    view["CE_Buildup"] = [classify_buildup(p, o) for p, o in zip(view.CE_Change, view.CE_ChgOI)]
    view["PE_Buildup"] = [classify_buildup(p, o) for p, o in zip(view.PE_Change, view.PE_ChgOI)]

    stats = {
        "atm": atm,
        "ce_vol": ce_vol, "pe_vol": pe_vol,
        "ce_oi": ce_oi, "pe_oi": pe_oi,
        "ce_coi": ce_coi, "pe_coi": pe_coi,
        "volume_pcr": pe_vol / ce_vol if ce_vol else 0,
        "oi_pcr": pe_oi / ce_oi if ce_oi else 0,
        "coi_pcr": pe_coi / ce_coi if ce_coi > 0 else float("nan"),
        "max_ce_vol": max_ce_vol,
        "max_pe_vol": max_pe_vol,
        "max_ce_oi": max_ce_oi,
        "max_pe_oi": max_pe_oi,
        "max_ce_coi": max_ce_coi,
        "max_pe_coi": max_pe_coi,
    }
    return view, stats



def calculate_market_signal(view: pd.DataFrame) -> dict:
    """Heuristic directional score from option-premium change + OI change.

    CE long buildup and PE short buildup are treated as bullish; CE short
    buildup and PE long buildup as bearish. This is descriptive, not predictive.
    """
    weighted = []
    for _, row in view.iterrows():
        for side, sign in (("CE", 1), ("PE", -1)):
            price = float(row[f"{side}_Change"])
            oi_delta = float(row[f"{side}_ChgOI"])
            weight = abs(oi_delta) * (1.0 + math.log1p(max(0.0, float(row[f"{side}_Volume"]))))
            if price == 0 or oi_delta == 0 or weight == 0:
                continue
            # Premium up + OI up = option long buildup; premium down + OI up = writing.
            # For puts, the directional interpretation is inverse to calls.
            option_direction = 1 if price > 0 else -1
            # For either OI addition or reduction, premium direction gives the
            # conventional directional read; OI change validates activity.
            directional = option_direction * sign
            weighted.append((directional, weight))
    total_weight = sum(w for _, w in weighted)
    score = sum(direction * weight for direction, weight in weighted) / total_weight if total_weight else 0.0
    score = max(-1.0, min(1.0, score))
    if total_weight == 0:
        label = "INSUFFICIENT DATA"
    elif score <= -0.35:
        label = "BEARISH"
    elif score >= 0.35:
        label = "BULLISH"
    else:
        label = "MIXED / NEUTRAL"
    # Agreement is the share of weighted observations aligned with the net direction.
    agreement = (sum(w for d, w in weighted if d == (1 if score > 0 else -1)) / total_weight * 100) if score else 0.0
    return {"score": score, "label": label, "agreement": agreement, "observations": len(weighted)}


def remember_spot(spot: float, timestamp: datetime) -> pd.DataFrame:
    history = st.session_state.get("spot_history", [])
    history.append({"Time": timestamp, "Spot": float(spot)})
    # Keep the most recent 72 observations (six hours at five-minute intervals).
    history = history[-72:]
    st.session_state["spot_history"] = history
    return pd.DataFrame(history)


def remember_signal(score: float, label: str, timestamp: datetime) -> pd.DataFrame:
    """Keep a session-local history of the OI/premium score for the timeline."""
    history = st.session_state.get("signal_history", [])
    history.append({"Time": timestamp, "Score": float(score), "Reading": label})
    # 72 scans = about six hours at a five-minute refresh interval.
    history = history[-72:]
    st.session_state["signal_history"] = history
    return pd.DataFrame(history)


def previous_snapshot_delta(current: pd.DataFrame) -> pd.DataFrame:
    """Compare cumulative NSE volume/OI with prior scan; price direction is only a proxy."""
    old = st.session_state.get("previous_chain")
    result = current[["Strike", "CE_Volume", "PE_Volume", "CE_LTP", "PE_LTP", "CE_OI", "PE_OI"]].copy()
    if old is None or old.empty:
        for col in ["CE_NewVol", "PE_NewVol", "CE_DeltaOI", "PE_DeltaOI"]:
            result[col] = 0.0
        result["CE_Flow"] = "Baseline"
        result["PE_Flow"] = "Baseline"
    else:
        old = old.set_index("Strike")
        for side in ("CE", "PE"):
            result[f"{side}_NewVol"] = result.apply(
                lambda r: max(0, r[f"{side}_Volume"] - old.at[r["Strike"], f"{side}_Volume"])
                if r["Strike"] in old.index else 0, axis=1
            )
            result[f"{side}_DeltaOI"] = result.apply(
                lambda r: r[f"{side}_OI"] - old.at[r["Strike"], f"{side}_OI"]
                if r["Strike"] in old.index else 0, axis=1
            )
            result[f"{side}_Flow"] = result.apply(
                lambda r: (
                    "Up-tick volume estimate" if r["Strike"] in old.index and r[f"{side}_LTP"] > old.at[r["Strike"], f"{side}_LTP"]
                    else "Down-tick volume estimate" if r["Strike"] in old.index and r[f"{side}_LTP"] < old.at[r["Strike"], f"{side}_LTP"]
                    else "Flat / unknown"
                ) if r[f"{side}_NewVol"] > 0 else "No new volume",
                axis=1,
            )
    st.session_state["previous_chain"] = current.copy()
    return result



SYMBOL = "^NSEI"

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



# --------------------------- Unified Streamlit app ---------------------------
st.set_page_config(page_title="NIFTY Unified Market Dashboard", page_icon="📊", layout="wide")
st.title("📊 NIFTY Unified Market Dashboard")
st.caption("Options premium/OI flow + scan snapshots + technical reversal signals | Educational only")

with st.sidebar:
    st.header("Dashboard settings")
    symbol = st.selectbox("Underlying", ["NIFTY", "BANKNIFTY", "FINNIFTY", "MIDCPNIFTY"])
    expiry = None
    refresh_seconds = st.select_slider("Auto-refresh (seconds)", options=[60, 120, 180, 300, 600], value=300)
    run_refresh = st.checkbox("Enable auto-refresh", value=True)
    strike_window = st.slider("Strikes either side of ATM", 5, 20, 10)
    candle_count = st.slider("Technical candles to display", 30, 150, 75, 5)
    st.caption("NSE may rate-limit requests. Yahoo Finance intraday data can be delayed or unavailable.")

if run_refresh:
    st_autorefresh(interval=int(refresh_seconds * 1000), key="unified_refresh")

@st.cache_data(ttl=60, show_spinner=False)
def fetch_nifty_spot_data():
    d = yf.download("^NSEI", period="5d", interval="5m", auto_adjust=False, progress=False, prepost=False)
    if d.empty:
        raise RuntimeError("Yahoo Finance returned no NIFTY 5-minute data.")
    if isinstance(d.columns, pd.MultiIndex):
        d.columns = d.columns.get_level_values(0)
    required = ["Open", "High", "Low", "Close", "Volume"]
    missing = [c for c in required if c not in d.columns]
    if missing:
        raise RuntimeError(f"Yahoo Finance data is missing columns: {missing}")
    d = d[required].dropna(subset=["Open", "High", "Low", "Close"]).copy()
    d.index = pd.to_datetime(d.index)
    return d

# Histories are session-local and deliberately bounded to avoid unbounded growth.
def append_history(key, row, limit=120):
    history = st.session_state.get(key, [])
    # Avoid adding duplicate samples if Streamlit reruns without a new source timestamp.
    if not history or history[-1].get("Time") != row["Time"]:
        history.append(row)
    st.session_state[key] = history[-limit:]
    return pd.DataFrame(st.session_state[key])

try:
    with st.spinner("Loading NSE option chain and Yahoo Finance technical data..."):
        expiries = get_expiries(symbol)
        expiry = st.sidebar.selectbox("Expiry", expiries, index=0)
        chain, option_spot, nse_timestamp = get_chain(symbol, expiry)
        if option_spot <= 0:
            raise RuntimeError("NSE response did not include a valid underlying spot value.")
        option_view, stats = make_analysis(chain, option_spot, strike_window)
        signal = calculate_market_signal(option_view)
        flow = previous_snapshot_delta(chain)
        technical = add_indicators(fetch_nifty_spot_data())
        if len(technical) < 30:
            raise RuntimeError("Not enough 5-minute candles for technical reversal analysis.")
        rev_result = assess_reversal(technical)
except Exception as exc:
    st.error(f"Unable to load one or more data sources: {exc}")
    st.info("NSE option-chain access and Yahoo Finance intraday data are independent. NSE may rate-limit requests; Yahoo data may be delayed or unavailable. Retry later.")
    st.stop()

now = datetime.now(IST)
last = technical.iloc[-1]
rev_label, rev_direction, rev_score, bull_score, bear_score, rev_reasons = rev_result
# One sample per dashboard run: option score, underlying snapshot, and reversal scores.
score_history = append_history("unified_score_history", {"Time": now, "PremiumScore": float(signal["score"]), "Reading": signal["label"]})
snapshot_history = append_history("unified_snapshot_history", {"Time": now, "Spot": float(option_spot), "VolumePCR": float(stats["volume_pcr"]), "OIPCR": float(stats["oi_pcr"])})
reversal_history = append_history("unified_reversal_history", {"Time": now, "Bullish": int(bull_score), "Bearish": int(bear_score), "Direction": rev_direction})

st.caption(f"{symbol} | Expiry: {expiry} | Dashboard scan: {now:%d-%b-%Y %H:%M:%S IST} | NSE timestamp: {nse_timestamp or 'not supplied'} | Technical candle: {technical.index[-1]}")

# Summary metrics
m = st.columns(6)
m[0].metric(f"{symbol} spot (NSE)", f"{option_spot:,.2f}")
m[1].metric("OI / premium score", f"{signal['score']:+.2f}", signal["label"])
m[2].metric("Volume PCR", f"{stats['volume_pcr']:.2f}")
m[3].metric("OI PCR", f"{stats['oi_pcr']:.2f}")
m[4].metric("Technical reversal", rev_direction)
m[5].metric("RSI (14)", f"{last['RSI']:.1f}")

st.subheader("Unified three-panel timeline")
st.caption("Three full-width panels are stacked vertically on a shared scan-time axis: (1) option premium/OI score, (2) underlying spot snapshots with PCR context, and (3) technical bullish/bearish reversal scores. They use separate Y-axes because their units differ.")
from plotly.subplots import make_subplots
fig = make_subplots(
    rows=3,
    cols=1,
    shared_xaxes=True,
    subplot_titles=("Premium / OI score", "Spot snapshots", "Reversal score"),
    vertical_spacing=0.08,
    specs=[[{"secondary_y": False}], [{"secondary_y": True}], [{"secondary_y": False}]],
)
if not score_history.empty:
    fig.add_trace(go.Scatter(x=score_history["Time"], y=score_history["PremiumScore"], mode="lines+markers", name="Premium score", line=dict(width=2)), row=1, col=1)
fig.add_hline(y=0, line_dash="dash", opacity=.6, row=1, col=1)
fig.add_hline(y=.35, line_dash="dot", opacity=.5, row=1, col=1)
fig.add_hline(y=-.35, line_dash="dot", opacity=.5, row=1, col=1)
if not snapshot_history.empty:
    fig.add_trace(go.Scatter(x=snapshot_history["Time"], y=snapshot_history["Spot"], mode="lines+markers", name="Spot", line=dict(width=2)), row=2, col=1, secondary_y=False)
    fig.add_trace(go.Scatter(x=snapshot_history["Time"], y=snapshot_history["VolumePCR"], mode="lines+markers", name="Volume PCR", line=dict(dash="dot")), row=2, col=1, secondary_y=True)
    fig.add_trace(go.Scatter(x=snapshot_history["Time"], y=snapshot_history["OIPCR"], mode="lines+markers", name="OI PCR", line=dict(dash="dash")), row=2, col=1, secondary_y=True)
if not reversal_history.empty:
    fig.add_trace(go.Scatter(x=reversal_history["Time"], y=reversal_history["Bullish"], mode="lines+markers", name="Bullish reversal", line=dict(width=2)), row=3, col=1)
    fig.add_trace(go.Scatter(x=reversal_history["Time"], y=reversal_history["Bearish"], mode="lines+markers", name="Bearish reversal", line=dict(width=2)), row=3, col=1)
fig.update_yaxes(title_text="Score (-1 to +1)", range=[-1.05, 1.05], row=1, col=1)
fig.update_yaxes(title_text="Spot", row=2, col=1, secondary_y=False)
fig.update_yaxes(title_text="PCR", rangemode="tozero", row=2, col=1, secondary_y=True)
fig.update_yaxes(title_text="Rule points", rangemode="tozero", row=3, col=1)
fig.update_xaxes(title_text="Scan time", row=3, col=1)
fig.update_layout(height=1050, autosize=True, margin=dict(l=15, r=15, t=65, b=90), legend=dict(orientation="h", y=-.08), hovermode="x unified")
st.plotly_chart(fig, use_container_width=True)

st.caption("History is stored only in Streamlit session memory and resets when the session/server restarts. Each point is one app scan, not an exchange tick.")

# Reversal interpretation
if rev_direction == "Bullish":
    st.success(f"Technical screen: {rev_label}")
elif rev_direction == "Bearish":
    st.error(f"Technical screen: {rev_label}")
else:
    st.info(f"Technical screen: {rev_label}")
st.write(f"**Technical reversal points:** Bullish {bull_score} | Bearish {bear_score}")
for reason in rev_reasons:
    st.write(f"- {reason}")
st.caption("The technical reversal score is a rule-based signal, not a probability. The premium/OI score is a separate heuristic; disagreement between them is possible and should remain visible.")

# Existing option-chain and technical diagnostics remain available below the three-panel overview.
tab1, tab2, tab3 = st.tabs(["Options flow", "Technical charts", "Raw data & notes"])
with tab1:
    st.subheader("Option-chain context")
    q = st.columns(5)
    q[0].metric("ATM strike", f"{stats['atm']:,.0f}")
    q[1].metric("Change-OI PCR", f"{stats['coi_pcr']:.2f}" if pd.notna(stats["coi_pcr"]) else "N/A")
    q[2].metric("Weighted agreement", f"{signal['agreement']:.0f}%")
    q[3].metric("Valid observations", f"{signal['observations']}")
    q[4].metric("OI window", f"±{strike_window} strikes")
    st.caption("Score ranges from -1 to +1. It is a descriptive weighted heuristic, not a validated forecast. NSE does not publish aggressor-side labels.")
    left, right = st.columns(2)
    with left:
        pcr = pd.DataFrame({"Ratio": ["Volume PCR", "OI PCR", "Change-OI PCR"], "Value": [stats["volume_pcr"], stats["oi_pcr"], stats["coi_pcr"]]})
        pf = px.bar(pcr, x="Ratio", y="Value", text_auto=".2f", title="Put / Call ratios")
        pf.add_hline(y=1, line_dash="dash", annotation_text="PCR = 1")
        st.plotly_chart(pf, use_container_width=True)
    with right:
        totals = pd.DataFrame({"Metric": ["Volume", "Open Interest", "Change in OI"], "CE": [stats["ce_vol"], stats["ce_oi"], stats["ce_coi"]], "PE": [stats["pe_vol"], stats["pe_oi"], stats["pe_coi"]]}).melt(id_vars="Metric", var_name="Option type", value_name="Contracts")
        tf = px.bar(totals, x="Metric", y="Contracts", color="Option type", barmode="group", title="CE vs PE totals")
        st.plotly_chart(tf, use_container_width=True)
    st.subheader("Strike-wise option chain")
    chart_tabs = st.tabs(["OI", "Change in OI", "Volume", "Premium", "IV"])
    with chart_tabs[0]:
        x = option_view.melt(id_vars="Strike", value_vars=["CE_OI", "PE_OI"], var_name="Side", value_name="OI")
        f = px.bar(x, x="Strike", y="OI", color="Side", barmode="group", title="Open interest by strike"); f.add_vline(x=option_spot, line_dash="dash"); st.plotly_chart(f, use_container_width=True)
    with chart_tabs[1]:
        x = option_view.melt(id_vars="Strike", value_vars=["CE_ChgOI", "PE_ChgOI"], var_name="Side", value_name="Change in OI")
        f = px.bar(x, x="Strike", y="Change in OI", color="Side", barmode="group", title="Change in OI by strike"); f.add_hline(y=0); st.plotly_chart(f, use_container_width=True)
    with chart_tabs[2]:
        x = option_view.melt(id_vars="Strike", value_vars=["CE_Volume", "PE_Volume"], var_name="Side", value_name="Volume")
        st.plotly_chart(px.bar(x, x="Strike", y="Volume", color="Side", barmode="group", title="Volume by strike"), use_container_width=True)
    with chart_tabs[3]:
        x = option_view.melt(id_vars="Strike", value_vars=["CE_LTP", "PE_LTP"], var_name="Side", value_name="Premium")
        st.plotly_chart(px.line(x, x="Strike", y="Premium", color="Side", markers=True, title="Option premium by strike"), use_container_width=True)
    with chart_tabs[4]:
        x = option_view.melt(id_vars="Strike", value_vars=["CE_IV", "PE_IV"], var_name="Side", value_name="IV")
        st.plotly_chart(px.line(x, x="Strike", y="IV", color="Side", markers=True, title="Implied volatility by strike"), use_container_width=True)
    st.subheader("Live flow since previous scan")
    st.caption("New volume and OI deltas are estimated by comparing cumulative NSE snapshots. Up/down-tick labels are price-direction proxies, not confirmed buyer/seller flow.")
    changed = flow[(flow["CE_NewVol"] > 0) | (flow["PE_NewVol"] > 0)].copy()
    if changed.empty:
        st.info("Baseline scan or no new volume detected since the previous scan. Keep auto-refresh enabled to build comparisons.")
    else:
        st.dataframe(changed[["Strike", "CE_NewVol", "PE_NewVol", "CE_DeltaOI", "PE_DeltaOI", "CE_Flow", "PE_Flow"]].head(30), use_container_width=True, hide_index=True)
    st.subheader("Buildup classification")
    c1, c2 = st.columns(2)
    with c1:
        st.dataframe(option_view[["Strike", "CE_LTP", "CE_Change", "CE_OI", "CE_ChgOI", "CE_Volume", "CE_IV", "CE_Buildup"]].sort_values("CE_Volume", ascending=False).head(15), use_container_width=True, hide_index=True)
    with c2:
        st.dataframe(option_view[["Strike", "PE_LTP", "PE_Change", "PE_OI", "PE_ChgOI", "PE_Volume", "PE_IV", "PE_Buildup"]].sort_values("PE_Volume", ascending=False).head(15), use_container_width=True, hide_index=True)
    st.download_button("Download selected option-chain CSV", option_view.to_csv(index=False).encode("utf-8"), file_name=f"{symbol}_{expiry.replace('-', '_')}_option_chain.csv", mime="text/csv")

with tab2:
    st.subheader("NIFTY technical price and reversal levels")
    st.plotly_chart(make_price_chart(technical, candle_count), use_container_width=True)
    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(make_rsi_chart(technical, candle_count), use_container_width=True)
    with c2:
        mv = technical.tail(candle_count)
        mf = go.Figure()
        mf.add_trace(go.Scatter(x=mv.index, y=mv["MACD"], name="MACD"))
        mf.add_trace(go.Scatter(x=mv.index, y=mv["MACD_Signal"], name="Signal"))
        mf.add_hline(y=0, line_dash="dash")
        mf.update_layout(height=260, title="MACD momentum", margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(mf, use_container_width=True)
    levels = [{"Level": name, "Price": round(float(last[name]), 2) if pd.notna(last[name]) else "Unavailable"} for name in ["S2", "S1", "P", "R1", "R2"]]
    st.dataframe(pd.DataFrame(levels), use_container_width=True, hide_index=True)
    if not technical["VWAP"].notna().any():
        st.warning("VWAP is unavailable because Yahoo Finance did not provide meaningful NIFTY spot volume. VWAP-based checks are skipped.")

with tab3:
    st.subheader("Latest technical indicator values")
    st.dataframe(technical[["Open", "High", "Low", "Close", "RSI", "EMA9", "EMA21", "MACD", "MACD_Signal", "VWAP"]].tail(20).round(2), use_container_width=True)
    st.subheader("Selected option-chain rows")
    cols = ["Strike", "CE_LTP", "CE_Change", "CE_Volume", "CE_OI", "CE_ChgOI", "CE_IV", "PE_IV", "PE_ChgOI", "PE_OI", "PE_Volume", "PE_Change", "PE_LTP"]
    st.dataframe(option_view[cols], use_container_width=True, hide_index=True)
    st.caption("Important limitations: NSE can block automated requests; Yahoo Finance intraday data may be delayed or incomplete; the snapshot timeline is session-local; scores are heuristics and not probabilities; this application does not place orders or provide guaranteed predictions.")

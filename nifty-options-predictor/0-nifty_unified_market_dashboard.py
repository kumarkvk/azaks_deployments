"""
NIFTY Unified Market Dashboard
Educational market-data visualizer and defined-risk strategy screener.
It never places orders and makes no guaranteed predictions. Strategy ideas are
rule-based scenario screens built from public data, not personalised advice.

Data sources: NSE public option-chain endpoints; Yahoo Finance (index, India VIX).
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
from plotly.subplots import make_subplots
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
            "CE_Bid": val(ce, "buyPrice1", "bidprice", "bidPrice"),
            "CE_Ask": val(ce, "sellPrice1", "askPrice", "askprice"),
            "PE_OI": val(pe, "openInterest", "oi"),
            "PE_ChgOI": val(pe, "changeinOpenInterest", "changeInOI", "oiChange"),
            "PE_Volume": val(pe, "totalTradedVolume", "volume"),
            "PE_LTP": val(pe, "lastPrice", "ltp"),
            "PE_Change": val(pe, "change"),
            "PE_IV": val(pe, "impliedVolatility", "iv"),
            "PE_BidQty": val(pe, "totalBuyQuantity", "bidQty", "bidQuantity"),
            "PE_AskQty": val(pe, "totalSellQuantity", "askQty", "askQuantity"),
            "PE_Bid": val(pe, "buyPrice1", "bidprice", "bidPrice"),
            "PE_Ask": val(pe, "sellPrice1", "askPrice", "askprice"),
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


def infer_strike_step(df: pd.DataFrame, spot: float) -> float:
    """Strike spacing near the money (50 for NIFTY, 100 for BANKNIFTY, ...)."""
    strikes = np.sort(df["Strike"].to_numpy(dtype=float))
    near = strikes[(strikes > spot * 0.95) & (strikes < spot * 1.05)]
    diffs = np.diff(near if len(near) > 2 else strikes)
    diffs = diffs[diffs > 0]
    return float(np.median(diffs)) if len(diffs) else 50.0


def make_analysis(df: pd.DataFrame, spot: float, window: int) -> tuple[pd.DataFrame, dict]:
    step = infer_strike_step(df, spot)
    atm = round(spot / step) * step
    view = df[(df["Strike"] >= atm - window * step) & (df["Strike"] <= atm + window * step)].copy()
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
        "step": step,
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


def make_price_chart(d, count, label="NIFTY"):
    view = d.tail(count)
    fig = go.Figure()
    fig.add_trace(go.Candlestick(
        x=view.index, open=view["Open"], high=view["High"],
        low=view["Low"], close=view["Close"], name=label,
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
        yaxis_title=f"{label} index value",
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



# ------------------------- Trade-planner analytics --------------------------
INDEX_META = {
    "NIFTY": {"yahoo": "^NSEI", "lot": 65, "proxy": False},
    "BANKNIFTY": {"yahoo": "^NSEBANK", "lot": 30, "proxy": False},
    "FINNIFTY": {"yahoo": "NIFTY_FIN_SERVICE.NS", "lot": 60, "proxy": False},
    # Yahoo has no NIFTY Midcap Select series; Midcap 50 is the closest liquid proxy.
    "MIDCPNIFTY": {"yahoo": "^NSEMDCP50", "lot": 120, "proxy": True},
}

_erf = np.vectorize(math.erf, otypes=[float])


def clip(value: float, lo: float = -1.0, hi: float = 1.0) -> float:
    return float(max(lo, min(hi, value)))


def market_is_open(now: datetime) -> bool:
    minutes = now.hour * 60 + now.minute
    return now.weekday() < 5 and 9 * 60 + 15 <= minutes <= 15 * 60 + 30


def norm_cdf(x):
    return 0.5 * (1.0 + _erf(np.asarray(x, dtype=float) / math.sqrt(2.0)))


def norm_pdf(x):
    x = np.asarray(x, dtype=float)
    return np.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def years_to_expiry(expiry: str, now: datetime) -> float:
    for fmt in ("%d-%b-%Y", "%d-%m-%Y", "%Y-%m-%d"):
        try:
            end = datetime.strptime(expiry, fmt).replace(hour=15, minute=30, tzinfo=IST)
            break
        except ValueError:
            continue
    else:
        raise ValueError(f"Unrecognised expiry format: {expiry}")
    # Floor at 15 minutes so Greeks stay finite on expiry day.
    return max((end - now).total_seconds(), 15 * 60) / (365.0 * 24 * 3600)


def black76(forward, strike, T, sigma, rate, is_call):
    """Black-76 price and Greeks on the implied forward.

    sigma is a decimal (0.14 = 14%). Vega is per 1 vol point and theta per
    calendar day. Invalid inputs (for example NSE IV of 0) give NaN.
    """
    forward = np.asarray(forward, dtype=float)
    strike = np.asarray(strike, dtype=float)
    sigma = np.asarray(sigma, dtype=float)
    valid = (sigma > 0) & (strike > 0) & (forward > 0) & (T > 0)
    sig = np.where(valid, sigma, np.nan)
    sqrt_t = math.sqrt(T)
    d1 = (np.log(forward / strike) + 0.5 * sig ** 2 * T) / (sig * sqrt_t)
    d2 = d1 - sig * sqrt_t
    disc = math.exp(-rate * T)
    pdf = norm_pdf(d1)
    if is_call:
        price = disc * (forward * norm_cdf(d1) - strike * norm_cdf(d2))
        delta = disc * norm_cdf(d1)
    else:
        price = disc * (strike * norm_cdf(-d2) - forward * norm_cdf(-d1))
        delta = -disc * norm_cdf(-d1)
    gamma = disc * pdf / (forward * sig * sqrt_t)
    vega = disc * forward * pdf * sqrt_t / 100.0
    theta = (rate * price - disc * forward * pdf * sig / (2.0 * sqrt_t)) / 365.0
    return price, delta, gamma, vega, theta


def implied_forward(chain: pd.DataFrame, spot: float, T: float, rate: float) -> float:
    """Forward implied by put-call parity on the strikes nearest to spot."""
    fallback = spot * math.exp(rate * T)
    order = np.argsort(np.abs(chain["Strike"].to_numpy(dtype=float) - spot))[:7]
    near = chain.iloc[order]
    near = near[(near["CE_LTP"] > 0) & (near["PE_LTP"] > 0)]
    if near.empty:
        return fallback
    forward = float((near["Strike"] + math.exp(rate * T) * (near["CE_LTP"] - near["PE_LTP"])).median())
    # Stale quotes can distort parity; fall back when the result is implausible.
    return forward if abs(forward / spot - 1) < 0.05 else fallback


def add_greeks(chain: pd.DataFrame, forward: float, T: float, rate: float) -> pd.DataFrame:
    out = chain.copy()
    strikes = out["Strike"].to_numpy(dtype=float)
    for side, is_call in (("CE", True), ("PE", False)):
        sigma = out[f"{side}_IV"].to_numpy(dtype=float) / 100.0
        _, delta, gamma, vega, theta = black76(forward, strikes, T, sigma, rate, is_call)
        out[f"{side}_Delta"], out[f"{side}_Gamma"] = delta, gamma
        out[f"{side}_Vega"], out[f"{side}_Theta"] = vega, theta
    return out


def compute_max_pain(chain: pd.DataFrame) -> tuple[float, pd.DataFrame]:
    """Settlement price that minimises total option-buyer payout (OI weighted)."""
    k = chain["Strike"].to_numpy(dtype=float)
    ce, pe = chain["CE_OI"].to_numpy(dtype=float), chain["PE_OI"].to_numpy(dtype=float)
    settle = k[:, None]
    pain = (np.maximum(settle - k[None, :], 0) * ce[None, :]).sum(axis=1) \
        + (np.maximum(k[None, :] - settle, 0) * pe[None, :]).sum(axis=1)
    return float(k[int(np.argmin(pain))]), pd.DataFrame({"Strike": k, "Pain": pain})


def oi_levels(chain: pd.DataFrame, spot: float, band: float, n: int = 3) -> dict:
    """Largest OI walls and freshest OI additions on each side of spot, within +/- band."""
    above = chain[(chain["Strike"] >= spot) & (chain["Strike"] <= spot + band)]
    below = chain[(chain["Strike"] <= spot) & (chain["Strike"] >= spot - band)]
    return {
        "resistance": above[above["CE_OI"] > 0].nlargest(n, "CE_OI")[["Strike", "CE_OI", "CE_ChgOI"]],
        "support": below[below["PE_OI"] > 0].nlargest(n, "PE_OI")[["Strike", "PE_OI", "PE_ChgOI"]],
        "fresh_calls": above[above["CE_ChgOI"] > 0].nlargest(n, "CE_ChgOI")[["Strike", "CE_ChgOI", "CE_OI"]],
        "fresh_puts": below[below["PE_ChgOI"] > 0].nlargest(n, "PE_ChgOI")[["Strike", "PE_ChgOI", "PE_OI"]],
    }


def iv_skew(chain_g: pd.DataFrame) -> tuple[float, float | None, float | None]:
    """25-delta put IV minus 25-delta call IV. Positive = downside protection is richer."""
    puts = chain_g[(chain_g["PE_IV"] > 0) & chain_g["PE_Delta"].notna()]
    calls = chain_g[(chain_g["CE_IV"] > 0) & chain_g["CE_Delta"].notna()]
    if puts.empty or calls.empty:
        return float("nan"), None, None
    put = puts.iloc[int(np.argmin(np.abs(puts["PE_Delta"].abs().to_numpy() - 0.25)))]
    call = calls.iloc[int(np.argmin(np.abs(calls["CE_Delta"].to_numpy() - 0.25)))]
    if abs(abs(put["PE_Delta"]) - 0.25) > 0.10 or abs(call["CE_Delta"] - 0.25) > 0.10:
        return float("nan"), None, None
    return float(put["PE_IV"] - call["CE_IV"]), float(put["Strike"]), float(call["Strike"])


def rsi_series(close: pd.Series, n: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / n, min_periods=n, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / n, min_periods=n, adjust=False).mean()
    return (100 - 100 / (1 + gain / loss.replace(0, np.nan))).fillna(50)


def daily_context(daily: pd.DataFrame | None, now: datetime) -> dict | None:
    """Daily trend, realised volatility and last completed session levels."""
    if daily is None or len(daily) < 55:
        return None
    close = daily["Close"].astype(float)
    ma20, ma50 = close.rolling(20).mean(), close.rolling(50).mean()
    last_close, m20, m50 = float(close.iloc[-1]), float(ma20.iloc[-1]), float(ma50.iloc[-1])
    in_progress = daily.index[-1].date() == now.date() and market_is_open(now)
    done = daily.iloc[-2] if in_progress else daily.iloc[-1]
    returns = np.log(close).diff().dropna()
    score = 0.5 * clip((last_close - m20) / (m20 * 0.02)) + 0.5 * clip((m20 - m50) / (m50 * 0.02))
    return {
        "close": last_close, "ma20": m20, "ma50": m50, "score": score,
        "rsi": float(rsi_series(close).iloc[-1]),
        "rv10": float(returns.tail(10).std() * math.sqrt(252) * 100),
        "rv20": float(returns.tail(20).std() * math.sqrt(252) * 100),
        "prev_high": float(done["High"]), "prev_low": float(done["Low"]), "prev_close": float(done["Close"]),
    }


def volatility_context(atm_iv: float, daily_ctx: dict | None, vix: pd.Series | None) -> dict:
    """Is option premium rich or cheap? Blends VIX percentile and ATM IV vs realised vol."""
    out = {"atm_iv": atm_iv, "vix": None, "vix_pct": None, "vix_rank": None,
           "rv10": None, "rv20": None, "iv_rv": None}
    parts = []
    if vix is not None and len(vix) >= 30:
        now_v = float(vix.iloc[-1])
        out["vix"] = now_v
        out["vix_pct"] = float((vix <= now_v).mean() * 100)
        lo, hi = float(vix.min()), float(vix.max())
        out["vix_rank"] = (now_v - lo) / (hi - lo) * 100 if hi > lo else 50.0
        parts.append((out["vix_pct"] - 50) / 50)
    if daily_ctx:
        out["rv10"], out["rv20"] = daily_ctx["rv10"], daily_ctx["rv20"]
        out["iv_rv"] = atm_iv - daily_ctx["rv20"]
        parts.append(clip(out["iv_rv"] / 5))
    score = float(np.mean(parts)) if parts else 0.0
    out["score"] = score
    out["regime"] = "Rich premium" if score >= 0.25 else "Cheap premium" if score <= -0.25 else "Normal premium"
    return out


def build_bias(stats, signal, walls, spot, max_pain, em_sigma, dte, rev_result, tech_last, daily_ctx) -> dict:
    """Weighted composite of independent factors, each scaled to -1 (bearish) .. +1 (bullish).

    Weights are judgement-based and have not been fitted or back-tested.
    """
    rows = []

    def add(name: str, reading: str, score: float, weight: float) -> None:
        rows.append({"Factor": name, "Reading": reading, "Score": clip(score), "Weight": weight})

    if signal["label"] != "INSUFFICIENT DATA":
        add("Option premium / OI flow", f"{signal['label']} ({signal['score']:+.2f})", signal["score"], 0.25)
    coi_total = abs(stats["pe_coi"]) + abs(stats["ce_coi"])
    if coi_total > 0:
        add("Fresh OI: put vs call writing",
            f"Change in OI: PE {fmt_indian(stats['pe_coi'])} vs CE {fmt_indian(stats['ce_coi'])}",
            (stats["pe_coi"] - stats["ce_coi"]) / coi_total, 0.10)
    if stats["oi_pcr"] > 0:
        add("OI put/call ratio", f"PCR {stats['oi_pcr']:.2f}", (stats["oi_pcr"] - 1) / 0.5, 0.10)
    if not walls["support"].empty and not walls["resistance"].empty:
        sup, res = float(walls["support"].iloc[0]["Strike"]), float(walls["resistance"].iloc[0]["Strike"])
        if res > sup:
            add("Position inside OI walls", f"Support {sup:,.0f} | Resistance {res:,.0f}",
                1 - 2 * (spot - sup) / (res - sup), 0.10)
    if em_sigma > 0:
        gravity = clip(1 - dte / 10, 0.2, 1.0)  # max pain matters more close to expiry
        add("Max-pain pull", f"Max pain {max_pain:,.0f} vs spot {spot:,.0f}",
            clip((max_pain - spot) / em_sigma) * gravity, 0.05)
    _, _, _, bull, bear, _ = rev_result
    add("Intraday reversal rules", f"Bullish {bull} | Bearish {bear} points", (bull - bear) / 6, 0.15)
    ema_gap = (tech_last["EMA9"] - tech_last["EMA21"]) / (0.001 * tech_last["Close"])
    rsi = float(tech_last["RSI"])
    add("Intraday trend (EMA / RSI)",
        f"EMA9 {'above' if ema_gap >= 0 else 'below'} EMA21 | RSI {rsi:.0f}",
        0.6 * clip(ema_gap) + 0.4 * clip((rsi - 50) / 20), 0.10)
    if daily_ctx:
        add("Daily trend (20 / 50-day average)",
            f"Close {'above' if daily_ctx['close'] >= daily_ctx['ma20'] else 'below'} 20DMA | "
            f"20DMA {'above' if daily_ctx['ma20'] >= daily_ctx['ma50'] else 'below'} 50DMA",
            daily_ctx["score"], 0.15)

    factors = pd.DataFrame(rows)
    factors["Weight"] = factors["Weight"] / factors["Weight"].sum()
    factors["Contribution"] = factors["Score"] * factors["Weight"]
    composite = float(factors["Contribution"].sum())
    decisive = factors[factors["Score"].abs() >= 0.1]
    if composite != 0 and not decisive.empty:
        same_side = np.sign(decisive["Score"]) == np.sign(composite)
        agreement = float(decisive.loc[same_side, "Weight"].sum() / decisive["Weight"].sum() * 100)
    else:
        agreement = 0.0
    label = "Bullish" if composite >= 0.2 else "Bearish" if composite <= -0.2 else "Neutral / range-bound"
    if abs(composite) >= 0.35 and agreement >= 70:
        confidence = "High"
    elif abs(composite) >= 0.2 and agreement >= 55:
        confidence = "Moderate"
    else:
        confidence = "Low"
    return {"factors": factors, "composite": composite, "label": label,
            "confidence": confidence, "agreement": agreement}


def level_ladder(spot, step, walls, max_pain, em_sigma, atm_strike, straddle, tech_last, daily_ctx) -> pd.DataFrame:
    items = []

    def add(source: str, price) -> None:
        if price is not None and pd.notna(price):
            items.append({"Source": source, "Price": float(price)})

    for _, row in walls["resistance"].iterrows():
        add(f"Call OI wall ({fmt_indian(row['CE_OI'])})", row["Strike"])
    for _, row in walls["support"].iterrows():
        add(f"Put OI wall ({fmt_indian(row['PE_OI'])})", row["Strike"])
    add("Max pain", max_pain)
    add("+1σ expected move", spot + em_sigma)
    add("-1σ expected move", spot - em_sigma)
    if straddle > 0:
        add("Straddle breakeven (upper)", atm_strike + straddle)
        add("Straddle breakeven (lower)", atm_strike - straddle)
    for name in ("R2", "R1", "P", "S1", "S2"):
        add(f"Pivot {name}", tech_last[name])
    if daily_ctx:
        add("Last session high", daily_ctx["prev_high"])
        add("Last session low", daily_ctx["prev_low"])
        add("Last session close", daily_ctx["prev_close"])
        add("20-day average", daily_ctx["ma20"])
        add("50-day average", daily_ctx["ma50"])
    ladder = pd.DataFrame(items)
    prices = ladder["Price"].to_numpy()
    tolerance = max(step, spot * 0.001)
    ladder["Confluence"] = [int((np.abs(prices - p) <= tolerance).sum() - 1) for p in prices]
    ladder = pd.concat([ladder, pd.DataFrame([{"Source": "▶ Spot", "Price": float(spot), "Confluence": 0}])])
    ladder = ladder.sort_values("Price", ascending=False).reset_index(drop=True)
    ladder["Distance (pts)"] = ladder["Price"] - spot
    ladder["Distance (%)"] = ladder["Distance (pts)"] / spot * 100
    return ladder


def build_trade_context(chain, stats, signal, rev_result, tech_last, daily, vix, spot, expiry, now, rate) -> dict:
    T = years_to_expiry(expiry, now)
    dte = T * 365.0
    step = float(stats["step"])
    forward = implied_forward(chain, spot, T, rate)
    chain_g = add_greeks(chain, forward, T, rate)

    atm_row = chain_g.iloc[int(np.argmin(np.abs(chain_g["Strike"].to_numpy(dtype=float) - spot)))]
    atm_strike = float(atm_row["Strike"])
    ivs = [float(atm_row[c]) for c in ("CE_IV", "PE_IV") if float(atm_row[c]) > 0]
    if not ivs:
        nearby = chain_g[(chain_g["Strike"] - spot).abs() <= 5 * step]
        ivs = [float(v) for v in pd.concat([nearby["CE_IV"], nearby["PE_IV"]]) if v > 0]
    if not ivs:
        raise RuntimeError("the option chain has no usable implied volatility")
    atm_iv = float(np.mean(ivs))
    em_sigma = forward * (atm_iv / 100.0) * math.sqrt(T)
    straddle = float(atm_row["CE_LTP"] + atm_row["PE_LTP"])
    band = max(3 * em_sigma, 0.02 * spot)

    walls = oi_levels(chain, spot, band)
    max_pain, pain = compute_max_pain(chain)
    skew, skew_put, skew_call = iv_skew(chain_g)
    daily_ctx = daily_context(daily, now)
    vix_close = vix["Close"].astype(float) if vix is not None and "Close" in vix else None
    vol = volatility_context(atm_iv, daily_ctx, vix_close)
    bias = build_bias(stats, signal, walls, spot, max_pain, em_sigma, dte, rev_result, tech_last, daily_ctx)
    ladder = level_ladder(spot, step, walls, max_pain, em_sigma, atm_strike, straddle, tech_last, daily_ctx)
    return {
        "spot": float(spot), "forward": forward, "basis": forward - spot, "T": T, "dte": dte, "rate": rate,
        "step": step, "atm_strike": atm_strike, "atm_iv": atm_iv, "em_sigma": em_sigma, "straddle": straddle,
        "band": band, "walls": walls, "max_pain": max_pain, "pain": pain, "chain_g": chain_g,
        "skew": skew, "skew_put": skew_put, "skew_call": skew_call, "daily": daily_ctx, "vol": vol,
        "vix_series": vix_close, "bias": bias, "ladder": ladder,
    }


STRATEGY_TEMPLATES = [
    {"key": "bull_call", "name": "Bull call spread", "tilt": 1, "vol": -1},
    {"key": "bull_put", "name": "Bull put spread", "tilt": 1, "vol": 1},
    {"key": "bear_put", "name": "Bear put spread", "tilt": -1, "vol": -1},
    {"key": "bear_call", "name": "Bear call spread", "tilt": -1, "vol": 1},
    {"key": "iron_condor", "name": "Iron condor", "tilt": 0, "vol": 1},
    {"key": "long_straddle", "name": "Long straddle", "tilt": 0, "vol": -1},
]


def shift_strike(strikes: np.ndarray, base: float, n: int) -> float:
    idx = int(np.argmin(np.abs(strikes - base)))
    return float(strikes[int(np.clip(idx + n, 0, len(strikes) - 1))])


def exec_price(row: pd.Series, side: str, action: str) -> float:
    """Buy at the ask / sell at the bid when a two-sided quote exists, else last traded price."""
    bid, ask = float(row[f"{side}_Bid"]), float(row[f"{side}_Ask"])
    if bid > 0 and ask >= bid:
        return ask if action == "BUY" else bid
    return float(row[f"{side}_LTP"])


def make_leg(ctx: dict, strike: float, side: str, action: str) -> dict | None:
    chain_g = ctx["chain_g"]
    rows = chain_g[chain_g["Strike"] == strike]
    if rows.empty:
        return None
    row = rows.iloc[0]
    price = exec_price(row, side, action)
    if price <= 0:
        return None
    iv = float(row[f"{side}_IV"]) if float(row[f"{side}_IV"]) > 0 else ctx["atm_iv"]
    _, delta, gamma, vega, theta = black76(ctx["forward"], strike, ctx["T"], iv / 100.0, ctx["rate"], side == "CE")
    bid, ask = float(row[f"{side}_Bid"]), float(row[f"{side}_Ask"])
    spread_pct = (ask - bid) / ((ask + bid) / 2) * 100 if bid > 0 and ask >= bid else float("nan")
    return {
        "Action": action, "Type": side, "Strike": float(strike), "Price": price, "IV": iv,
        "Delta": float(delta), "Gamma": float(gamma), "Vega": float(vega), "Theta": float(theta),
        "Volume": float(row[f"{side}_Volume"]), "OI": float(row[f"{side}_OI"]), "Spread%": spread_pct,
    }


def pick_anchor(ctx: dict, strikes: np.ndarray, side: str) -> tuple[float, bool]:
    """Short-strike anchor ~0.6 sigma out, preferring an OI wall that sits near that distance."""
    spot, em = ctx["spot"], ctx["em_sigma"]
    if side == "PE":
        target, walls = spot - 0.6 * em, ctx["walls"]["support"]["Strike"].tolist()
        candidates = [w for w in walls if w <= spot - 0.25 * em]
    else:
        target, walls = spot + 0.6 * em, ctx["walls"]["resistance"]["Strike"].tolist()
        candidates = [w for w in walls if w >= spot + 0.25 * em]
    if candidates:
        return float(min(candidates, key=lambda w: abs(w - target))), True
    anchor = float(strikes[int(np.argmin(np.abs(strikes - target)))])
    atm = ctx["atm_strike"]
    if side == "PE" and anchor >= atm:
        anchor = shift_strike(strikes, atm, -1)
    if side == "CE" and anchor <= atm:
        anchor = shift_strike(strikes, atm, 1)
    return anchor, False


def legs_for(key: str, ctx: dict, steps: int) -> tuple[list[tuple[str, str, float]], dict]:
    strikes = ctx["chain_g"]["Strike"].to_numpy(dtype=float)
    atm = ctx["atm_strike"]
    put_short, put_wall = pick_anchor(ctx, strikes, "PE")
    call_short, call_wall = pick_anchor(ctx, strikes, "CE")
    put_spread = [("SELL", "PE", put_short), ("BUY", "PE", shift_strike(strikes, put_short, -steps))]
    call_spread = [("SELL", "CE", call_short), ("BUY", "CE", shift_strike(strikes, call_short, steps))]
    specs = {
        "bull_call": [("BUY", "CE", atm), ("SELL", "CE", shift_strike(strikes, atm, steps))],
        "bull_put": put_spread,
        "bear_put": [("BUY", "PE", atm), ("SELL", "PE", shift_strike(strikes, atm, -steps))],
        "bear_call": call_spread,
        "iron_condor": put_spread + call_spread,
        "long_straddle": [("BUY", "CE", atm), ("BUY", "PE", atm)],
    }[key]
    return specs, {"put_wall": put_wall, "call_wall": call_wall}


def evaluate_strategy(legs: list[dict], ctx: dict, lot: int) -> dict:
    """Expiry payoff, breakevens, probability of profit (lognormal on ATM IV) and net Greeks."""
    forward, T = ctx["forward"], ctx["T"]
    sig_t = ctx["atm_iv"] / 100.0 * math.sqrt(T)
    strikes = [leg["Strike"] for leg in legs]
    lo = max(min(forward * math.exp(-5 * sig_t), min(strikes) * 0.97), 1.0)
    hi = max(forward * math.exp(5 * sig_t), max(strikes) * 1.03)
    grid = np.linspace(lo, hi, 1500)
    pnl = np.zeros_like(grid)
    for leg in legs:
        sign = 1 if leg["Action"] == "BUY" else -1
        intrinsic = np.maximum(grid - leg["Strike"], 0) if leg["Type"] == "CE" else np.maximum(leg["Strike"] - grid, 0)
        pnl += sign * (intrinsic - leg["Price"])

    right_slope, left_slope = pnl[-1] - pnl[-2], pnl[0] - pnl[1]
    max_profit = math.inf if right_slope > 1e-9 or left_slope > 1e-9 else float(pnl.max())
    max_loss = math.inf if right_slope < -1e-9 or left_slope < -1e-9 else float(-pnl.min())

    breakevens = []
    for i in range(len(grid) - 1):
        a, b = pnl[i], pnl[i + 1]
        if a == 0:
            breakevens.append(float(grid[i]))
        elif a * b < 0:
            breakevens.append(float(grid[i] - a * (grid[i + 1] - grid[i]) / (b - a)))

    mu = math.log(forward) - 0.5 * sig_t ** 2
    weights = np.exp(-((np.log(grid) - mu) ** 2) / (2 * sig_t ** 2)) / grid
    weights /= weights.sum()

    def signed(leg: dict, field: str) -> float:
        return (1 if leg["Action"] == "BUY" else -1) * leg[field]

    return {
        "grid": grid, "pnl": pnl,
        "net_premium": -sum(signed(leg, "Price") for leg in legs),
        "max_profit": max_profit, "max_loss": max_loss,
        "rr": max_profit / max_loss if math.isfinite(max_profit) and math.isfinite(max_loss) and max_loss > 0 else float("nan"),
        "breakevens": breakevens, "pop": float(weights[pnl > 0].sum() * 100),
        "delta": sum(signed(leg, "Delta") for leg in legs) * lot,
        "gamma": sum(signed(leg, "Gamma") for leg in legs) * lot,
        "theta": sum(signed(leg, "Theta") for leg in legs) * lot,
        "vega": sum(signed(leg, "Vega") for leg in legs) * lot,
    }


def strategy_warnings(legs: list[dict], ctx: dict) -> list[str]:
    notes = []
    for leg in legs:
        label = f"{leg['Strike']:,.0f} {leg['Type']}"
        if leg["Volume"] < 500:
            notes.append(f"Thin volume on {label} ({leg['Volume']:,.0f} contracts)")
        if pd.notna(leg["Spread%"]) and leg["Spread%"] > 8:
            notes.append(f"Wide bid/ask on {label} ({leg['Spread%']:.0f}% of mid)")
    unquoted = sum(1 for leg in legs if pd.isna(leg["Spread%"]))
    if unquoted:
        notes.append(f"No two-sided quote on {unquoted} leg(s); priced at the last traded price")
    if ctx["dte"] < 1:
        notes.append("Less than one day to expiry: gamma and slippage risk are very high")
    return notes


def explain_strategy(key: str, ctx: dict, legs: list[dict], metrics: dict, anchors: dict) -> str:
    spot, em = ctx["spot"], ctx["em_sigma"]
    shorts = [leg for leg in legs if leg["Action"] == "SELL"]
    bes = " and ".join(f"{b:,.0f}" for b in metrics["breakevens"]) or "n/a"

    def sigma_away(leg: dict) -> str:
        return f"{abs(leg['Strike'] - spot) / em:.1f}σ" if em > 0 else "n/a"

    if key == "bull_call":
        return (f"Defined-risk bullish view: buy the {legs[0]['Strike']:,.0f} call and sell the {legs[1]['Strike']:,.0f} call "
                f"to fund part of it. Needs spot above {bes} at expiry; profit is capped at the short strike.")
    if key == "bear_put":
        return (f"Defined-risk bearish view: buy the {legs[0]['Strike']:,.0f} put and sell the {legs[1]['Strike']:,.0f} put "
                f"to fund part of it. Needs spot below {bes} at expiry; profit is capped at the short strike.")
    if key == "bull_put":
        wall = " (at a put OI wall)" if anchors["put_wall"] else ""
        return (f"Collects premium with the short {shorts[0]['Strike']:,.0f} put{wall}, {sigma_away(shorts[0])} below spot. "
                f"Profits if spot holds above {bes} at expiry; loss is capped by the long put.")
    if key == "bear_call":
        wall = " (at a call OI wall)" if anchors["call_wall"] else ""
        return (f"Collects premium with the short {shorts[0]['Strike']:,.0f} call{wall}, {sigma_away(shorts[0])} above spot. "
                f"Profits if spot stays below {bes} at expiry; loss is capped by the long call.")
    if key == "iron_condor":
        put_s = next(leg for leg in shorts if leg["Type"] == "PE")
        call_s = next(leg for leg in shorts if leg["Type"] == "CE")
        return (f"Range trade: short strikes {put_s['Strike']:,.0f} PE ({sigma_away(put_s)} away) and {call_s['Strike']:,.0f} CE "
                f"({sigma_away(call_s)} away). Profits while spot finishes between {bes}; risk is capped by the wings.")
    return (f"Long volatility: pays only if spot finishes outside {bes}. Compare that distance with the "
            f"±{em:,.0f} point 1σ expected move; time decay works against the position every day.")


def build_strategies(ctx: dict, steps: int, lot: int, capital: float, risk_pct: float) -> list[dict]:
    bias, vol_score = ctx["bias"]["composite"], ctx["vol"]["score"]
    risk_budget = capital * risk_pct / 100.0
    results = []
    for template in STRATEGY_TEMPLATES:
        specs, anchors = legs_for(template["key"], ctx, steps)
        if len({(side, strike) for _, side, strike in specs}) < len(specs):
            continue  # strike list ran out, so a spread collapsed onto one strike
        legs = [make_leg(ctx, strike, side, action) for action, side, strike in specs]
        if any(leg is None for leg in legs):
            continue
        metrics = evaluate_strategy(legs, ctx, lot)
        warnings = strategy_warnings(legs, ctx)
        if template["tilt"] == 0:
            direction_fit = 1 - 2 * min(abs(bias) / 0.4, 1)
        else:
            direction_fit = clip(template["tilt"] * bias / 0.4)
        vol_fit = clip(template["vol"] * vol_score / 0.5)
        # Long-premium structures start with a small handicap: implied vol exceeds realised vol on average.
        handicap = 0.10 if template["vol"] < 0 else 0.0
        fit = 0.65 * direction_fit + 0.35 * vol_fit - handicap - min(0.08 * len(warnings), 0.3)
        loss_per_lot = metrics["max_loss"] * lot
        lots = int(risk_budget // loss_per_lot) if math.isfinite(loss_per_lot) and loss_per_lot > 0 else 0
        results.append({
            **template, "legs": legs, "metrics": metrics, "warnings": warnings, "fit": fit,
            "lots": lots, "why": explain_strategy(template["key"], ctx, legs, metrics, anchors),
        })
    return sorted(results, key=lambda s: s["fit"], reverse=True)


def strategy_label(strategy: dict) -> str:
    return " / ".join(
        f"{leg['Action'].title()} {leg['Strike']:,.0f}{leg['Type']}" for leg in strategy["legs"]
    )


def fmt_money(value: float) -> str:
    if not math.isfinite(value):
        return "Unlimited"
    return f"{'-' if value < 0 else ''}₹{abs(value):,.0f}"


GREEN, RED, BLUE, GREY = "#2ca02c", "#d62728", "#1f77b4", "#7f7f7f"


def add_marker(fig: go.Figure, x: float, text: str, color: str, row: int, dash: str = "dot") -> None:
    fig.add_vline(x=x, line_dash=dash, line_color=color, opacity=0.8)
    fig.add_annotation(x=x, y=1.0 + 0.075 * row, yref="paper", text=text, showarrow=False,
                       font=dict(size=11, color=color), yanchor="bottom")


def make_payoff_chart(strategy: dict, ctx: dict, lot: int) -> go.Figure:
    m = strategy["metrics"]
    grid, pnl = m["grid"], m["pnl"] * lot
    strikes = [leg["Strike"] for leg in strategy["legs"]]
    em = ctx["em_sigma"]
    lo, hi = min(ctx["spot"] - 3 * em, min(strikes) - 0.5 * em), max(ctx["spot"] + 3 * em, max(strikes) + 0.5 * em)
    keep = (grid >= lo) & (grid <= hi)
    x, y = grid[keep], pnl[keep]
    fig = go.Figure()
    fig.add_vrect(x0=ctx["spot"] - em, x1=ctx["spot"] + em, fillcolor=BLUE, opacity=0.07, line_width=0)
    fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name="±1σ expected move",
                             marker=dict(symbol="square", size=12, color="rgba(31,119,180,0.25)")))
    fig.add_trace(go.Scatter(x=x, y=np.where(y >= 0, y, 0), mode="lines", line=dict(width=0), fill="tozeroy",
                             fillcolor="rgba(44,160,44,0.30)", hoverinfo="skip", showlegend=False))
    fig.add_trace(go.Scatter(x=x, y=np.where(y < 0, y, 0), mode="lines", line=dict(width=0), fill="tozeroy",
                             fillcolor="rgba(214,39,40,0.30)", hoverinfo="skip", showlegend=False))
    fig.add_trace(go.Scatter(x=x, y=y, mode="lines", line=dict(color="#222", width=2), name="P&L at expiry",
                             hovertemplate="Index %{x:,.0f}<br>P&L ₹%{y:,.0f}<extra></extra>"))
    fig.add_hline(y=0, line_color=GREY, line_width=1)
    for strike in sorted(set(strikes)):
        fig.add_vline(x=strike, line_dash="dot", line_color=GREY, opacity=0.5)
    fig.add_vline(x=ctx["spot"], line_dash="dash", line_color=BLUE, annotation_text=f"Spot {ctx['spot']:,.0f}", annotation_position="top")
    for be in m["breakevens"]:
        step = 0.02 * em
        slope = np.interp(be + step, grid, pnl) - np.interp(be - step, grid, pnl)
        fig.add_trace(go.Scatter(x=[be], y=[0], mode="markers+text", marker=dict(size=9, color="#222"),
                                 text=[f"BE {be:,.0f}"], textposition="bottom right" if slope >= 0 else "bottom left",
                                 showlegend=False, hoverinfo="skip"))
    fig.update_layout(height=380, margin=dict(l=10, r=10, t=40, b=10), xaxis_title="Index level at expiry",
                      yaxis_title=f"P&L per lot (₹, 1 lot = {lot} units)", title=strategy["name"], hovermode="x unified")
    return fig


def make_bias_chart(bias: dict) -> go.Figure:
    f = pd.DataFrame(bias["factors"]).iloc[::-1]
    fig = go.Figure(go.Bar(
        x=f["Contribution"], y=f["Factor"], orientation="h",
        marker_color=[GREEN if v >= 0 else RED for v in f["Contribution"]],
        text=[f"{v:+.2f}" for v in f["Contribution"]], textposition="outside",
        hovertemplate="%{y}<br>Weighted contribution %{x:+.3f}<extra></extra>",
    ))
    fig.add_vline(x=0, line_color=GREY)
    reach = max(float(f["Contribution"].abs().max()), 0.05) * 1.4
    fig.update_traces(cliponaxis=False)
    fig.update_layout(height=340, margin=dict(l=10, r=40, t=40, b=10), title=f"What drives the bias ({bias['composite']:+.2f})",
                      xaxis=dict(range=[-reach, reach]), xaxis_title="Weighted contribution (bearish ◂ ▸ bullish)")
    return fig


def make_levels_chart(ctx: dict) -> go.Figure:
    spot, em, band = ctx["spot"], ctx["em_sigma"], ctx["band"]
    df = ctx["chain_g"]
    df = df[(df["Strike"] >= spot - band) & (df["Strike"] <= spot + band)]
    fig = go.Figure()
    fig.add_vrect(x0=spot - em, x1=spot + em, fillcolor=BLUE, opacity=0.08, line_width=0)
    fig.add_trace(go.Bar(x=df["Strike"], y=df["CE_OI"], name="Call OI (resistance)", marker_color=RED, opacity=0.75))
    fig.add_trace(go.Bar(x=df["Strike"], y=df["PE_OI"], name="Put OI (support)", marker_color=GREEN, opacity=0.75))
    add_marker(fig, spot, f"Spot {spot:,.0f}", BLUE, 0, "dash")
    add_marker(fig, ctx["max_pain"], f"Max pain {ctx['max_pain']:,.0f}", "#9467bd", 1)
    if not ctx["walls"]["support"].empty:
        support = float(ctx["walls"]["support"].iloc[0]["Strike"])
        add_marker(fig, support, f"Top support {support:,.0f}", GREEN, 2)
    if not ctx["walls"]["resistance"].empty:
        resistance = float(ctx["walls"]["resistance"].iloc[0]["Strike"])
        add_marker(fig, resistance, f"Top resistance {resistance:,.0f}", RED, 3)
    fig.update_layout(height=420, barmode="group", margin=dict(l=10, r=10, t=110, b=10), xaxis_title="Strike",
                      yaxis_title="Open interest (contracts)", legend=dict(orientation="h", y=-0.25))
    return fig


def make_pain_chart(ctx: dict) -> go.Figure:
    pain = ctx["pain"]
    pain = pain[(pain["Strike"] >= ctx["spot"] - ctx["band"]) & (pain["Strike"] <= ctx["spot"] + ctx["band"])]
    fig = go.Figure(go.Scatter(x=pain["Strike"], y=pain["Pain"] / 1e7, mode="lines", line=dict(color="#9467bd", width=2), name="Total payout"))
    fig.add_vline(x=ctx["max_pain"], line_dash="dot", line_color="#9467bd", annotation_text=f"Max pain {ctx['max_pain']:,.0f}")
    fig.add_vline(x=ctx["spot"], line_dash="dash", line_color=BLUE, annotation_text="Spot", annotation_position="bottom")
    fig.update_layout(height=320, margin=dict(l=10, r=10, t=40, b=10), title="Max-pain curve: option-buyer payout if expiry settles at each strike",
                      xaxis_title="Settlement level", yaxis_title="Payout (relative units)")
    return fig


def make_smile_chart(ctx: dict) -> go.Figure:
    spot, band = ctx["spot"], ctx["band"]
    df = ctx["chain_g"]
    df = df[(df["Strike"] >= spot - band) & (df["Strike"] <= spot + band)]
    fig = go.Figure()
    for side, color, name in (("CE", RED, "Call IV (OTM)"), ("PE", GREEN, "Put IV (OTM)")):
        otm = df["Strike"] >= spot if side == "CE" else df["Strike"] <= spot
        d = df[otm & (df[f"{side}_IV"] > 0)]
        fig.add_trace(go.Scatter(x=d["Strike"], y=d[f"{side}_IV"], mode="lines+markers", name=name, line=dict(color=color)))
    fig.add_vline(x=spot, line_dash="dash", line_color=BLUE, annotation_text="Spot")
    fig.update_layout(height=340, margin=dict(l=10, r=10, t=40, b=10), title="Implied-volatility smile (out-of-the-money options)",
                      xaxis_title="Strike", yaxis_title="IV (%)", legend=dict(orientation="h", y=-0.2))
    return fig


GREEK_CHOICES = {
    "Delta": ("Delta", "Delta (change per index point)"),
    "Gamma": ("Gamma", "Gamma (delta change per point)"),
    "Theta": ("Theta", "Theta (index points lost per calendar day)"),
    "Vega": ("Vega", "Vega (index points per 1 vol point)"),
}


def make_greeks_chart(ctx: dict, greek: str) -> go.Figure:
    spot, band = ctx["spot"], ctx["band"]
    df = ctx["chain_g"]
    df = df[(df["Strike"] >= spot - band) & (df["Strike"] <= spot + band)]
    col, title = GREEK_CHOICES[greek]
    fig = go.Figure()
    for side, color in (("CE", RED), ("PE", GREEN)):
        d = df[df[f"{side}_{col}"].notna()]
        fig.add_trace(go.Scatter(x=d["Strike"], y=d[f"{side}_{col}"], mode="lines+markers", name=side, line=dict(color=color)))
    fig.add_vline(x=spot, line_dash="dash", line_color=BLUE, annotation_text="Spot")
    fig.update_layout(height=340, margin=dict(l=10, r=10, t=40, b=10), title=title, xaxis_title="Strike", legend=dict(orientation="h", y=-0.2))
    return fig


def make_vix_chart(ctx: dict) -> go.Figure:
    vix = ctx["vix_series"]
    fig = go.Figure(go.Scatter(x=vix.index, y=vix.values, mode="lines", line=dict(color=BLUE), name="India VIX"))
    x0, x1 = vix.index.min(), vix.index.max()
    fig.add_trace(go.Scatter(x=[x0, x1], y=[float(vix.median())] * 2, mode="lines", line=dict(color=GREY, dash="dot"),
                             name=f"1-year median {float(vix.median()):.1f}"))
    fig.add_trace(go.Scatter(x=[x0, x1], y=[ctx["atm_iv"]] * 2, mode="lines", line=dict(color=RED, dash="dash"),
                             name=f"This expiry's ATM IV {ctx['atm_iv']:.1f}"))
    fig.update_layout(height=340, margin=dict(l=10, r=10, t=40, b=10), title="India VIX, 1 year", yaxis_title="VIX",
                      legend=dict(orientation="h", y=-0.2))
    return fig


# --------------------------- Unified Streamlit app ---------------------------
st.set_page_config(page_title="NIFTY Unified Market Dashboard", page_icon="📊", layout="wide")
st.title("📊 NIFTY Unified Market Dashboard")
st.caption("Options premium/OI flow + volatility + defined-risk trade planner + technical reversal signals | Educational only, not investment advice")

with st.sidebar:
    st.header("Dashboard settings")
    symbol = st.selectbox("Underlying", list(INDEX_META))
    expiry = None
    refresh_seconds = st.select_slider("Auto-refresh (seconds)", options=[60, 120, 180, 300, 600], value=300)
    run_refresh = st.checkbox("Enable auto-refresh", value=True)
    strike_window = st.slider("Strikes either side of ATM", 5, 20, 10)
    candle_count = st.slider("Technical candles to display", 30, 150, 75, 5)
    st.caption("NSE may rate-limit requests. Yahoo Finance intraday data can be delayed or unavailable.")
    st.header("Trade planner")
    lot_size = int(st.number_input(f"{symbol} lot size", min_value=1, value=INDEX_META[symbol]["lot"], step=1, key=f"lot_{symbol}",
                                   help="Default is the lot size at the time of writing. Verify it against the current NSE contract specification."))
    spread_steps = st.slider("Spread width (strikes)", 1, 6, 2, help="Distance between the short and long strike of each spread, counted in listed strikes.")
    capital = float(st.number_input("Trading capital (₹)", min_value=10000, value=500000, step=50000))
    risk_pct = float(st.slider("Max risk per trade (% of capital)", 0.25, 5.0, 1.0, 0.25))
    rate_pct = float(st.number_input("Risk-free rate (%)", min_value=0.0, max_value=15.0, value=6.5, step=0.25))

if run_refresh:
    st_autorefresh(interval=int(refresh_seconds * 1000), key="unified_refresh")


def yahoo_download(ticker: str, **kwargs) -> pd.DataFrame:
    d = yf.download(ticker, auto_adjust=False, progress=False, **kwargs)
    if d.empty:
        raise RuntimeError(f"Yahoo Finance returned no data for {ticker}.")
    if isinstance(d.columns, pd.MultiIndex):
        d.columns = d.columns.get_level_values(0)
    return d


@st.cache_data(ttl=60, show_spinner=False)
def fetch_intraday_data(ticker: str):
    d = yahoo_download(ticker, period="5d", interval="5m", prepost=False)
    required = ["Open", "High", "Low", "Close", "Volume"]
    missing = [c for c in required if c not in d.columns]
    if missing:
        raise RuntimeError(f"Yahoo Finance data is missing columns: {missing}")
    d = d[required].dropna(subset=["Open", "High", "Low", "Close"]).copy()
    d.index = pd.to_datetime(d.index)
    return d


@st.cache_data(ttl=900, show_spinner=False)
def fetch_daily_data(ticker: str):
    return yahoo_download(ticker, period="1y", interval="1d")[["Open", "High", "Low", "Close"]].dropna()


def optional_fetch(fetcher, *args):
    """Daily history and VIX only add context, so a failure should not stop the dashboard."""
    try:
        return fetcher(*args)
    except Exception:
        return None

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
        technical = add_indicators(fetch_intraday_data(INDEX_META[symbol]["yahoo"]))
        if len(technical) < 30:
            raise RuntimeError("Not enough 5-minute candles for technical reversal analysis.")
        rev_result = assess_reversal(technical)
        daily_data = optional_fetch(fetch_daily_data, INDEX_META[symbol]["yahoo"])
        vix_data = optional_fetch(fetch_daily_data, "^INDIAVIX")
except Exception as exc:
    st.error(f"Unable to load one or more data sources: {exc}")
    st.info("NSE option-chain access and Yahoo Finance intraday data are independent. NSE may rate-limit requests; Yahoo data may be delayed or unavailable. Retry later.")
    st.stop()

now = datetime.now(IST)
last = technical.iloc[-1]
rev_label, rev_direction, rev_score, bull_score, bear_score, rev_reasons = rev_result

# The planner is additive: if it fails, the rest of the dashboard still renders.
ctx, strategies, planner_error = None, [], None
try:
    ctx = build_trade_context(chain, stats, signal, rev_result, last, daily_data, vix_data, option_spot, expiry, now, rate_pct / 100.0)
    strategies = build_strategies(ctx, spread_steps, lot_size, capital, risk_pct)
except Exception as exc:
    planner_error = f"{type(exc).__name__}: {exc}"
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


def fit_read(fit: float) -> str:
    return "Good match" if fit >= 0.45 else "Moderate" if fit >= 0.2 else "Weak"


def fmt_opt(value, spec: str, suffix: str = "") -> str:
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return "N/A"
    return f"{value:{spec}}{suffix}"


# --------------------------- Trade planner summary ---------------------------
st.divider()
st.header("🎯 Trade planner (educational)")
if ctx is None:
    st.warning(f"The trade planner is unavailable for this scan ({planner_error}). The rest of the dashboard is unaffected.")
else:
    bias, vol = ctx["bias"], ctx["vol"]
    if not market_is_open(now):
        st.info("The market is closed, so premiums, bid/ask and OI are last-session values. Treat prices below as indicative only.")
    if INDEX_META[symbol]["proxy"]:
        st.info(f"Yahoo Finance has no series for {symbol}. Technical and daily context use its closest liquid proxy ({INDEX_META[symbol]['yahoo']}); option-chain numbers are exact.")
    headline = f"**{bias['label']} bias ({bias['confidence'].lower()} confidence), {vol['regime'].lower()}.**"
    best = strategies[0] if strategies else None
    if best is not None and best["fit"] >= 0.2:
        st.success(f"{headline} Best-fitting defined-risk structure: **{best['name']}** ({strategy_label(best)}), fit {best['fit']:+.2f}. See the *Strategy ideas* tab.")
    else:
        st.info(f"{headline} No defined-risk structure fits both the direction and the volatility regime well. Staying flat is a valid decision.")

    top = st.columns(6)
    top[0].metric("Directional bias", f"{bias['composite']:+.2f}", bias["label"], delta_color="off")
    top[1].metric("Confidence", bias["confidence"], f"{bias['agreement']:.0f}% of factors agree", delta_color="off")
    top[2].metric("Premium regime", vol["regime"])
    top[3].metric("ATM IV", f"{ctx['atm_iv']:.1f}%")
    top[4].metric("India VIX", fmt_opt(vol["vix"], ".2f"), f"{vol['vix_pct']:.0f}th percentile (1y)" if vol["vix_pct"] is not None else None, delta_color="off")
    top[5].metric("IV − 20d realised vol", fmt_opt(vol["iv_rv"], "+.1f", " pts"))

    sup, res = ctx["walls"]["support"], ctx["walls"]["resistance"]
    em, spot_now = ctx["em_sigma"], ctx["spot"]
    low = st.columns(6)
    low[0].metric("1σ expected move", f"±{em:,.0f} pts", f"{em / spot_now * 100:.2f}% to expiry", delta_color="off")
    low[1].metric("1σ range", f"{spot_now - em:,.0f} – {spot_now + em:,.0f}")
    low[2].metric("ATM straddle", f"{ctx['straddle']:,.0f} pts")
    low[3].metric("Max pain", f"{ctx['max_pain']:,.0f}")
    low[4].metric("Support / resistance", f"{sup.iloc[0]['Strike']:,.0f} / {res.iloc[0]['Strike']:,.0f}" if not sup.empty and not res.empty else "N/A")
    low[5].metric("Days to expiry", f"{ctx['dte']:.1f}")

    chart_col, table_col = st.columns([3, 2])
    with chart_col:
        st.plotly_chart(make_bias_chart(bias), use_container_width=True)
    with table_col:
        st.dataframe(pd.DataFrame(bias["factors"]).round(3), use_container_width=True, hide_index=True, height=340)
    st.caption("Each factor is scored from -1 (bearish) to +1 (bullish) and combined with fixed, judgement-based weights. The weights are not fitted or back-tested, so read the bias as a structured checklist rather than a forecast.")

# Existing option-chain and technical diagnostics remain available below the planner.
tab_ideas, tab_vol, tab_levels, tab1, tab2, tab3 = st.tabs(["Strategy ideas", "Volatility & Greeks", "Key levels", "Options flow", "Technical charts", "Raw data & notes"])

with tab_ideas:
    if ctx is None:
        st.info("Strategy ideas need the trade-planner data, which is unavailable for this scan.")
    elif not strategies:
        st.warning("No defined-risk structure could be priced from this chain (missing quotes or too few listed strikes)." + (f" Details: {planner_error}" if planner_error else ""))
    else:
        st.caption(
            f"Six defined-risk templates priced at executable quotes (buy at ask, sell at bid; last price when there is no two-sided quote), ranked by fit with the bias and premium regime above. "
            f"Amounts are per position of 1 lot = {lot_size} units. Naked option selling is intentionally excluded."
        )
        board = pd.DataFrame([{
            "Rank": i + 1,
            "Strategy": s["name"],
            "Legs": strategy_label(s),
            "Fit": round(s["fit"], 2),
            "Fit read": fit_read(s["fit"]),
            "Net credit (+) / debit (−)": f"{s['metrics']['net_premium'] * lot_size:+,.0f}",
            "Max profit": fmt_money(s["metrics"]["max_profit"] * lot_size),
            "Max loss": fmt_money(s["metrics"]["max_loss"] * lot_size),
            "Reward / risk": fmt_opt(s["metrics"]["rr"], ".2f"),
            "Prob. of profit %": round(s["metrics"]["pop"], 1),
            "Lots within risk budget": s["lots"],
        } for i, s in enumerate(strategies)])
        st.dataframe(board, use_container_width=True, hide_index=True)

        pick = st.selectbox("Inspect a strategy", list(range(len(strategies))),
                            format_func=lambda i: f"{i + 1}. {strategies[i]['name']}: {strategy_label(strategies[i])}")
        s, m = strategies[pick], strategies[pick]["metrics"]
        st.markdown(f"**Why this structure:** {s['why']}")
        k = st.columns(5)
        k[0].metric("Net credit" if m["net_premium"] > 0 else "Net debit", fmt_money(abs(m["net_premium"]) * lot_size))
        k[1].metric("Max profit", fmt_money(m["max_profit"] * lot_size))
        k[2].metric("Max loss", fmt_money(m["max_loss"] * lot_size))
        k[3].metric("Probability of profit", f"{m['pop']:.0f}%")
        k[4].metric("Breakeven(s)", " / ".join(f"{b:,.0f}" for b in m["breakevens"]) or "N/A")
        g = st.columns(4)
        g[0].metric("Net delta (₹ per point)", f"{m['delta']:+,.1f}")
        g[1].metric("Net gamma (delta per point)", f"{m['gamma']:+.4f}")
        g[2].metric("Net theta (₹ per day)", f"{m['theta']:+,.0f}")
        g[3].metric("Net vega (₹ per vol point)", f"{m['vega']:+,.0f}")
        st.plotly_chart(make_payoff_chart(s, ctx, lot_size), use_container_width=True)

        legs = pd.DataFrame(s["legs"])[["Action", "Type", "Strike", "Price", "IV", "Delta", "Volume", "OI", "Spread%"]]
        st.dataframe(legs.round({"Price": 2, "IV": 2, "Delta": 3, "Spread%": 1}), use_container_width=True, hide_index=True)
        for note in s["warnings"]:
            st.warning(note)

        risk_budget = capital * risk_pct / 100.0
        loss_one_lot = m["max_loss"] * lot_size
        if s["lots"] >= 1:
            st.success(f"Position size: **{s['lots']} lot(s)** puts at most {fmt_money(s['lots'] * loss_one_lot)} at risk, inside your {fmt_money(risk_budget)} budget ({risk_pct:g}% of {fmt_money(capital)}). Margin is not modelled; check your broker's requirement.")
        else:
            st.warning(f"One lot risks {fmt_money(loss_one_lot)}, which is above your {fmt_money(risk_budget)} risk budget. Narrow the spread width, raise the budget or skip this idea.")
        if m["net_premium"] > 0:
            st.caption("Illustrative rule of thumb for credit spreads: many traders close near 50% of the credit received and exit early if the index closes beyond the short strike or the bias flips. Decide your exit before entering.")
        else:
            st.caption("Illustrative rule of thumb for debit structures: time decay works against you every day, so decide in advance when to cut (for example at 50% of the premium paid) and when the thesis is invalidated.")

    with st.expander("How to read this, and what it does not do"):
        st.markdown(
            "- **Fit** blends how well the structure matches the directional bias (65%) and the premium regime (35%), with small penalties for illiquid legs and a small handicap for buying premium. It is **not** a probability of profit.\n"
            "- **Probability of profit** uses a lognormal distribution centred on the option-implied forward with the ATM implied volatility. It ignores skew and fat tails, so it flatters credit spreads whose short strike carries a higher IV.\n"
            "- **Payoffs are at expiry.** Before expiry the position value depends on time and volatility; use the Greeks to see sensitivity.\n"
            "- **Not included:** brokerage, STT and other charges, slippage, margin, early-assignment or settlement rules, and your own tax position.\n"
            "- **Lot sizes change.** The default is editable in the sidebar; verify it against the NSE contract specification.\n"
            "- This is an educational screener, not personalised investment advice."
        )

with tab_vol:
    if ctx is None:
        st.info("Volatility analytics are unavailable for this scan.")
    else:
        vol = ctx["vol"]
        skew_txt = f"{ctx['skew']:+.2f} pts ({ctx['skew_put']:,.0f} put vs {ctx['skew_call']:,.0f} call)" if pd.notna(ctx["skew"]) else "N/A"
        measures = pd.DataFrame([
            ("ATM implied volatility", f"{ctx['atm_iv']:.2f}%", "Annualised move priced into this expiry's at-the-money options."),
            ("India VIX", fmt_opt(vol["vix"], ".2f"), "Benchmark 30-day implied volatility for NIFTY."),
            ("VIX percentile / range rank (1y)", f"{fmt_opt(vol['vix_pct'], '.0f', '%')} / {fmt_opt(vol['vix_rank'], '.0f', '%')}", "Low means options are cheap versus the past year; high means expensive."),
            ("Realised vol, 10-day / 20-day", f"{fmt_opt(vol['rv10'], '.1f', '%')} / {fmt_opt(vol['rv20'], '.1f', '%')}", "How much the index actually moved, annualised from daily closes."),
            ("IV − 20-day realised vol", fmt_opt(vol["iv_rv"], "+.1f", " pts"), "Above zero: options price more movement than recently delivered (favours sellers on average). Below zero: premium looks cheap."),
            ("25-delta skew (put IV − call IV)", skew_txt, "Positive: downside puts are richer than upside calls, i.e. demand for protection."),
            ("Option-implied forward / basis", f"{ctx['forward']:,.1f} / {ctx['basis']:+,.1f}", "Forward derived from put-call parity; basis is forward minus spot."),
            ("ATM straddle", f"{ctx['straddle']:,.1f} pts ({ctx['straddle'] / ctx['spot'] * 100:.2f}% of spot)", "Cost of the market's expected absolute move to expiry; compare with the 1σ move."),
        ], columns=["Measure", "Value", "How to read it"])
        st.dataframe(measures, use_container_width=True, hide_index=True)
        if symbol != "NIFTY":
            st.caption(f"India VIX measures NIFTY 50 options. For {symbol} it is only a market-wide proxy, so lean on ATM IV versus realised volatility of {symbol} itself.")
        left, right = st.columns(2)
        with left:
            st.plotly_chart(make_smile_chart(ctx), use_container_width=True)
        with right:
            if ctx["vix_series"] is not None:
                st.plotly_chart(make_vix_chart(ctx), use_container_width=True)
            else:
                st.info("India VIX history could not be loaded from Yahoo Finance.")
        greek = st.radio("Greeks by strike", list(GREEK_CHOICES), horizontal=True)
        st.plotly_chart(make_greeks_chart(ctx, greek), use_container_width=True)
        st.caption("Greeks use the Black-76 model on the option-implied forward and each strike's own implied volatility. Deep in-the-money strikes with no reported IV are left blank.")

with tab_levels:
    if ctx is None:
        st.info("Key levels are unavailable for this scan.")
    else:
        st.subheader("Open-interest walls and the expected-move band")
        st.plotly_chart(make_levels_chart(ctx), use_container_width=True)
        st.caption("The shaded band is the ±1σ expected move to expiry. Heavy put OI marks where writers defend support and heavy call OI where they defend resistance; walls can be rolled or abandoned quickly, so treat them as context.")
        st.subheader("Level ladder")
        st.caption(f"Confluence counts how many other levels sit within {max(ctx['step'], ctx['spot'] * 0.001):,.0f} points of that level, so a higher number marks a more crowded price zone.")
        st.dataframe(ctx["ladder"].round(2), use_container_width=True, hide_index=True)
        left, right = st.columns(2)
        with left:
            st.plotly_chart(make_pain_chart(ctx), use_container_width=True)
        with right:
            st.markdown("**Freshest put writing below spot**")
            st.dataframe(ctx["walls"]["fresh_puts"], use_container_width=True, hide_index=True)
            st.markdown("**Freshest call writing above spot**")
            st.dataframe(ctx["walls"]["fresh_calls"], use_container_width=True, hide_index=True)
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
    st.subheader(f"{symbol} technical price and reversal levels")
    if INDEX_META[symbol]["proxy"]:
        st.caption(f"Technical data uses the closest available proxy ({INDEX_META[symbol]['yahoo']}).")
    st.plotly_chart(make_price_chart(technical, candle_count, symbol), use_container_width=True)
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
        st.warning("VWAP is unavailable because Yahoo Finance did not provide meaningful index volume. VWAP-based checks are skipped.")

with tab3:
    st.subheader("Latest technical indicator values")
    st.dataframe(technical[["Open", "High", "Low", "Close", "RSI", "EMA9", "EMA21", "MACD", "MACD_Signal", "VWAP"]].tail(20).round(2), use_container_width=True)
    st.subheader("Selected option-chain rows")
    cols = ["Strike", "CE_LTP", "CE_Change", "CE_Volume", "CE_OI", "CE_ChgOI", "CE_IV", "PE_IV", "PE_ChgOI", "PE_OI", "PE_Volume", "PE_Change", "PE_LTP"]
    st.dataframe(option_view[cols], use_container_width=True, hide_index=True)
    st.caption("Important limitations: NSE can block automated requests; Yahoo Finance intraday data may be delayed or incomplete; the snapshot timeline is session-local; scores are heuristics and not probabilities; this application does not place orders or provide guaranteed predictions.")

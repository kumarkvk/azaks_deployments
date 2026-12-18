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


st.set_page_config(page_title="NIFTY Options Flow", page_icon="📊", layout="wide")
st.title("📊 NSE Options Flow Dashboard")
st.caption("Educational market-data analysis • NSE public data • No trade recommendations or order placement")

with st.sidebar:
    st.header("Dashboard settings")
    symbol = st.selectbox("Underlying", ["NIFTY", "BANKNIFTY", "FINNIFTY", "MIDCPNIFTY"])
    refresh_seconds = st.select_slider("Auto-refresh (seconds)", options=[60, 120, 180, 300, 600], value=300)
    window = st.slider("Strikes either side of ATM", min_value=5, max_value=20, value=10)
    run_refresh = st.checkbox("Enable auto-refresh", value=True)
    st.button("🔄 Refresh now", use_container_width=True)
    st.caption("NSE can rate-limit automated requests. If blocked, wait and retry; do not reduce the interval aggressively.")

if run_refresh:
    st_autorefresh(interval=refresh_seconds * 1000, key="nse_refresh")

try:
    with st.spinner("Connecting to NSE and loading option chain..."):
        expiries = get_expiries(symbol)
        default_expiry = expiries[0]
        expiry = st.sidebar.selectbox("Expiry", expiries, index=0)
        chain, spot, nse_timestamp = get_chain(symbol, expiry)
        if spot <= 0:
            # Try the alternate top-level spot field; if still missing, don't invent it.
            raise RuntimeError("NSE response did not include the underlying spot value.")
        view, stats = make_analysis(chain, spot, window)
        signal = calculate_market_signal(view)
        flow = previous_snapshot_delta(chain)
except Exception as exc:
    st.error(f"Unable to load NSE data: {exc}")
    st.info("Check your internet connection, wait a few minutes if NSE has rate-limited the request, and retry. NSE's public API can change without notice.")
    st.stop()

now = datetime.now(IST)
spot_history = remember_spot(spot, now)
signal_history = remember_signal(signal["score"], signal["label"], now)
st.caption(f"{symbol} | Expiry: {expiry} | App scan: {now:%d-%b-%Y %H:%M:%S IST} | NSE timestamp: {nse_timestamp or 'not supplied'}")

# Directional buildup interpretation
st.subheader("Market buildup interpretation (heuristic)")
s1, s2, s3, s4 = st.columns(4)
s1.metric("OI / premium score", f"{signal['score']:+.2f}")
s2.metric("Buildup reading", signal["label"])
s3.metric("Weighted agreement", f"{signal['agreement']:.0f}%")
s4.metric("Valid observations", f"{signal['observations']}")
st.caption("Score ranges from -1 (bearish option-buildup pattern) to +1 (bullish pattern). It weights conventional CE/PE premium-change and OI-change combinations by OI change and volume. It is not a probability or a validated forecast.")

# Compact score gauge + score timeline. History is retained for this app session.
score_col, timeline_col = st.columns([1, 2])
with score_col:
    score_gauge = go.Figure(go.Indicator(
        mode="gauge+number",
        value=float(signal["score"]),
        number={"valueformat": "+.2f"},
        title={"text": "Current OI / Premium Score"},
        gauge={
            "axis": {"range": [-1, 1], "tickvals": [-1, -0.5, 0, 0.5, 1]},
            "bar": {"color": "#2878B5"},
            "steps": [
                {"range": [-1, -0.35], "color": "#FADBD8"},
                {"range": [-0.35, 0.35], "color": "#FDEBD0"},
                {"range": [0.35, 1], "color": "#D5F5E3"},
            ],
            "threshold": {"line": {"color": "#333333", "width": 3}, "thickness": 0.8, "value": 0},
        },
    ))
    score_gauge.update_layout(height=220, margin=dict(l=15, r=15, t=45, b=10))
    st.plotly_chart(score_gauge, use_container_width=True)
with timeline_col:
    st.markdown("**Score timeline (one point per dashboard scan)**")
    if len(signal_history) > 1:
        score_line = px.line(signal_history, x="Time", y="Score", markers=True,
                             hover_data=["Reading"], title="OI / Premium Score over time")
        score_line.update_yaxes(range=[-1.05, 1.05], zeroline=True, zerolinewidth=2)
        score_line.add_hline(y=0.35, line_dash="dot", annotation_text="Bullish zone")
        score_line.add_hline(y=-0.35, line_dash="dot", annotation_text="Bearish zone")
        score_line.update_layout(height=220, margin=dict(l=15, r=15, t=45, b=10))
        st.plotly_chart(score_line, use_container_width=True)
    else:
        st.info("The timeline will appear after the next automatic refresh. Each point represents one scan.")


# Top metrics
m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("Spot", f"₹{spot:,.2f}")
m2.metric("ATM strike", f"{stats['atm']:,.0f}")
m3.metric("Volume PCR", f"{stats['volume_pcr']:.2f}")
m4.metric("OI PCR", f"{stats['oi_pcr']:.2f}")
m5.metric("Change-OI PCR", f"{stats['coi_pcr']:.2f}")

# Key levels
st.subheader("Key levels")
k1, k2, k3, k4, k5, k6 = st.columns(6)
k1.metric("Max CE volume", f"{stats['max_ce_vol']['Strike']:,.0f}", fmt_indian(stats['max_ce_vol']['CE_Volume']))
k2.metric("Max PE volume", f"{stats['max_pe_vol']['Strike']:,.0f}", fmt_indian(stats['max_pe_vol']['PE_Volume']))
if stats["max_ce_oi"] is not None:
    k3.metric("Max CE OI ≥ spot", f"{stats['max_ce_oi']['Strike']:,.0f}", fmt_indian(stats['max_ce_oi']['CE_OI']))
if stats["max_pe_oi"] is not None:
    k4.metric("Max PE OI ≤ spot", f"{stats['max_pe_oi']['Strike']:,.0f}", fmt_indian(stats['max_pe_oi']['PE_OI']))
k5.metric("Max CE OI addition", f"{stats['max_ce_coi']['Strike']:,.0f}", fmt_indian(stats['max_ce_coi']['CE_ChgOI']))
k6.metric("Max PE OI addition", f"{stats['max_pe_coi']['Strike']:,.0f}", fmt_indian(stats['max_pe_coi']['PE_ChgOI']))

# OI concentration levels and intraday spot trace
if stats["max_ce_oi"] is not None and stats["max_pe_oi"] is not None:
    resistance = float(stats["max_ce_oi"]["Strike"])
    support = float(stats["max_pe_oi"]["Strike"])
    st.markdown(f"**OI concentration range:** Put-side reference **{support:,.0f}** to Call-side reference **{resistance:,.0f}**. These are largest OI strikes on the respective sides within the selected window, not guaranteed support/resistance. ")
if len(spot_history) > 1:
    st.subheader("Spot movement captured by dashboard")
    spot_fig = px.line(spot_history, x="Time", y="Spot", markers=True, title="Spot snapshots during this app session")
    st.plotly_chart(spot_fig, use_container_width=True)

left, right = st.columns(2)
with left:
    st.subheader("PCR ratios")
    pcr_df = pd.DataFrame({
        "Ratio": ["Volume PCR", "OI PCR", "Change-OI PCR"],
        "Value": [stats["volume_pcr"], stats["oi_pcr"], stats["coi_pcr"]],
    })
    fig = px.bar(pcr_df, x="Ratio", y="Value", text_auto=".2f", title="Put / Call ratios")
    fig.add_hline(y=1, line_dash="dash", annotation_text="PCR = 1")
    st.plotly_chart(fig, use_container_width=True)
with right:
    st.subheader("Call vs Put activity")
    totals = pd.DataFrame({
        "Metric": ["Volume", "Open Interest", "Change in OI"],
        "CE": [stats["ce_vol"], stats["ce_oi"], stats["ce_coi"]],
        "PE": [stats["pe_vol"], stats["pe_oi"], stats["pe_coi"]],
    }).melt(id_vars="Metric", var_name="Option type", value_name="Contracts")
    fig = px.bar(totals, x="Metric", y="Contracts", color="Option type", barmode="group", title="CE vs PE totals (selected strike window)")
    st.plotly_chart(fig, use_container_width=True)

st.divider()
st.subheader("Strike-wise option chain charts")
chart_tabs = st.tabs(["Open Interest", "Change in OI", "Volume", "Option premium", "Implied volatility"])
with chart_tabs[0]:
    oi = view.melt(id_vars="Strike", value_vars=["CE_OI", "PE_OI"], var_name="Side", value_name="OI")
    fig = px.bar(oi, x="Strike", y="OI", color="Side", barmode="group", title="Open interest by strike")
    fig.add_vline(x=spot, line_dash="dash", annotation_text=f"Spot {spot:,.0f}")
    st.plotly_chart(fig, use_container_width=True)
with chart_tabs[1]:
    coi = view.melt(id_vars="Strike", value_vars=["CE_ChgOI", "PE_ChgOI"], var_name="Side", value_name="Change in OI")
    fig = px.bar(coi, x="Strike", y="Change in OI", color="Side", barmode="group", title="Change in open interest by strike")
    fig.add_hline(y=0)
    st.plotly_chart(fig, use_container_width=True)
with chart_tabs[2]:
    vol = view.melt(id_vars="Strike", value_vars=["CE_Volume", "PE_Volume"], var_name="Side", value_name="Volume")
    fig = px.bar(vol, x="Strike", y="Volume", color="Side", barmode="group", title="Traded volume by strike")
    st.plotly_chart(fig, use_container_width=True)
with chart_tabs[3]:
    prem = view.melt(id_vars="Strike", value_vars=["CE_LTP", "PE_LTP"], var_name="Side", value_name="Premium")
    fig = px.line(prem, x="Strike", y="Premium", color="Side", markers=True, title="Call and Put last traded premium")
    st.plotly_chart(fig, use_container_width=True)
with chart_tabs[4]:
    iv = view.melt(id_vars="Strike", value_vars=["CE_IV", "PE_IV"], var_name="Side", value_name="IV")
    fig = px.line(iv, x="Strike", y="IV", color="Side", markers=True, title="Implied volatility by strike")
    st.plotly_chart(fig, use_container_width=True)

st.divider()
st.subheader("Buildup classification")
b1, b2 = st.columns(2)
with b1:
    st.markdown("**Calls (CE)**")
    st.dataframe(view[["Strike", "CE_LTP", "CE_Change", "CE_OI", "CE_ChgOI", "CE_Volume", "CE_IV", "CE_Buildup"]].sort_values("CE_Volume", ascending=False).head(15), use_container_width=True, hide_index=True)
with b2:
    st.markdown("**Puts (PE)**")
    st.dataframe(view[["Strike", "PE_LTP", "PE_Change", "PE_OI", "PE_ChgOI", "PE_Volume", "PE_IV", "PE_Buildup"]].sort_values("PE_Volume", ascending=False).head(15), use_container_width=True, hide_index=True)

st.subheader("Live flow since previous dashboard scan")
st.caption("The dashboard compares cumulative volume and OI between refreshes. NSE does not publish aggressor-side labels. Up-tick/down-tick volume is only a price-direction proxy, not confirmed buyer/seller flow.")
flow_view = flow[(flow["CE_NewVol"] > 0) | (flow["PE_NewVol"] > 0)].copy()
if flow_view.empty:
    st.info("This is the baseline scan, or no new volume was detected since the previous scan. Enable auto-refresh to build comparisons.")
else:
    flow_view["CE_NewVol"] = flow_view["CE_NewVol"].map(fmt_indian)
    flow_view["PE_NewVol"] = flow_view["PE_NewVol"].map(fmt_indian)
    st.dataframe(flow_view[["Strike", "CE_NewVol", "PE_NewVol", "CE_DeltaOI", "PE_DeltaOI", "CE_Flow", "PE_Flow"]].head(20), use_container_width=True, hide_index=True)

st.subheader("Full selected strike window")
display_cols = [
    "Strike", "CE_LTP", "CE_Change", "CE_Volume", "CE_OI", "CE_ChgOI", "CE_IV",
    "PE_IV", "PE_ChgOI", "PE_OI", "PE_Volume", "PE_Change", "PE_LTP",
]
st.dataframe(view[display_cols], use_container_width=True, hide_index=True)
csv = view.to_csv(index=False).encode("utf-8")
st.download_button("⬇️ Download selected option-chain data (CSV)", csv, file_name=f"{symbol}_{expiry.replace('-', '_')}_option_chain.csv", mime="text/csv")

st.info(
    "Interpretation note: OI/premium combinations are conventional descriptive labels, not proof of trader intent. "
    "The directional score is a transparent heuristic, not a probability or forecast. PCR and OI concentrations are context metrics. "
    "NSE does not publish trade aggressor side; up/down-tick labels are only estimates. This dashboard is educational and places no orders."
)

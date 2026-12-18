import os
from datetime import datetime, date
from io import StringIO

import numpy as np
import pandas as pd
import requests
import streamlit as st
import yfinance as yf
import plotly.express as px

st.set_page_config(page_title="NIFTY After-Market Scanner", layout="wide")

INDEX_URLS = {
    "NIFTY 50": "https://nsearchives.nseindia.com/content/indices/ind_nifty50list.csv",
    "NIFTY 100": "https://nsearchives.nseindia.com/content/indices/ind_nifty100list.csv",
    "NIFTY 200": "https://nsearchives.nseindia.com/content/indices/ind_nifty200list.csv",
}
OUT_DIR = "reports"
os.makedirs(OUT_DIR, exist_ok=True)

st.title("NIFTY After-Market Market Scanner")
st.caption("Educational market-data screening and historical analysis. Not investment advice or trade recommendations.")

universe_col, refresh_col, _ = st.columns([2, 1, 3], vertical_alignment="bottom")
universe = universe_col.selectbox("Stock universe", list(INDEX_URLS), index=0)
refresh = refresh_col.button("🔄 Refresh data", type="primary", help="Clear cached data and rescan the selected universe")

with st.sidebar:
    st.header("Scanner settings")
    period = st.selectbox("Historical data period", ["1y", "2y", "5y"], index=1)
    volume_multiple = st.slider("High-volume threshold (× 20-day average)", 1.0, 4.0, 1.5, 0.1)
    retest_tolerance = st.slider("Retest tolerance (%)", 0.5, 5.0, 2.0, 0.5) / 100
    breakout_window = st.selectbox("Breakout lookback (sessions)", [10, 15, 20, 30], index=2)
    min_close_position = st.slider("Strong-close threshold", 0.50, 1.00, 0.80, 0.05)
    max_distance_high = st.slider("Maximum distance from day high (%)", 0.5, 5.0, 1.5, 0.25)
    st.divider()
    st.caption("Run after the NSE cash-market close. Yahoo Finance data may be delayed, incomplete or unavailable.")

@st.cache_data(ttl=3600, show_spinner=False)
def get_constituents():
    headers = {
        "User-Agent": "Mozilla/5.0",
        "Accept": "text/csv,*/*",
        "Referer": "https://www.nseindia.com/",
    }
    rows = []
    errors = []
    for index_name, url in INDEX_URLS.items():
        try:
            r = requests.get(url, headers=headers, timeout=25)
            r.raise_for_status()
            frame = pd.read_csv(StringIO(r.text))
            if "Symbol" not in frame.columns:
                raise ValueError("CSV did not contain a Symbol column")
            for symbol in frame["Symbol"].dropna().astype(str).str.strip():
                rows.append({"Symbol": symbol, "Index": index_name})
        except Exception as exc:
            errors.append(f"{index_name}: {exc}")
    if not rows:
        raise RuntimeError("Could not retrieve any NSE constituent lists. " + " | ".join(errors))
    constituents = pd.DataFrame(rows).groupby("Symbol")["Index"].apply(
        lambda x: ", ".join(sorted(set(x)))
    ).reset_index()
    return constituents, errors

@st.cache_data(ttl=1800, show_spinner=False)
def download_history(symbol, period):
    ticker = symbol + ".NS"
    frame = yf.download(
        ticker, period=period, interval="1d", auto_adjust=True,
        progress=False, threads=False
    )
    if frame.empty:
        return None
    if isinstance(frame.columns, pd.MultiIndex):
        frame.columns = frame.columns.get_level_values(0)
    required = ["Open", "High", "Low", "Close", "Volume"]
    if not set(required).issubset(frame.columns):
        return None
    frame = frame[required].copy().dropna()
    frame = frame[frame["Volume"] > 0]
    if len(frame) < 60:
        return None
    frame.index = pd.to_datetime(frame.index)
    return frame

def add_indicators(df, breakout_window, volume_multiple, retest_tolerance,
                   min_close_position, max_distance_high):
    x = df.copy()
    x["SMA20"] = x["Close"].rolling(20).mean()
    x["SMA50"] = x["Close"].rolling(50).mean()
    x["SMA200"] = x["Close"].rolling(200).mean()

    delta = x["Close"].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1/14, min_periods=14, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1/14, min_periods=14, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    x["RSI14"] = 100 - 100 / (1 + rs)

    x["AvgVol20"] = x["Volume"].rolling(20).mean()
    x["RelVolume"] = x["Volume"] / x["AvgVol20"]
    x["PrevResistance"] = x["High"].shift(1).rolling(breakout_window).max()
    day_range = (x["High"] - x["Low"]).replace(0, np.nan)
    x["ClosePosition"] = (x["Close"] - x["Low"]) / day_range
    x["DistanceHighPct"] = (x["High"] - x["Close"]) / x["High"] * 100
    x["ChangePct"] = x["Close"].pct_change() * 100

    x["FreshBreakout"] = (
        (x["Close"] > x["PrevResistance"]) &
        (x["Close"].shift(1) <= x["PrevResistance"].shift(1))
    )

    # Retest: breakout occurred in a prior session within the configured window;
    # current low tests the former resistance zone and price closes back above its lower edge.
    retest_flags = []
    retest_levels = []
    for i in range(len(x)):
        level = np.nan
        found = False
        start = max(0, i - 10)
        for j in range(i - 1, start - 1, -1):
            if bool(x["FreshBreakout"].iloc[j]):
                candidate = x["PrevResistance"].iloc[j]
                if pd.notna(candidate):
                    level = float(candidate)
                    found = True
                    break
        if found:
            lo = x["Low"].iloc[i]
            cl = x["Close"].iloc[i]
            op = x["Open"].iloc[i]
            match = (
                lo <= level * (1 + retest_tolerance)
                and cl >= level * (1 - retest_tolerance)
                and cl > op
            )
        else:
            match = False
        retest_flags.append(match)
        retest_levels.append(level if match else np.nan)
    x["BreakoutRetest"] = retest_flags
    x["RetestLevel"] = retest_levels

    x["StrongClose"] = (
        (x["ChangePct"] > 0) &
        (x["ClosePosition"] >= min_close_position) &
        (x["DistanceHighPct"] <= max_distance_high)
    )
    x["HighVolume"] = (
        (x["RelVolume"] >= volume_multiple) &
        (x["ChangePct"] > 0)
    )

    # Descriptive 0-100 screening score; not a probability or recommendation.
    trend_points = (
        (x["Close"] > x["SMA20"]).astype(int) * 10 +
        (x["SMA20"] > x["SMA50"]).astype(int) * 10 +
        (x["Close"] > x["SMA200"]).astype(int) * 10
    )
    volume_points = (x["RelVolume"].clip(0, 3) / 3 * 25)
    close_points = x["ClosePosition"].clip(0, 1) * 20
    momentum_points = np.where(
        x["RSI14"].between(50, 70), 15,
        np.where(x["RSI14"].between(40, 75), 8, 0)
    )
    x["ScreenScore"] = (
        trend_points + volume_points + close_points + momentum_points
    ).clip(0, 100)
    return x

def make_record(symbol, indices, frame):
    row = frame.iloc[-1]
    return {
        "Symbol": symbol,
        "Indices": indices,
        "Date": frame.index[-1].strftime("%Y-%m-%d"),
        "Close": round(float(row["Close"]), 2),
        "Change %": round(float(row["ChangePct"]), 2),
        "Day High": round(float(row["High"]), 2),
        "Day Low": round(float(row["Low"]), 2),
        "RSI (14)": round(float(row["RSI14"]), 1) if pd.notna(row["RSI14"]) else np.nan,
        "Relative Volume": round(float(row["RelVolume"]), 2) if pd.notna(row["RelVolume"]) else np.nan,
        "Close Position": round(float(row["ClosePosition"]), 2) if pd.notna(row["ClosePosition"]) else np.nan,
        "Distance from High %": round(float(row["DistanceHighPct"]), 2) if pd.notna(row["DistanceHighPct"]) else np.nan,
        "SMA20": round(float(row["SMA20"]), 2) if pd.notna(row["SMA20"]) else np.nan,
        "SMA50": round(float(row["SMA50"]), 2) if pd.notna(row["SMA50"]) else np.nan,
        "SMA200": round(float(row["SMA200"]), 2) if pd.notna(row["SMA200"]) else np.nan,
        "Screen Score": round(float(row["ScreenScore"]), 1) if pd.notna(row["ScreenScore"]) else np.nan,
        "Retest Level": round(float(row["RetestLevel"]), 2) if pd.notna(row["RetestLevel"]) else np.nan,
    }

@st.cache_data(ttl=1800, show_spinner=False)
def run_scan(universe, period, breakout_window, volume_multiple, retest_tolerance,
             min_close_position, max_distance_high):
    constituents, errors = get_constituents()
    members = constituents[constituents["Index"].str.split(", ").apply(lambda names: universe in names)]
    if members.empty:
        raise RuntimeError(f"No constituents available for {universe}. " + " | ".join(errors))
    all_records = []
    history_frames = {}
    failed = []
    progress = st.progress(0)
    status = st.empty()
    total = len(members)
    for n, item in enumerate(members.itertuples(index=False), start=1):
        symbol, indices = item.Symbol, item.Index
        status.text(f"Downloading and scanning {symbol} ({n}/{total})")
        try:
            raw = download_history(symbol, period)
            if raw is None:
                failed.append(symbol)
            else:
                analyzed = add_indicators(
                    raw, breakout_window, volume_multiple, retest_tolerance,
                    min_close_position, max_distance_high
                )
                all_records.append(make_record(symbol, indices, analyzed))
                history_frames[symbol] = analyzed
        except Exception:
            failed.append(symbol)
        progress.progress(n / total)
    progress.empty()
    status.empty()
    return pd.DataFrame(all_records), history_frames, failed, errors, datetime.now().strftime("%d-%b-%Y %H:%M")

if refresh:
    st.cache_data.clear()

try:
    with st.spinner(f"Scanning {universe} stocks. Larger universes can take several minutes; stocks already downloaded are reused..."):
        latest, histories, failed, constituent_errors, fetched_at = run_scan(
            universe, period, breakout_window, volume_multiple, retest_tolerance,
            min_close_position, max_distance_high
        )
except Exception as exc:
    st.error(f"Scanner could not start: {exc}")
    st.info("Check internet connectivity and try again. NSE may temporarily block or change its CSV endpoint.")
    st.stop()

if latest.empty:
    st.warning("No stock data was returned. Try again later or check data-provider availability.")
    st.stop()

st.caption(
    f"{universe} · Last available data date: {latest['Date'].max()} · "
    f"Stocks scanned successfully: {len(latest)} of {len(latest) + len(failed)} · Data fetched: {fetched_at}"
)
if constituent_errors:
    with st.expander("Constituent-list warnings"):
        st.write("\n".join(constituent_errors))
if failed:
    with st.expander(f"Stocks with missing/unavailable data ({len(failed)})"):
        st.write(", ".join(failed))

# Recompute latest flags from each stock's own latest row.
flag_records = []
for symbol, frame in histories.items():
    idx_row = latest.loc[latest["Symbol"] == symbol].iloc[0]
    row = frame.iloc[-1]
    flag_records.append({
        **idx_row.to_dict(),
        "Fresh Breakout": bool(row["FreshBreakout"]),
        "Breakout Retest": bool(row["BreakoutRetest"]),
        "Strong Close": bool(row["StrongClose"]),
        "High Volume": bool(row["HighVolume"]),
    })
screen = pd.DataFrame(flag_records)

tabs = st.tabs(["Overview", "Fresh breakouts", "Breakout retests", "Strong closes", "High volume", "Historical validation", "Stock detail"])

categories = [
    ("Fresh Breakouts", "Fresh Breakout"),
    ("Breakout Retests", "Breakout Retest"),
    ("Strong Closes", "Strong Close"),
    ("High Volume", "High Volume"),
]
with tabs[0]:
    counts = [int(screen[c].sum()) for _, c in categories]
    cols = st.columns(4)
    for col, (label, _), count in zip(cols, categories, counts):
        col.metric(label, count)
    st.subheader("Highest screening scores")
    st.dataframe(
        screen.sort_values("Screen Score", ascending=False).head(25),
        use_container_width=True, hide_index=True
    )
    st.plotly_chart(
        px.bar(pd.DataFrame({"Signal": [x[0] for x in categories], "Stocks": counts}),
               x="Signal", y="Stocks", title="Number of stocks matching each screen"),
        use_container_width=True
    )

for tab, (label, flag) in zip(tabs[1:5], categories):
    with tab:
        subset = screen[screen[flag]].sort_values(
            ["Screen Score", "Relative Volume"], ascending=False
        )
        st.subheader(f"{label} ({len(subset)} stocks)")
        st.dataframe(subset, use_container_width=True, hide_index=True)
        if not subset.empty:
            st.download_button(
                f"Download {label} CSV",
                subset.to_csv(index=False).encode("utf-8"),
                file_name=label.lower().replace(" ", "_") + ".csv",
                mime="text/csv",
                key=flag
            )

with tabs[5]:
    st.subheader("Historical signal follow-through")
    st.caption("For each historical signal day, this measures subsequent 5- and 10-session close-to-close returns. Overlapping observations are allowed; results are descriptive, not predictive.")
    horizon = st.selectbox("Outcome horizon", [5, 10], index=0)
    hist_rows = []
    for symbol, frame in histories.items():
        for signal_name, col in [
            ("Fresh breakout", "FreshBreakout"),
            ("Breakout retest", "BreakoutRetest"),
            ("Strong close", "StrongClose"),
            ("High volume", "HighVolume"),
        ]:
            future = frame["Close"].shift(-horizon)
            returns = (future / frame["Close"] - 1) * 100
            valid = frame[col] & returns.notna()
            vals = returns[valid]
            for dt, value in vals.items():
                hist_rows.append({
                    "Symbol": symbol, "Signal": signal_name,
                    "Date": dt.strftime("%Y-%m-%d"),
                    f"{horizon}D Return %": float(value)
                })
    outcomes = pd.DataFrame(hist_rows)
    if outcomes.empty:
        st.info("Not enough historical signal observations with complete forward data.")
    else:
        summary = outcomes.groupby("Signal")[f"{horizon}D Return %"].agg(
            Observations="count",
            Average="mean",
            Median="median",
            Positive_Rate=lambda s: (s > 0).mean() * 100,
            Best="max",
            Worst="min",
        ).reset_index()
        summary = summary.round(2)
        st.dataframe(summary, use_container_width=True, hide_index=True)
        st.plotly_chart(
            px.box(outcomes, x="Signal", y=f"{horizon}D Return %",
                   title=f"Distribution of subsequent {horizon}-session returns"),
            use_container_width=True
        )
        st.download_button(
            "Download historical observations CSV",
            outcomes.to_csv(index=False).encode("utf-8"),
            "historical_signal_outcomes.csv", "text/csv"
        )
        st.warning("This is a simple historical screen, not a complete backtest. It excludes slippage, taxes, execution timing, survivorship bias and corporate-action/data-quality issues. Historical performance does not predict future results.")

with tabs[6]:
    symbols = sorted(histories.keys())
    selected = st.selectbox("Choose a stock", symbols)
    frame = histories[selected].copy()
    st.subheader(selected)
    st.line_chart(frame[["Close", "SMA20", "SMA50", "SMA200"]].tail(180))
    st.bar_chart(frame[["Volume", "AvgVol20"]].tail(60))
    st.dataframe(frame.tail(20).round(2), use_container_width=True)

# Export current scan workbook
from io import BytesIO
buffer = BytesIO()
with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
    screen.to_excel(writer, sheet_name="All Stocks", index=False)
    for label, flag in categories:
        screen[screen[flag]].to_excel(writer, sheet_name=label[:31], index=False)
st.download_button(
    "Download complete Excel report",
    buffer.getvalue(),
    file_name=f"{universe.replace(' ', '')}_after_market_{date.today().isoformat()}.xlsx",
    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
)

st.divider()
st.subheader("Optional email report")
st.caption("Configure SMTP credentials as environment variables before enabling email. Use an app password where your provider requires one; never hard-code passwords in this file.")
with st.expander("Email setup and report sender"):
    recipient = st.text_input("Recipient email address")
    if st.button("Send summary email"):
        import smtplib
        from email.message import EmailMessage
        sender = os.getenv("SMTP_USER")
        password = os.getenv("SMTP_PASSWORD")
        host = os.getenv("SMTP_HOST", "smtp.gmail.com")
        port = int(os.getenv("SMTP_PORT", "587"))
        if not sender or not password or not recipient:
            st.error("Set SMTP_USER and SMTP_PASSWORD, and enter a recipient address.")
        else:
            msg = EmailMessage()
            msg["Subject"] = f"{universe} after-market scan - {date.today().isoformat()}"
            msg["From"] = sender
            msg["To"] = recipient
            body = ["Educational screening summary", ""]
            for label, flag in categories:
                body.append(f"{label}: {int(screen[flag].sum())}")
            body.append("\nSee the dashboard for the detailed lists and historical analysis.")
            msg.set_content("\n".join(body))
            try:
                with smtplib.SMTP(host, port, timeout=20) as server:
                    server.starttls()
                    server.login(sender, password)
                    server.send_message(msg)
                st.success("Summary email sent.")
            except Exception as exc:
                st.error(f"Email could not be sent: {exc}")

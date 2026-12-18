"""
NIFTY 50 Direction Estimator (educational)
Uses recent 5-minute candles and technical indicators to estimate:
UP / DOWN / SIDEWAYS over an approximate next-15-minute horizon.

This is a rule-based signal score, NOT a trained predictive model and NOT a
statistical probability. Yahoo Finance data may be delayed, incomplete, or
unavailable. No orders are placed.

Three ways to run it:
  python nifty_direction_estimator.py                 one reading, then exit
  python nifty_direction_estimator.py --every 3       a new reading every 1, 3 or 5 minutes
  python nifty_direction_estimator.py --every 1 --log signals.csv
                                                      ...and append every reading to a CSV
  streamlit run nifty_direction_estimator.py          live dashboard with 1 / 3 / 5 minute auto-refresh

Packages: pandas yfinance ta  (the dashboard also needs: streamlit plotly)
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from datetime import datetime, time as clock_time, timedelta
from pathlib import Path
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

CANDLE_MINUTES = 5
HORIZON_CANDLES = 3                      # 3 x 5 minutes = the "next 15 minutes" horizon
REFRESH_MINUTES = (1, 3, 5)
RUN_DELAY_SECONDS = 8                    # let Yahoo publish the newest candle before a timed run
FETCH_CACHE_SECONDS = 20                 # dashboard: reuse one download for widget clicks
MARKET_OPEN = clock_time(9, 15)          # NSE cash session, Mon-Fri (exchange holidays not checked)
MARKET_CLOSE = clock_time(15, 30)
MAX_LOG_ROWS = 500

DISCLAIMER = (
    "Educational only. This is a simple indicator-based estimate, not a reliable forecast. "
    "Signals can reverse quickly, especially in sideways markets. Do not use this output "
    "alone to make financial decisions."
)

LOG_COLUMNS = [
    "logged_at_ist", "latest_candle", "spot", "ema9", "ema21", "rsi14", "macd",
    "macd_signal", "adx", "atr", "vwap", "direction", "score", "active_signals",
    "agreement_pct",
]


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


# --------------------------------------------------------------------------- #
# Shared helpers (command line and dashboard)
# --------------------------------------------------------------------------- #

def now_ist() -> datetime:
    return datetime.now(IST)


def market_is_open(now: datetime) -> bool:
    now = now.astimezone(IST)
    return now.weekday() < 5 and MARKET_OPEN <= now.time() < MARKET_CLOSE


def drop_forming_candle(df: pd.DataFrame, now: datetime) -> pd.DataFrame:
    """Remove the newest candle while it is still being formed, so a reading only
    uses completed 5-minute candles."""
    if len(df) < 2 or not market_is_open(now):
        return df
    start = df.index[-1]
    if start.tzinfo is None:
        start = start.tz_localize(IST)
    if now < start + timedelta(minutes=CANDLE_MINUTES):
        return df.iloc[:-1]
    return df


def data_lag_minutes(data: pd.DataFrame, now: datetime) -> float:
    """Minutes between 'now' and the close of the newest candle (0 while it is forming)."""
    start = data.index[-1]
    if start.tzinfo is None:
        start = start.tz_localize(IST)
    return max((now - (start + timedelta(minutes=CANDLE_MINUTES))).total_seconds() / 60, 0.0)


def analyse(raw: pd.DataFrame):
    try:
        data = add_indicators(raw)
    except (IndexError, ValueError) as exc:
        raise RuntimeError("Not enough 5-minute candles to calculate indicators.") from exc
    if len(data) < 2:
        raise RuntimeError("Not enough 5-minute candles to calculate indicators.")
    return data, estimate_direction(data)


def take_reading(ignore_forming: bool = False):
    print("\nFetching NIFTY 50 5-minute candles...\n")
    raw = get_data()
    if ignore_forming:
        raw = drop_forming_candle(raw, now_ist())
    return analyse(raw)


def reading_to_row(data: pd.DataFrame, result: dict, logged_at: datetime) -> dict:
    last = result["last"]
    vwap = last.get("VWAP")
    return {
        "logged_at_ist": logged_at.astimezone(IST).strftime("%Y-%m-%d %H:%M:%S"),
        "latest_candle": data.index[-1].strftime("%Y-%m-%d %H:%M"),
        "spot": round(float(last["Close"]), 2),
        "ema9": round(float(last["EMA9"]), 2),
        "ema21": round(float(last["EMA21"]), 2),
        "rsi14": round(float(last["RSI14"]), 2),
        "macd": round(float(last["MACD"]), 3),
        "macd_signal": round(float(last["MACD_SIGNAL"]), 3),
        "adx": round(float(last["ADX"]), 2),
        "atr": round(float(last["ATR"]), 2),
        "vwap": round(float(vwap), 2) if pd.notna(vwap) else "",
        "direction": result["direction"],
        "score": int(result["score"]),
        "active_signals": int(result["active_signals"]),
        "agreement_pct": round(float(result["agreement"])),
    }


def append_log(path: str, row: dict) -> None:
    target = Path(path)
    write_header = not target.exists() or target.stat().st_size == 0
    with target.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=LOG_COLUMNS)
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def signal_history(data: pd.DataFrame, horizon: int = HORIZON_CANDLES) -> pd.DataFrame:
    """Replay the estimator on every candle and record what price did over the next
    `horizon` candles (blank for the newest candles, and never across a trading day)."""
    rows = [
        (data.index[i], res["direction"], res["score"])
        for i in range(1, len(data))
        for res in [estimate_direction(data.iloc[: i + 1])]
    ]
    hist = pd.DataFrame(rows, columns=["time", "direction", "score"]).set_index("time")
    close = data["Close"]
    dates = pd.Series(data.index.date, index=data.index)
    move = ((close.shift(-horizon) / close - 1) * 100).where(dates.eq(dates.shift(-horizon)))
    hist["move_pct"] = move.reindex(hist.index)
    return hist


def accuracy_summary(hist: pd.DataFrame) -> dict:
    """How often UP / DOWN calls were followed by a rise / fall over the horizon."""
    done = hist.dropna(subset=["move_pct"])
    summary = {
        "windows": len(done),
        "rose_pct": float((done["move_pct"] > 0).mean() * 100) if len(done) else None,
        "SIDEWAYS": int((done["direction"] == "SIDEWAYS").sum()),
    }
    for name, sign in (("UP", 1), ("DOWN", -1)):
        calls = done[done["direction"] == name]
        summary[name] = (int((calls["move_pct"] * sign > 0).sum()), len(calls))
    return summary


# --------------------------------------------------------------------------- #
# Command line
# --------------------------------------------------------------------------- #

def print_report(data: pd.DataFrame, result: dict, show_disclaimer: bool = True) -> None:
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
    if show_disclaimer:
        print(
            "\nImportant: This is a simple indicator-based estimate, not a reliable "
            "forecast. Signals can reverse quickly, especially in sideways markets. "
            "Do not use this output alone to make financial decisions."
        )


def seconds_until_next_run(now: datetime, minutes: int, delay: float = RUN_DELAY_SECONDS) -> float:
    """Seconds until the next wall-clock slot (e.g. :00 :05 :10 for 5 minutes) plus a short
    delay, so timed runs land just after a 5-minute candle has been published."""
    step = minutes * 60
    midnight = now.replace(hour=0, minute=0, second=0, microsecond=0)
    elapsed = (now - midnight).total_seconds()
    return ((elapsed // step) + 1) * step - elapsed + delay


def run_loop(every: int, log_path: str | None, ignore_forming: bool) -> None:
    # Flush each line even when output is redirected to a file or pipe.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    print(f"Updating every {every} minute(s), aligned to the clock. Press Ctrl+C to stop.")
    if log_path:
        print(f"Appending every reading to {log_path}")

    run = 0
    try:
        while True:
            run += 1
            started = now_ist()
            status = "OPEN" if market_is_open(started) else "CLOSED (showing the last session)"
            print("\n" + "#" * 68)
            print(f"UPDATE {run} | {started:%Y-%m-%d %H:%M:%S} IST | NSE {status}")
            print("#" * 68)
            try:
                data, result = take_reading(ignore_forming)
                print_report(data, result, show_disclaimer=(run == 1))
                if log_path:
                    append_log(log_path, reading_to_row(data, result, started))
            except Exception as exc:
                print(f"\nERROR: {exc}")
                print("Will try again on the next update.")

            wait = seconds_until_next_run(now_ist(), every)
            print(f"\nNext update at {now_ist() + timedelta(seconds=wait):%H:%M:%S} IST")
            time.sleep(wait)
    except KeyboardInterrupt:
        print("\nStopped.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="NIFTY 50 direction estimator (educational).")
    parser.add_argument(
        "--every", type=int, choices=REFRESH_MINUTES, metavar="MINUTES",
        help="send a fresh reading every 1, 3 or 5 minutes until Ctrl+C (default: run once)",
    )
    parser.add_argument("--log", metavar="CSV", help="append every reading to this CSV file")
    parser.add_argument(
        "--ignore-forming", action="store_true",
        help="leave out the 5-minute candle that is still in progress",
    )
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.every:
        run_loop(args.every, args.log, args.ignore_forming)
        return 0

    try:
        data, result = take_reading(args.ignore_forming)
        print_report(data, result)
        if args.log:
            append_log(args.log, reading_to_row(data, result, now_ist()))
    except KeyboardInterrupt:
        print("\nStopped.")
    except Exception as exc:
        print(f"\nERROR: {exc}")
        print("Check your internet connection, package installation, and data availability.")
    return 0


# --------------------------------------------------------------------------- #
# Dashboard (streamlit run nifty_direction_estimator.py)
# --------------------------------------------------------------------------- #

DIRECTION_STYLE = {"UP": ("#16a34a", "▲"), "DOWN": ("#dc2626", "▼"), "SIDEWAYS": ("#d97706", "◆")}
REFRESH_OPTIONS = {"Every 1 minute": 1, "Every 3 minutes": 3, "Every 5 minutes": 5, "Off (manual)": None}
WINDOW_OPTIONS = {"Latest session": 1, "Last 2 sessions": 2, "All 5 days": 5}
READING_LABEL = {1: "🟢 Bullish", -1: "🔴 Bearish", 0: "⚪ Neutral"}


def fit_width(call, *args, **kwargs):
    """Stretch a Streamlit element to the container on both old and new Streamlit versions."""
    try:
        return call(*args, width="stretch", **kwargs)
    except TypeError:
        return call(*args, use_container_width=True, **kwargs)


def running_in_streamlit() -> bool:
    if "streamlit" not in sys.modules:
        return False
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx

        return get_script_run_ctx(suppress_warning=True) is not None
    except Exception:
        return False


def fetch_snapshot():
    return get_data(), now_ist()


def naive_ist(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Wall-clock IST times without a timezone, so the chart axis shows exchange time."""
    if index.tz is not None:
        index = index.tz_convert(IST).tz_localize(None)
    return index


def direction_card(result: dict, prior: dict | None) -> str:
    color, arrow = DIRECTION_STYLE[result["direction"]]
    max_score = 6 + (1 if pd.notna(result["last"].get("VWAP")) else 0)
    if prior is None:
        note = "First reading in this session"
    elif prior["direction"] != result["direction"]:
        note = f"Changed from {prior['direction']} ({prior['score']:+d}) at {prior['logged_at_ist'][-8:]}"
    else:
        note = f"Same call as the previous refresh ({prior['score']:+d})"
    return (
        f'<div style="border:1px solid {color}; border-left:8px solid {color}; '
        f'border-radius:8px; padding:14px 18px;">'
        f'<div style="font-size:0.8rem; opacity:0.7; letter-spacing:0.04em;">'
        f"ESTIMATED DIRECTION · NEXT ~15 MIN</div>"
        f'<div style="font-size:2.5rem; font-weight:700; color:{color}; line-height:1.15;">'
        f"{arrow} {result['direction']}</div>"
        f'<div style="margin-top:4px;">Score <b>{result["score"]:+d}</b> of ±{max_score} · '
        f'{result["active_signals"]} active signals · agreement <b>{result["agreement"]:.0f}%</b> '
        f'<span style="opacity:0.7;">(not a probability)</span></div>'
        f'<div style="margin-top:4px; opacity:0.75;">{note}</div>'
        f"</div>"
    )


def signals_table(result: dict) -> pd.DataFrame:
    return pd.DataFrame(
        [{"Signal": name, "Reading": READING_LABEL[direction], "Detail": detail}
         for name, detail, direction in result["signals"]]
    )


def build_chart(data: pd.DataFrame, hist: pd.DataFrame, sessions: int):
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    days = sorted(set(data.index.date))[-sessions:]
    view = data[pd.Index(data.index.date).isin(days)]
    hist_view = hist.reindex(view.index)
    x = naive_ist(view.index)
    green, red, amber = DIRECTION_STYLE["UP"][0], DIRECTION_STYLE["DOWN"][0], DIRECTION_STYLE["SIDEWAYS"][0]

    fig = make_subplots(
        rows=5, cols=1, shared_xaxes=True, vertical_spacing=0.028,
        row_heights=[0.38, 0.12, 0.16, 0.17, 0.17],
        subplot_titles=("Price with EMA 9 / 21 and VWAP", "Signal score on every candle (±3 = UP / DOWN)",
                        "RSI (14)", "MACD (12, 26, 9)", "ADX (14) with +DI / -DI"),
    )

    fig.add_trace(go.Candlestick(
        x=x, open=view["Open"], high=view["High"], low=view["Low"], close=view["Close"],
        name="NIFTY 50", increasing_line_color=green, decreasing_line_color=red,
    ), row=1, col=1)
    fig.add_trace(go.Scatter(x=x, y=view["EMA9"], name="EMA 9", line=dict(color="#2563eb", width=1.4)), row=1, col=1)
    fig.add_trace(go.Scatter(x=x, y=view["EMA21"], name="EMA 21", line=dict(color="#f59e0b", width=1.4)), row=1, col=1)
    vwap = pd.to_numeric(view["VWAP"], errors="coerce")
    if vwap.notna().any():
        fig.add_trace(go.Scatter(x=x, y=vwap, name="VWAP", line=dict(color="#8b5cf6", width=1.4, dash="dash")), row=1, col=1)

    bar_colors = [DIRECTION_STYLE.get(d, ("#9ca3af", ""))[0] for d in hist_view["direction"]]
    fig.add_trace(go.Bar(
        x=x, y=hist_view["score"], marker_color=bar_colors, name="Signal score",
        customdata=hist_view["direction"], hovertemplate="%{customdata}: %{y:+d}<extra>Score</extra>",
    ), row=2, col=1)
    for level in (3, -3):
        fig.add_hline(y=level, line_dash="dot", line_color="gray", line_width=1, row=2, col=1)

    fig.add_trace(go.Scatter(x=x, y=view["RSI14"], name="RSI", line=dict(color="#0ea5e9", width=1.6)), row=3, col=1)
    fig.add_hrect(y0=45, y1=55, fillcolor="gray", opacity=0.15, line_width=0, row=3, col=1)
    for level in (30, 70):
        fig.add_hline(y=level, line_dash="dot", line_color="gray", line_width=1, row=3, col=1)

    macd_hist = view["MACD"] - view["MACD_SIGNAL"]
    fig.add_trace(go.Bar(
        x=x, y=macd_hist, name="MACD histogram",
        marker_color=[green if v >= 0 else red for v in macd_hist], opacity=0.55,
    ), row=4, col=1)
    fig.add_trace(go.Scatter(x=x, y=view["MACD"], name="MACD", line=dict(color="#2563eb", width=1.4)), row=4, col=1)
    fig.add_trace(go.Scatter(x=x, y=view["MACD_SIGNAL"], name="MACD signal", line=dict(color="#f59e0b", width=1.4)), row=4, col=1)

    fig.add_trace(go.Scatter(x=x, y=view["ADX"], name="ADX", line=dict(color="#111827", width=1.8)), row=5, col=1)
    fig.add_trace(go.Scatter(x=x, y=view["DI_PLUS"], name="+DI", line=dict(color=green, width=1.2)), row=5, col=1)
    fig.add_trace(go.Scatter(x=x, y=view["DI_MINUS"], name="-DI", line=dict(color=red, width=1.2)), row=5, col=1)
    for level, label in ((20, "trend"), (15, "sideways")):
        fig.add_hline(y=level, line_dash="dot", line_color=amber if level == 15 else "gray", line_width=1,
                      annotation_text=label, annotation_position="top left", row=5, col=1)

    # Hide nights, weekends and exchange holidays so candles sit side by side.
    traded_days = set(x.normalize())
    gap_days = [d.strftime("%Y-%m-%d") for d in pd.date_range(x.min().normalize(), x.max().normalize())
                if d not in traded_days]
    breaks = [dict(bounds=[15.5, 9.25], pattern="hour")]
    if gap_days:
        breaks.append(dict(values=gap_days))
    fig.update_xaxes(rangebreaks=breaks, rangeslider_visible=False, showspikes=True, spikemode="across",
                     tickformat="%H:%M<br>%d %b", nticks=14)
    fig.update_yaxes(range=[0, 100], row=3, col=1)
    fig.update_layout(
        height=1040, margin=dict(l=10, r=10, t=90, b=10), hovermode="x unified", bargap=0.15,
        legend=dict(orientation="h", x=0, y=1.065, yanchor="bottom"), template="plotly_white",
    )
    return fig


def run_dashboard() -> None:
    import streamlit as st

    st.set_page_config(page_title="NIFTY Direction Estimator", page_icon="🧭", layout="wide")
    st.title("🧭 NIFTY 50 Direction Estimator")
    st.caption(
        "Rule-based UP / DOWN / SIDEWAYS estimate for roughly the next 15 minutes, "
        "built from 5-minute NIFTY 50 candles (Yahoo Finance, may be delayed)."
    )
    st.info(DISCLAIMER)

    fetch = st.cache_data(ttl=FETCH_CACHE_SECONDS, show_spinner=False)(fetch_snapshot)

    refresh_col, window_col, forming_col, button_col = st.columns([2, 2, 3, 1], vertical_alignment="bottom")
    minutes = REFRESH_OPTIONS[refresh_col.selectbox("Auto-refresh", list(REFRESH_OPTIONS), index=0)]
    sessions = WINDOW_OPTIONS[window_col.selectbox("Chart window", list(WINDOW_OPTIONS), index=1)]
    ignore_forming = forming_col.toggle(
        "Ignore the candle still being formed",
        value=False,
        help="A 5-minute candle keeps changing until it closes, so a 1 or 3 minute refresh can "
             "flip the call mid-candle. Turn this on to base every reading on completed candles only.",
    )
    if button_col.button("🔄 Refresh", help="Download fresh candles now"):
        fetch.clear()

    @st.fragment(run_every=None if minutes is None else minutes * 60)
    def live_panel():
        now = now_ist()
        try:
            raw, fetched_at = fetch()
            st.session_state["last_good"] = (raw, fetched_at)
            fetch_error = None
        except Exception as exc:
            fetch_error = str(exc)
            if "last_good" not in st.session_state:
                st.error(f"Could not load NIFTY data: {fetch_error}")
                return
            raw, fetched_at = st.session_state["last_good"]

        if ignore_forming:
            raw = drop_forming_candle(raw, now)
        try:
            data, result = analyse(raw)
            hist = signal_history(data)
        except Exception as exc:
            st.error(f"Could not calculate indicators: {exc}")
            return
        last = result["last"]
        prev = result["previous"]

        log = st.session_state.setdefault("reading_log", [])
        key = (fetched_at.isoformat(), ignore_forming)
        if st.session_state.get("log_key") != key:
            st.session_state["prior_row"] = log[-1] if log else None
            log.append(reading_to_row(data, result, fetched_at))
            del log[:-MAX_LOG_ROWS]
            st.session_state["log_key"] = key
        prior = st.session_state.get("prior_row")

        is_open = market_is_open(now)
        lag = data_lag_minutes(data, fetched_at)
        refresh_text = "auto-refresh off" if minutes is None else f"next refresh {now + timedelta(minutes=minutes):%H:%M:%S}"
        st.caption(
            f"{'🟢 NSE open' if is_open else '⚪ NSE closed'} · latest candle "
            f"{data.index[-1].astimezone(IST):%a %d %b %H:%M} IST · fetched {fetched_at:%H:%M:%S} · {refresh_text}"
        )
        if fetch_error:
            st.warning(f"Refresh failed ({fetch_error}). Showing the last good data from {fetched_at:%H:%M:%S}.")
        elif is_open and lag > 10:
            st.warning(f"The newest candle closed {lag:.0f} minutes ago, so the data feed looks delayed.")
        elif not is_open:
            st.info("The market is closed, so the estimate reflects the last session's final candles and "
                    "will not change until trading resumes (Mon-Fri 09:15-15:30 IST; holidays aren't checked).")

        card_col, metric_col = st.columns([2, 3])
        card_col.markdown(direction_card(result, prior), unsafe_allow_html=True)
        with metric_col:
            top = st.columns(4)
            top[0].metric("Spot", f"{last['Close']:,.2f}", f"{last['Close'] - prev['Close']:+,.2f}")
            top[1].metric("RSI (14)", f"{last['RSI14']:.1f}")
            top[2].metric("ADX (14)", f"{last['ADX']:.1f}")
            top[3].metric("ATR (14)", f"{last['ATR']:.1f}", help="Average candle range in index points.")
            bottom = st.columns(4)
            bottom[0].metric("EMA 9", f"{last['EMA9']:,.2f}")
            bottom[1].metric("EMA 21", f"{last['EMA21']:,.2f}")
            bottom[2].metric("MACD", f"{last['MACD']:.2f}", f"{last['MACD'] - last['MACD_SIGNAL']:+.2f} vs signal")
            bottom[3].metric("VWAP", f"{last['VWAP']:,.2f}" if pd.notna(last.get("VWAP")) else "n/a",
                             help=None if pd.notna(last.get("VWAP")) else "Yahoo gives no volume for the index.")

        st.subheader("Signal breakdown")
        fit_width(st.dataframe, signals_table(result), hide_index=True)
        if float(last["ADX"]) < 15:
            st.caption("ADX is below 15, which forces SIDEWAYS regardless of the score.")

        st.subheader("Charts")
        fit_width(st.plotly_chart, build_chart(data, hist, sessions), config={"displaylogo": False})

        st.subheader("Replay: how did this signal do recently?")
        acc = accuracy_summary(hist)

        def hit_rate(name):
            hits, calls = acc[name]
            return (f"{hits / calls * 100:.0f}%" if calls else "n/a"), f"{hits} of {calls} calls"

        up_rate, up_detail = hit_rate("UP")
        down_rate, down_detail = hit_rate("DOWN")
        rose = f"{acc['rose_pct']:.0f}%" if acc["rose_pct"] is not None else "n/a"
        replay = st.columns(4)
        for col, label, value, detail in (
            (replay[0], "Candles replayed", acc["windows"], f"{acc['SIDEWAYS']} of them called SIDEWAYS"),
            (replay[1], "UP calls followed by a rise", up_rate, up_detail),
            (replay[2], "DOWN calls followed by a fall", down_rate, down_detail),
            (replay[3], "Market rose in", rose, "of all 15-minute windows"),
        ):
            col.metric(label, value)
            col.caption(detail)
        st.caption(
            "Each past candle is re-scored with the same rules and compared with the move over the next "
            "15 minutes (same day only). The sample is only about five days, so treat it as a sanity "
            "check, not proof. An UP hit rate close to the 'market rose' figure means the signal adds little."
        )

        st.subheader("Refresh log")
        log_df = pd.DataFrame(log, columns=LOG_COLUMNS)
        fit_width(st.dataframe, log_df.iloc[::-1], hide_index=True)
        st.download_button(
            "⬇️ Download log (CSV)", log_df.to_csv(index=False).encode("utf-8"),
            file_name="nifty_direction_log.csv", mime="text/csv",
        )

    live_panel()

    with st.expander("How the score works"):
        st.markdown(
            "Up to seven signals each vote **+1** (bullish), **-1** (bearish) or **0**:\n"
            "- EMA 9 vs EMA 21, and price vs EMA 21\n"
            "- RSI (14): at or above 55 bullish, at or below 45 bearish\n"
            "- MACD vs its signal line\n"
            "- ADX at or above 20 plus +DI vs -DI (below 20 votes 0)\n"
            "- Price vs VWAP, only when the feed provides volume (it usually does not for the index)\n"
            "- 3-candle momentum beyond ±0.05%\n\n"
            "The call is **UP** at a score of +3 or more, **DOWN** at -3 or less and **SIDEWAYS** otherwise. "
            "It is also SIDEWAYS when ADX is below 15 or the score is only ±1. "
            "*Agreement* is |score| divided by the number of active signals and is not a probability."
        )


if __name__ == "__main__":
    if running_in_streamlit():
        run_dashboard()
    else:
        sys.exit(main())

"""Screen NSE shares for medium-term research, not personalized investment advice.

Command line:  python indian_stock_screener.py --top 10
Dashboard:     streamlit run indian_stock_screener.py
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from dataclasses import asdict, dataclass
from datetime import date, datetime, timedelta, timezone
import io
import math
from pathlib import Path
import re
import statistics
import sys
import time
from typing import Mapping, Sequence
from urllib.error import URLError
from urllib.request import Request, urlopen


NIFTY_URL = "https://archives.nseindia.com/content/indices/ind_nifty50list.csv"
INDEX_FEEDS = {
    "NIFTY 50": (NIFTY_URL, 50),
    "NIFTY 100": ("https://nsearchives.nseindia.com/content/indices/ind_nifty100list.csv", 100),
    "NIFTY 200": ("https://nsearchives.nseindia.com/content/indices/ind_nifty200list.csv", 200),
}
INDIA_TIME = timezone(timedelta(hours=5, minutes=30))
MIN_TURNOVER_INR = 10_000_000
DISCLAIMER = (
    "Research shortlist for a 6-24 month horizon; not personalized investment advice. "
    "Scores are relative, not expected returns or buy signals. Capital is at risk."
)
WEIGHTS = {
    "return_6m": (0.20, True),
    "return_12m": (0.20, True),
    "trend": (0.10, True),
    "volatility": (0.15, False),
    "max_drawdown": (0.15, False),
    "roe": (0.10, True),
    "pe": (0.10, False),
}


class DataError(ValueError):
    """Data is missing, stale, unsupported, or unsuitable for this screen."""


@dataclass(frozen=True)
class PriceBar:
    day: date
    adjusted_close: float
    close: float
    volume: float


@dataclass(frozen=True)
class Candidate:
    symbol: str
    company: str
    sector: str
    price_date: str
    close_inr: float
    return_6m: float
    return_12m: float
    trend: float
    volatility: float
    max_drawdown: float
    turnover_inr: float
    roe: float
    pe: float


@dataclass(frozen=True)
class RankedStock:
    rank: int
    score: float
    stock: Candidate
    explanation: str


def positive_integer(value: str) -> int:
    result = int(value)
    if result <= 0:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return result


def normalize_symbol(value: str) -> str:
    if not isinstance(value, str):
        raise DataError("NSE symbol must be text.")
    symbol = value.strip().upper()
    if symbol.endswith(".NS"):
        symbol = symbol[:-3]
    if not re.fullmatch(r"[A-Z0-9][A-Z0-9&-]*", symbol):
        raise DataError(f"Invalid NSE symbol: {value!r}. Use e.g. RELIANCE or TCS.NS.")
    return symbol + ".NS"


def parse_constituents(text: str) -> list[str]:
    reader = csv.DictReader(io.StringIO(text.lstrip("\ufeff")))
    if not reader.fieldnames or "Symbol" not in reader.fieldnames:
        raise DataError("Constituents CSV must contain a Symbol column.")
    symbols = list(dict.fromkeys(normalize_symbol(row["Symbol"]) for row in reader))
    if not symbols:
        raise DataError("Constituents CSV contains no shares.")
    return symbols


def download_index_symbols(index_name: str = "NIFTY 50") -> list[str]:
    url, expected = INDEX_FEEDS[index_name]
    request = Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urlopen(request, timeout=30) as response:
        text = response.read().decode("utf-8-sig")
    result = parse_constituents(text)
    if len(result) != expected:
        raise DataError(
            f"Official {index_name.title()} feed returned {len(result)} distinct shares, "
            f"expected {expected}. Check the feed or supply --constituents-file."
        )
    return result


def load_symbols(symbols: str | None, constituents_file: Path | None) -> list[str]:
    if symbols is not None:
        return list(dict.fromkeys(normalize_symbol(item) for item in symbols.split(",")))
    if constituents_file is not None:
        return parse_constituents(constituents_file.read_text(encoding="utf-8-sig"))
    return download_index_symbols("NIFTY 50")


def finite_number(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise DataError(f"Missing/non-numeric {label}.")
    result = float(value)
    if not math.isfinite(result):
        raise DataError(f"Non-finite {label}.")
    return result


def calculate_candidate(
    symbol: str,
    info: dict,
    bars: Sequence[PriceBar],
    today: date,
    *,
    require_trend: bool = True,
    min_turnover: float = MIN_TURNOVER_INR,
) -> Candidate:
    if info.get("quoteType") != "EQUITY" or info.get("currency") != "INR":
        raise DataError("Expected an INR-denominated equity.")
    pe = finite_number(info.get("trailingPE"), "trailing P/E")
    roe = finite_number(info.get("returnOnEquity"), "return on equity")
    if pe <= 0 or roe <= 0:
        raise DataError("Requires positive trailing P/E and return on equity.")
    # Today's daily candle can still be changing; only use earlier sessions.
    history = [bar for bar in bars if bar.day < today]
    if len(history) < 253:
        raise DataError(f"Need 253 completed daily bars; received {len(history)}.")
    if any(left.day >= right.day for left, right in zip(history, history[1:])):
        raise DataError("Price dates must be unique and increasing.")
    if (today - history[-1].day).days > 7:
        raise DataError(f"Stale prices: latest completed session is {history[-1].day}.")
    history = history[-253:]
    if not 300 <= (history[-1].day - history[0].day).days <= 400:
        raise DataError("253 daily bars do not span approximately one trading year.")
    for bar in history:
        for label, value in (
            ("adjusted close", bar.adjusted_close),
            ("close", bar.close),
            ("volume", bar.volume),
        ):
            number = finite_number(value, label)
            if number < 0 or (label != "volume" and number == 0):
                raise DataError(f"Invalid {label} on {bar.day}.")
    closes = [bar.adjusted_close for bar in history]
    return_6m = closes[-1] / closes[-127] - 1
    return_12m = closes[-1] / closes[-253] - 1
    sma200 = statistics.mean(closes[-200:])
    trend = closes[-1] / sma200 - 1
    turnover = statistics.mean(bar.close * bar.volume for bar in history[-20:])
    if require_trend and (return_6m <= 0 or trend <= 0):
        raise DataError("Fails trend filter: needs positive 6-month return and close > SMA200.")
    if turnover < min_turnover:
        raise DataError(
            f"Average 20-session traded value is below INR {min_turnover / 10_000_000:g} crore."
        )
    returns = [current / previous - 1 for previous, current in zip(closes, closes[1:])]
    volatility = statistics.stdev(returns[-63:]) * math.sqrt(252)
    peak = closes[0]
    drawdown = 0.0
    for close in closes:
        peak = max(peak, close)
        drawdown = max(drawdown, 1 - close / peak)
    return Candidate(
        symbol=symbol,
        company=str(info.get("longName") or info.get("shortName") or symbol),
        sector=str(info.get("sector") or "Unknown"),
        price_date=history[-1].day.isoformat(),
        close_inr=history[-1].close,
        return_6m=return_6m,
        return_12m=return_12m,
        trend=trend,
        volatility=volatility,
        max_drawdown=drawdown,
        turnover_inr=turnover,
        roe=roe,
        pe=pe,
    )


def percentile_scores(candidates: Sequence[Candidate]) -> dict[str, dict[str, float]]:
    """Per-factor percentile (0 worst, 1 best) of each share against its peers."""
    result: dict[str, dict[str, float]] = {stock.symbol: {} for stock in candidates}
    for metric, (_, higher_is_better) in WEIGHTS.items():
        values = [getattr(stock, metric) for stock in candidates]
        for stock in candidates:
            value = getattr(stock, metric)
            better_than = sum(
                other < value if higher_is_better else other > value for other in values
            )
            ties = sum(other == value for other in values) - 1
            result[stock.symbol][metric] = (
                (better_than + ties / 2) / (len(values) - 1) if len(values) > 1 else 0.5
            )
    return result


def rank_candidates(
    candidates: Sequence[Candidate],
    limit: int,
    weights: Mapping[str, float] | None = None,
) -> list[RankedStock]:
    if limit <= 0:
        raise ValueError("limit must be greater than zero")
    weights = {metric: weight for metric, (weight, _) in WEIGHTS.items()} if weights is None else weights
    total = sum(weights[metric] for metric in WEIGHTS)
    if total <= 0:
        raise ValueError("factor weights must add up to more than zero")
    percentiles = percentile_scores(candidates)
    scores = {
        stock.symbol: sum(
            100 * weights[metric] / total * percentiles[stock.symbol][metric]
            for metric in WEIGHTS
        )
        for stock in candidates
    }
    ordered = sorted(candidates, key=lambda stock: (-scores[stock.symbol], stock.symbol))
    return [
        RankedStock(
            rank=index,
            score=round(scores[stock.symbol], 2),
            stock=stock,
            explanation=(
                f"6m {stock.return_6m:+.1%}; 12m {stock.return_12m:+.1%}; "
                f"vs SMA200 {stock.trend:+.1%}; "
                f"volatility {stock.volatility:.1%}; drawdown {stock.max_drawdown:.1%}; "
                f"ROE {stock.roe:.1%}; P/E {stock.pe:.1f}"
            ),
        )
        for index, stock in enumerate(ordered[:limit], 1)
    ]


INFO_KEYS = ("quoteType", "currency", "trailingPE", "returnOnEquity", "longName", "shortName", "sector")


def fetch_raw(symbol: str) -> tuple[dict, list[PriceBar]]:
    import yfinance as yf

    yf.config.debug.hide_exceptions = False
    ticker = yf.Ticker(symbol)
    history = ticker.history(
        period="2y", interval="1d", auto_adjust=False, actions=False,
        timeout=20,
    )
    required = {"Close", "Adj Close", "Volume"}
    if history.empty or not required.issubset(history.columns):
        raise DataError("Daily history is empty or lacks Close, Adj Close, or Volume.")
    bars = [
        PriceBar(
            day=timestamp.date(),
            adjusted_close=float(row["Adj Close"]),
            close=float(row["Close"]),
            volume=float(row["Volume"]),
        )
        for timestamp, row in history.iterrows()
    ]
    info = ticker.get_info()
    return {key: info.get(key) for key in INFO_KEYS}, bars


def fetch_candidate(symbol: str, today: date) -> Candidate:
    info, bars = fetch_raw(symbol)
    return calculate_candidate(symbol, info, bars, today)


def csv_rows(ranked: Sequence[RankedStock], retrieved_at: str) -> list[dict]:
    rows = []
    for item in ranked:
        row = {
            "rank": item.rank, "score": item.score,
            "retrieved_at_utc": retrieved_at,
            **asdict(item.stock), "explanation": item.explanation,
        }
        # Prevent upstream company/sector text from becoming spreadsheet formulas.
        rows.append({
            key: "'" + value if isinstance(value, str)
            and value.startswith(("=", "+", "-", "@", "\t", "\r", "\n"))
            else value
            for key, value in row.items()
        })
    return rows


def write_csv_stream(handle, ranked: Sequence[RankedStock], retrieved_at: str) -> None:
    fields = [
        "rank", "score", "retrieved_at_utc", *Candidate.__dataclass_fields__,
        "explanation",
    ]
    writer = csv.DictWriter(handle, fieldnames=fields)
    writer.writeheader()
    writer.writerows(csv_rows(ranked, retrieved_at))


def write_csv(path: Path, ranked: Sequence[RankedStock], retrieved_at: str) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        write_csv_stream(handle, ranked, retrieved_at)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, epilog=DISCLAIMER)
    universe = parser.add_mutually_exclusive_group()
    universe.add_argument("--symbols", help="Comma-separated NSE symbols instead of Nifty 50.")
    universe.add_argument(
        "--constituents-file", type=Path, help="Local constituents CSV with a Symbol column."
    )
    parser.add_argument("--top", type=positive_integer, default=10, help="Maximum results (10).")
    parser.add_argument("--output", type=Path, help="Write the shortlist to this CSV path.")
    args = parser.parse_args(argv)
    try:
        from curl_cffi.requests.exceptions import RequestException
        from yfinance.exceptions import YFException
    except ImportError as error:
        print(
            f"Dependency unavailable: {error}. Run python -m pip install -r requirements.txt",
            file=sys.stderr,
        )
        return 1
    print(DISCLAIMER)
    retrieved_at = datetime.now(timezone.utc).isoformat()
    today = datetime.now(INDIA_TIME).date()
    try:
        symbols = load_symbols(args.symbols, args.constituents_file)
    except (OSError, URLError, UnicodeError, DataError, csv.Error) as error:
        print(f"Cannot load share universe: {error}", file=sys.stderr)
        return 1
    candidates = []
    skipped = 0
    for index, symbol in enumerate(symbols, 1):
        print(f"[{index}/{len(symbols)}] Checking {symbol}", file=sys.stderr)
        try:
            candidates.append(fetch_candidate(symbol, today))
        except (DataError, YFException, RequestException, OSError) as error:
            print(f"Skipped {symbol}: {error}", file=sys.stderr)
            skipped += 1
    ranked = rank_candidates(candidates, args.top)
    print(f"\nScreened {len(symbols)} shares; eligible {len(candidates)}; skipped {skipped}.")
    if not ranked:
        print("No eligible shares. No shortlist produced.", file=sys.stderr)
        return 1
    if len(ranked) < args.top:
        print(
            f"Only {len(ranked)} eligible shares; not filling the remaining places.",
            file=sys.stderr,
        )
    print("Scores compare eligible shares in this run only; 100 is not a forecast.")
    for item in ranked:
        stock = item.stock
        print(
            f"\n{item.rank:2}. {stock.symbol:<18} score {item.score:6.2f}/100  "
            f"close INR {stock.close_inr:,.2f} ({stock.price_date})"
            f"\n    {stock.company} | {stock.sector}\n    {item.explanation}"
        )
    if args.output:
        try:
            write_csv(args.output, ranked, retrieved_at)
        except (OSError, csv.Error) as error:
            print(f"Cannot save CSV: {error}", file=sys.stderr)
            return 1
        print(f"\nCSV saved: {args.output}")
    return 0


CUSTOM_UNIVERSE = "Custom symbols"
MAX_CUSTOM_SYMBOLS = 250
FETCH_WORKERS = 6
DATA_TTL_SECONDS = 30 * 60
RETRY_AFTER_SECONDS = 120
FACTOR_LABELS = {
    "return_6m": "6M return",
    "return_12m": "12M return",
    "trend": "Trend vs SMA200",
    "volatility": "Low volatility",
    "max_drawdown": "Low drawdown",
    "roe": "ROE",
    "pe": "Low P/E",
}
FACTOR_COLORS = {
    "return_6m": "#1f77b4",
    "return_12m": "#4c9be8",
    "trend": "#17becf",
    "volatility": "#2ca02c",
    "max_drawdown": "#98df8a",
    "roe": "#ff7f0e",
    "pe": "#d62728",
}


@dataclass(frozen=True)
class RawStock:
    """Downloaded Yahoo data (or the reason it failed), kept until expires_at."""

    expires_at: float
    fetched_at: float
    info: dict | None = None
    bars: list[PriceBar] | None = None
    error: str | None = None


@dataclass(frozen=True)
class ScreenRules:
    require_trend: bool
    min_turnover_inr: float
    min_roe: float
    max_pe: float


def _new_store() -> dict[str, RawStock]:
    return {}


def parse_symbol_list(text: str) -> list[str]:
    items = [item for item in re.split(r"[,\s;]+", text.strip()) if item]
    if not items:
        raise DataError("Enter at least one NSE symbol, e.g. RELIANCE, TCS.")
    symbols = list(dict.fromkeys(normalize_symbol(item) for item in items))
    if len(symbols) > MAX_CUSTOM_SYMBOLS:
        raise DataError(f"Enter at most {MAX_CUSTOM_SYMBOLS} symbols; received {len(symbols)}.")
    return symbols


def download_raw(symbol: str, store: dict[str, RawStock]) -> None:
    from curl_cffi.requests.exceptions import RequestException
    from yfinance.exceptions import YFException

    now = time.time()
    try:
        info, bars = fetch_raw(symbol)
        store[symbol] = RawStock(now + DATA_TTL_SECONDS, now, info=info, bars=bars)
    except DataError as error:
        store[symbol] = RawStock(now + DATA_TTL_SECONDS, now, error=str(error))
    except (YFException, RequestException, OSError) as error:
        message = str(error).strip()[:200] or type(error).__name__
        store[symbol] = RawStock(now + RETRY_AFTER_SECONDS, now, error=f"Download failed: {message}")
    except Exception as error:  # one malformed share must not abort the whole scan
        message = str(error).strip()[:200]
        store[symbol] = RawStock(
            now + RETRY_AFTER_SECONDS, now, error=f"Unexpected {type(error).__name__}: {message}"
        )


def load_raw_data(symbols: Sequence[str], store: dict[str, RawStock], label: str) -> None:
    import streamlit as st

    now = time.time()
    pending = [s for s in symbols if s not in store or store[s].expires_at <= now]
    if not pending:
        return
    progress = st.progress(0.0, text=f"Downloading {len(pending)} shares for {label}…")
    pool = ThreadPoolExecutor(max_workers=FETCH_WORKERS)
    try:
        futures = {pool.submit(download_raw, symbol, store): symbol for symbol in pending}
        for done, future in enumerate(as_completed(futures), 1):
            future.result()
            progress.progress(
                done / len(pending),
                text=f"Downloaded {done} of {len(pending)} · {futures[future].removesuffix('.NS')}",
            )
    finally:
        # A new Streamlit run interrupts this one; don't block it on queued downloads.
        pool.shutdown(wait=False, cancel_futures=True)
    progress.empty()


def screen_stock(symbol: str, raw: RawStock, today: date, rules: ScreenRules) -> Candidate:
    candidate = calculate_candidate(
        symbol, raw.info, raw.bars, today,
        require_trend=rules.require_trend, min_turnover=rules.min_turnover_inr,
    )
    if candidate.roe < rules.min_roe:
        raise DataError(f"ROE {candidate.roe:.1%} is below the {rules.min_roe:.0%} minimum.")
    if rules.max_pe and candidate.pe > rules.max_pe:
        raise DataError(f"Trailing P/E {candidate.pe:.1f} is above the {rules.max_pe:g} maximum.")
    return candidate


def reason_group(reason: str) -> str:
    return re.sub(r"[-+]?\d[\d,.]*%?", "#", reason).rstrip(".")


def short_symbol(symbol: str) -> str:
    return symbol.removesuffix(".NS")


def ranked_frame(ranked: Sequence[RankedStock]):
    import pandas as pd

    return pd.DataFrame([
        {
            "Rank": item.rank,
            "Symbol": short_symbol(item.stock.symbol),
            "Company": item.stock.company,
            "Sector": item.stock.sector,
            "Score": item.score,
            "Close (INR)": item.stock.close_inr,
            "6M %": item.stock.return_6m * 100,
            "12M %": item.stock.return_12m * 100,
            "vs SMA200 %": item.stock.trend * 100,
            "Volatility %": item.stock.volatility * 100,
            "Max drawdown %": item.stock.max_drawdown * 100,
            "ROE %": item.stock.roe * 100,
            "P/E": item.stock.pe,
            "Traded value (INR cr)": item.stock.turnover_inr / 10_000_000,
        }
        for item in ranked
    ])


def table_columns():
    import streamlit as st

    cc = st.column_config
    return {
        "Score": cc.ProgressColumn("Score", min_value=0, max_value=100, format="%.1f"),
        "Close (INR)": cc.NumberColumn(format="%.2f"),
        "6M %": cc.NumberColumn(format="%+.1f"),
        "12M %": cc.NumberColumn(format="%+.1f"),
        "vs SMA200 %": cc.NumberColumn(format="%+.1f"),
        "Volatility %": cc.NumberColumn(format="%.1f"),
        "Max drawdown %": cc.NumberColumn(format="%.1f"),
        "ROE %": cc.NumberColumn(format="%.1f"),
        "P/E": cc.NumberColumn(format="%.1f"),
        "Traded value (INR cr)": cc.NumberColumn(format="%.1f"),
    }


def contribution_chart(shortlist, percentiles, weights):
    import plotly.graph_objects as go

    total = sum(weights.values())
    labels = [f"#{item.rank} {short_symbol(item.stock.symbol)}" for item in shortlist]
    fig = go.Figure()
    for metric in WEIGHTS:
        points = [
            100 * weights[metric] / total * percentiles[item.stock.symbol][metric]
            for item in shortlist
        ]
        fig.add_bar(
            name=FACTOR_LABELS[metric], y=labels, x=points, orientation="h",
            marker_color=FACTOR_COLORS[metric],
            hovertemplate="%{y}<br>" + FACTOR_LABELS[metric] + ": %{x:.1f} pts<extra></extra>",
        )
    fig.update_layout(
        barmode="stack", height=max(340, 36 * len(shortlist) + 140),
        yaxis=dict(autorange="reversed"), xaxis=dict(title="Score contribution (points of 100)"),
        legend=dict(orientation="h", traceorder="normal", yanchor="top", y=-0.18, xanchor="left", x=0),
        margin=dict(l=10, r=10, t=10, b=10),
    )
    return fig


def risk_return_chart(ranked_all, shortlist):
    import plotly.graph_objects as go

    picked = {item.stock.symbol for item in shortlist}
    named = {item.stock.symbol for item in shortlist[:5]}
    label_slots = ["top center", "bottom center", "middle right", "middle left"]
    label_positions, labelled = [], 0
    for item in ranked_all:
        if item.stock.symbol in named:
            label_positions.append(label_slots[labelled % len(label_slots)])
            labelled += 1
        else:
            label_positions.append("top center")
    fig = go.Figure(go.Scatter(
        x=[item.stock.volatility * 100 for item in ranked_all],
        y=[item.stock.return_12m * 100 for item in ranked_all],
        mode="markers+text",
        text=[short_symbol(item.stock.symbol) if item.stock.symbol in named else "" for item in ranked_all],
        textposition=label_positions,
        customdata=[
            [item.stock.company, item.stock.sector, item.rank, item.score,
             item.stock.return_6m * 100, item.stock.max_drawdown * 100,
             item.stock.roe * 100, item.stock.pe]
            for item in ranked_all
        ],
        hovertemplate=(
            "<b>%{customdata[0]}</b> (%{customdata[1]})<br>Rank %{customdata[2]} · score %{customdata[3]:.1f}"
            "<br>Volatility %{x:.1f}% · 12M %{y:+.1f}% · 6M %{customdata[4]:+.1f}%"
            "<br>Max drawdown %{customdata[5]:.1f}% · ROE %{customdata[6]:.1f}% · P/E %{customdata[7]:.1f}"
            "<extra></extra>"
        ),
        marker=dict(
            size=[8 + 14 * math.sqrt(item.stock.turnover_inr / max(i.stock.turnover_inr for i in ranked_all))
                  for item in ranked_all],
            color=[item.score for item in ranked_all], colorscale="Viridis", cmin=0, cmax=100,
            colorbar=dict(title="Score"), opacity=0.85,
            line=dict(color=["#111" if item.stock.symbol in picked else "#bbb" for item in ranked_all],
                      width=[2 if item.stock.symbol in picked else 0.5 for item in ranked_all]),
        ),
    ))
    fig.add_hline(y=0, line_dash="dot", line_color="grey")
    fig.update_layout(
        height=480, margin=dict(l=10, r=10, t=10, b=10),
        xaxis=dict(title="Volatility, 63-day annualised (%) — lower is better"),
        yaxis=dict(title="12-month return (%)"),
    )
    return fig


def sector_chart(ranked_all):
    import plotly.graph_objects as go

    groups: dict[str, list[float]] = {}
    for item in ranked_all:
        groups.setdefault(item.stock.sector, []).append(item.score)
    rows = sorted((sum(scores) / len(scores), len(scores), sector) for sector, scores in groups.items())
    fig = go.Figure(go.Bar(
        x=[row[0] for row in rows], y=[row[2] for row in rows], orientation="h",
        text=[f"{row[0]:.1f} · {row[1]} share{'s' if row[1] != 1 else ''}" for row in rows],
        textposition="auto", marker_color="#4c9be8",
        hovertemplate="%{y}<br>Average score %{x:.1f}<extra></extra>",
    ))
    fig.update_layout(
        height=max(300, 34 * len(rows) + 100), margin=dict(l=10, r=10, t=10, b=10),
        xaxis=dict(title="Average score of eligible shares", range=[0, 100]),
    )
    return fig


def heatmap_chart(shortlist, percentiles):
    import plotly.graph_objects as go

    fig = go.Figure(go.Heatmap(
        z=[[percentiles[item.stock.symbol][m] * 100 for m in WEIGHTS] for item in shortlist],
        x=[FACTOR_LABELS[m] for m in WEIGHTS],
        y=[f"#{item.rank} {short_symbol(item.stock.symbol)}" for item in shortlist],
        colorscale="RdYlGn", zmin=0, zmax=100, texttemplate="%{z:.0f}",
        colorbar=dict(title="Percentile"),
        hovertemplate="%{y} · %{x}<br>Better than %{z:.0f}% of peers<extra></extra>",
    ))
    fig.update_layout(
        height=max(340, 30 * len(shortlist) + 120), margin=dict(l=10, r=10, t=10, b=10),
        yaxis=dict(autorange="reversed"), xaxis=dict(side="top"),
    )
    return fig


def price_chart(raw: RawStock, today: date):
    import pandas as pd
    import plotly.graph_objects as go

    bars = [bar for bar in raw.bars if bar.day < today]
    prices = pd.Series([bar.adjusted_close for bar in bars], index=[bar.day for bar in bars])
    sma200 = prices.rolling(200).mean()
    view = prices.index[-253:]
    fig = go.Figure()
    fig.add_scatter(x=view, y=prices.loc[view], name="Adjusted close", line=dict(color="#1f77b4", width=2))
    fig.add_scatter(x=view, y=sma200.loc[view], name="SMA200", line=dict(color="#ff7f0e", dash="dash"))
    fig.update_layout(
        height=380, margin=dict(l=10, r=10, t=10, b=10), hovermode="x unified",
        yaxis=dict(title="INR"), legend=dict(orientation="h", y=1.08, x=0),
    )
    return fig


def percentile_chart(item: RankedStock, percentiles):
    import plotly.graph_objects as go

    values = [percentiles[item.stock.symbol][m] * 100 for m in WEIGHTS]
    fig = go.Figure(go.Bar(
        x=values, y=[FACTOR_LABELS[m] for m in WEIGHTS], orientation="h",
        marker_color=[FACTOR_COLORS[m] for m in WEIGHTS], text=[f"{v:.0f}" for v in values],
        textposition="outside", cliponaxis=False,
        hovertemplate="%{y}: better than %{x:.0f}% of eligible peers<extra></extra>",
    ))
    fig.add_vline(x=50, line_dash="dot", line_color="grey")
    fig.update_layout(
        height=380, margin=dict(l=10, r=30, t=10, b=10), yaxis=dict(autorange="reversed"),
        xaxis=dict(title="Percentile vs eligible peers (100 = best)", range=[0, 110]),
    )
    return fig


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


def run_dashboard() -> None:
    import pandas as pd
    import streamlit as st

    st.set_page_config(page_title="Indian Stock Screener", page_icon="📈", layout="wide")
    st.title("📈 Indian Stock Screener")
    st.caption(
        "Ranks NSE shares for a 6-24 month research shortlist on momentum, risk and "
        "valuation relative to their peers."
    )
    st.info(DISCLAIMER)

    store = st.cache_resource(_new_store)()
    fetch_index = st.cache_data(ttl=3600, show_spinner=False)(download_index_symbols)

    universe_col, size_col, refresh_col, _ = st.columns([2, 2, 1, 2], vertical_alignment="bottom")
    universe = universe_col.selectbox("Stock universe", [*INDEX_FEEDS, CUSTOM_UNIVERSE], index=0)
    top_n = size_col.slider("Shortlist size", 3, 30, 10)
    refresh = refresh_col.button(
        "🔄 Refresh data", type="primary",
        help="Discard downloaded prices and fundamentals and fetch everything again.",
    )
    custom_text = ""
    if universe == CUSTOM_UNIVERSE:
        custom_text = st.text_area(
            "NSE symbols (comma or line separated)", "RELIANCE, TCS, HDFCBANK, INFY, ITC, LT, SBIN",
            height=90,
        )

    st.sidebar.header("Screen rules")
    require_trend = st.sidebar.checkbox(
        "Require positive 6M return and close above SMA200", value=True,
        help="The original screen's trend filter. Untick to rank shares in a downtrend as well.",
    )
    min_turnover_cr = st.sidebar.number_input(
        "Min average daily traded value (INR crore)", min_value=0.0, max_value=1000.0,
        value=MIN_TURNOVER_INR / 10_000_000, step=0.5,
    )
    min_roe_pct = st.sidebar.number_input(
        "Min return on equity (%)", min_value=0.0, max_value=100.0, value=0.0, step=1.0,
        help="Shares need a positive ROE regardless of this setting.",
    )
    max_pe = st.sidebar.number_input(
        "Max trailing P/E (0 = no limit)", min_value=0.0, max_value=1000.0, value=0.0, step=5.0,
    )
    st.sidebar.header("Factor weights")

    def reset_weights() -> None:
        for metric, (weight, _) in WEIGHTS.items():
            st.session_state[f"weight_{metric}"] = round(weight * 100)

    weights = {
        metric: float(st.sidebar.slider(
            FACTOR_LABELS[metric], 0, 100, round(weight * 100), 5, key=f"weight_{metric}",
        ))
        for metric, (weight, _) in WEIGHTS.items()
    }
    st.sidebar.button("Reset weights", on_click=reset_weights)
    if sum(weights.values()) <= 0:
        st.sidebar.error("Give at least one factor a weight above zero.")
        st.stop()
    st.sidebar.caption(
        "Weights are relative; they are rescaled so the score is always out of 100."
    )

    if refresh:
        store.clear()
        st.cache_data.clear()
    try:
        if universe == CUSTOM_UNIVERSE:
            symbols = parse_symbol_list(custom_text)
        else:
            symbols = fetch_index(universe)
    except (OSError, URLError, UnicodeError, DataError, csv.Error) as error:
        st.error(f"Cannot load share universe: {error}")
        st.stop()
    label = universe if universe != CUSTOM_UNIVERSE else f"{len(symbols)} custom shares"
    if len(symbols) > 60:
        st.caption(f"{label}: the first download takes a few minutes; later changes reuse it.")

    load_raw_data(symbols, store, label)

    today = datetime.now(INDIA_TIME).date()
    rules = ScreenRules(require_trend, min_turnover_cr * 10_000_000, min_roe_pct / 100, max_pe)
    candidates: list[Candidate] = []
    skipped: list[tuple[str, str]] = []
    for symbol in symbols:
        raw = store.get(symbol)
        if raw is None or raw.error:
            skipped.append((symbol, raw.error if raw else "No data downloaded."))
            continue
        try:
            candidates.append(screen_stock(symbol, raw, today, rules))
        except DataError as error:
            skipped.append((symbol, str(error)))

    fetched_times = [store[s].fetched_at for s in symbols if s in store]
    fetched_at = datetime.fromtimestamp(min(fetched_times), INDIA_TIME)
    skipped_frame = pd.DataFrame(
        [{"Symbol": short_symbol(s), "Reason": reason} for s, reason in skipped],
        columns=["Symbol", "Reason"],
    )
    if not candidates:
        st.warning(
            "No eligible shares with these rules. Review the reasons below, relax the screen "
            "rules in the sidebar, or press Refresh data to retry failed downloads."
        )
        fit_width(st.dataframe, skipped_frame, hide_index=True)
        st.stop()

    ranked_all = rank_candidates(
        candidates, len(candidates), {m: weights[m] / 100 for m in WEIGHTS}
    )
    percentiles = percentile_scores(candidates)
    shortlist = ranked_all[:top_n]
    as_of = max(stock.price_date for stock in candidates)
    st.caption(
        f"{label} · Prices as of {as_of} · Eligible {len(candidates)} of {len(symbols)} · "
        f"Data fetched {fetched_at:%d-%b-%Y %H:%M} IST"
    )

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Shares screened", len(symbols))
    k2.metric("Eligible", len(candidates))
    k3.metric("Skipped", len(skipped))
    k4.metric("Top ranked", short_symbol(ranked_all[0].stock.symbol), f"score {ranked_all[0].score:.1f}", delta_color="off")
    k5.metric("Median 12M return", f"{statistics.median(c.return_12m for c in candidates):+.1%}")

    shortlist_tab, compare_tab, detail_tab, skipped_tab, method_tab = st.tabs(
        ["🏆 Shortlist", "📊 Compare", "🔍 Share detail", f"🚫 Skipped ({len(skipped)})", "ℹ️ Method"]
    )

    with shortlist_tab:
        if len(shortlist) < top_n:
            st.caption(f"Only {len(shortlist)} eligible shares; the remaining places are not filled.")
        fit_width(
            st.dataframe, ranked_frame(shortlist), hide_index=True, column_config=table_columns(),
        )
        csv_buffer = io.StringIO()
        write_csv_stream(csv_buffer, shortlist, datetime.fromtimestamp(min(fetched_times), timezone.utc).isoformat())
        st.download_button(
            "⬇️ Download shortlist CSV", csv_buffer.getvalue(),
            file_name=f"{universe.replace(' ', '')}_shortlist_{today:%Y-%m-%d}.csv", mime="text/csv",
        )
        st.subheader("What drives each score")
        st.caption("Each bar adds up to the share's score; segments show how many points each factor contributed.")
        fit_width(st.plotly_chart, contribution_chart(shortlist, percentiles, weights))
        with st.expander(f"All {len(ranked_all)} eligible shares"):
            fit_width(
                st.dataframe, ranked_frame(ranked_all), hide_index=True,
                column_config=table_columns(),
            )

    with compare_tab:
        st.subheader("Risk vs return")
        st.caption(
            "Bubble size is traded value and colour is score. Outlined bubbles are the shortlist and "
            "the top 5 are labelled; hover over any bubble for its details."
        )
        fit_width(st.plotly_chart, risk_return_chart(ranked_all, shortlist))
        left, right = st.columns(2)
        with left:
            st.subheader("Factor percentiles")
            fit_width(st.plotly_chart, heatmap_chart(shortlist, percentiles))
        with right:
            st.subheader("Sectors")
            fit_width(st.plotly_chart, sector_chart(ranked_all))

    with detail_tab:
        names = {
            item.stock.symbol: f"#{item.rank} {short_symbol(item.stock.symbol)} — {item.stock.company}"
            for item in ranked_all
        }
        chosen = st.selectbox("Choose a share", list(names), format_func=names.get)
        item = next(entry for entry in ranked_all if entry.stock.symbol == chosen)
        stock = item.stock
        st.markdown(f"**{stock.company}** · {stock.sector} · prices as of {stock.price_date}")
        m1, m2, m3, m4, m5, m6 = st.columns(6)
        m1.metric("Rank / score", f"#{item.rank}", f"{item.score:.1f} / 100", delta_color="off")
        m2.metric("Close (INR)", f"{stock.close_inr:,.2f}")
        m3.metric("6M return", f"{stock.return_6m:+.1%}")
        m4.metric("12M return", f"{stock.return_12m:+.1%}")
        m5.metric("vs SMA200", f"{stock.trend:+.1%}")
        m6.metric("P/E", f"{stock.pe:.1f}")
        n1, n2, n3, n4 = st.columns(4)
        n1.metric("Volatility", f"{stock.volatility:.1%}")
        n2.metric("Max drawdown", f"{stock.max_drawdown:.1%}")
        n3.metric("ROE", f"{stock.roe:.1%}")
        n4.metric("Avg traded value", f"INR {stock.turnover_inr / 10_000_000:,.1f} cr")
        price_col, factor_col = st.columns(2)
        with price_col:
            st.subheader("Last 12 months vs SMA200")
            fit_width(st.plotly_chart, price_chart(store[chosen], today))
        with factor_col:
            st.subheader("Where it ranks on each factor")
            fit_width(st.plotly_chart, percentile_chart(item, percentiles))

    with skipped_tab:
        if not skipped:
            st.success("Every share in this universe passed the screen.")
        else:
            reasons = pd.Series([reason_group(reason) for _, reason in skipped]).value_counts()
            fit_width(
                st.dataframe, reasons.rename_axis("Reason").reset_index(name="Shares"),
                hide_index=True,
            )
            fit_width(st.dataframe, skipped_frame, hide_index=True)
            st.caption("Failed downloads are retried automatically after a couple of minutes, or press Refresh data.")

    with method_tab:
        total_weight = sum(weights.values())
        st.markdown(
            "**Score** — each factor is turned into a percentile against the other eligible "
            "shares in this run (ties share the average), multiplied by its weight, and added "
            "up to a score out of 100. It is relative, not an expected return or a buy signal."
        )
        fit_width(
            st.dataframe,
            pd.DataFrame([
                {
                    "Factor": FACTOR_LABELS[m],
                    "Better when": "higher" if higher else "lower",
                    "Weight %": weights[m] / total_weight * 100,
                }
                for m, (_, higher) in WEIGHTS.items()
            ]),
            hide_index=True,
            column_config={"Weight %": st.column_config.NumberColumn(format="%.1f")},
        )
        st.markdown(
            "**Eligibility** — an INR-denominated equity with positive trailing P/E and ROE, "
            "253 completed daily bars ending within 7 days, and the sidebar rules above. "
            "Today's unfinished candle is ignored.\n\n"
            "**Data** — NSE index constituent lists; prices and fundamentals from Yahoo Finance "
            "via yfinance, cached for 30 minutes. Returns use adjusted closes; volatility is the "
            "63-day annualised standard deviation of daily returns; drawdown is the worst "
            "peak-to-trough fall over the last 253 sessions."
        )
        st.caption(DISCLAIMER)


if __name__ == "__main__":
    if running_in_streamlit():
        run_dashboard()
    else:
        sys.exit(main())

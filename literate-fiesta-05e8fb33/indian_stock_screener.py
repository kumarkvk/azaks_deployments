"""Screen NSE shares for medium-term research, not personalized investment advice."""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass
from datetime import date, datetime, timedelta, timezone
import io
import math
from pathlib import Path
import re
import statistics
import sys
from typing import Sequence
from urllib.error import URLError
from urllib.request import Request, urlopen


NIFTY_URL = "https://archives.nseindia.com/content/indices/ind_nifty50list.csv"
INDIA_TIME = timezone(timedelta(hours=5, minutes=30))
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


def load_symbols(symbols: str | None, constituents_file: Path | None) -> list[str]:
    if symbols is not None:
        return list(dict.fromkeys(normalize_symbol(item) for item in symbols.split(",")))
    if constituents_file is not None:
        return parse_constituents(constituents_file.read_text(encoding="utf-8-sig"))
    request = Request(NIFTY_URL, headers={"User-Agent": "Mozilla/5.0"})
    with urlopen(request, timeout=30) as response:
        text = response.read().decode("utf-8-sig")
    result = parse_constituents(text)
    if len(result) != 50:
        raise DataError(
            f"Official Nifty 50 feed returned {len(result)} distinct shares, expected 50. "
            "Check the feed or supply --constituents-file."
        )
    return result


def finite_number(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise DataError(f"Missing/non-numeric {label}.")
    result = float(value)
    if not math.isfinite(result):
        raise DataError(f"Non-finite {label}.")
    return result


def calculate_candidate(
    symbol: str, info: dict, bars: Sequence[PriceBar], today: date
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
    if return_6m <= 0 or trend <= 0:
        raise DataError("Fails trend filter: needs positive 6-month return and close > SMA200.")
    if turnover < 10_000_000:
        raise DataError("Average 20-session traded value is below INR 1 crore.")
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


def rank_candidates(candidates: Sequence[Candidate], limit: int) -> list[RankedStock]:
    if limit <= 0:
        raise ValueError("limit must be greater than zero")
    scores = {stock.symbol: 0.0 for stock in candidates}
    for metric, (weight, higher_is_better) in WEIGHTS.items():
        values = [getattr(stock, metric) for stock in candidates]
        for stock in candidates:
            value = getattr(stock, metric)
            better_than = sum(
                other < value if higher_is_better else other > value for other in values
            )
            ties = sum(other == value for other in values) - 1
            percentile = (
                (better_than + ties / 2) / (len(values) - 1) if len(values) > 1 else 0.5
            )
            scores[stock.symbol] += 100 * weight * percentile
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


def fetch_candidate(symbol: str, today: date) -> Candidate:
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
    return calculate_candidate(symbol, ticker.get_info(), bars, today)


def write_csv(path: Path, ranked: Sequence[RankedStock], retrieved_at: str) -> None:
    fields = [
        "rank", "score", "retrieved_at_utc", *Candidate.__dataclass_fields__,
        "explanation",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for item in ranked:
            row = {
                "rank": item.rank, "score": item.score,
                "retrieved_at_utc": retrieved_at,
                **asdict(item.stock), "explanation": item.explanation,
            }
            # Prevent upstream company/sector text from becoming spreadsheet formulas.
            writer.writerow({
                key: "'" + value if isinstance(value, str)
                and value.startswith(("=", "+", "-", "@", "\t", "\r", "\n"))
                else value
                for key, value in row.items()
            })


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


if __name__ == "__main__":
    sys.exit(main())

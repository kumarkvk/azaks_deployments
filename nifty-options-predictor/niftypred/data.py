"""Market data access: yfinance index/VIX history, NSE session, F&O bhavcopy archive."""
from __future__ import annotations

import io
import random
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta, timezone

import numpy as np
import pandas as pd
import requests

from . import config

IST = timezone(timedelta(hours=5, minutes=30))
_MONTHS = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"]
NEW_BHAV_URL = "https://nsearchives.nseindia.com/content/fo/BhavCopy_NSE_FO_0_0_0_{ymd}_F_0000.csv.zip"
OLD_BHAV_URL = "https://nsearchives.nseindia.com/content/historical/DERIVATIVES/{y}/{mon}/fo{dd}{mon}{y}bhav.csv.zip"
NEW_FORMAT_FROM = date(2024, 7, 1)
OPTIONS_CSV = config.DATA_DIR / "nifty_options.csv.gz"
OPTION_COLUMNS = ["date", "expiry", "strike", "type", "open", "high", "low", "close", "settle", "volume", "oi"]


def now_ist() -> datetime:
    return datetime.now(IST)


# --------------------------------------------------------------------------- index + VIX


def _flatten(df: pd.DataFrame) -> pd.DataFrame:
    if isinstance(df.columns, pd.MultiIndex):
        df = df.copy()
        df.columns = df.columns.get_level_values(0)
    return df


def _naive_dates(index: pd.Index) -> pd.DatetimeIndex:
    idx = pd.DatetimeIndex(index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    return idx.normalize()


def download_market(start: str = config.MARKET_START) -> pd.DataFrame:
    """Daily Nifty 50 OHLC joined with India VIX close."""
    import yfinance as yf

    def grab(ticker: str) -> pd.DataFrame:
        df = _flatten(yf.download(ticker, start=start, interval="1d", auto_adjust=False, progress=False))
        if df.empty:
            raise RuntimeError(f"yfinance returned no data for {ticker}")
        df.index = _naive_dates(df.index)
        return df[~df.index.duplicated(keep="last")]

    nifty, vix = grab(config.NIFTY_TICKER), grab(config.VIX_TICKER)
    m = pd.DataFrame(
        {
            "open": nifty["Open"],
            "high": nifty["High"],
            "low": nifty["Low"],
            "close": nifty["Close"],
            "vix": vix["Close"].reindex(nifty.index).ffill(limit=3),
        }
    )
    return clean_market(m)


def clean_market(m: pd.DataFrame) -> pd.DataFrame:
    """Repair inconsistent OHLC rows and drop non-positive prints / impossible jumps."""
    cols = ["open", "high", "low", "close"]
    m = m.sort_index().dropna(subset=cols)
    m = m[(m[cols] > 0).all(axis=1)].copy()
    m["high"] = m[cols].max(axis=1)
    m["low"] = m[cols].min(axis=1)
    jump = np.log(m["close"] / m["close"].shift(1)).abs()
    return m[~(jump > 0.20)]


def drop_incomplete_bar(m: pd.DataFrame, now: datetime | None = None) -> pd.DataFrame:
    """Remove today's still-forming bar when the market has not yet closed (15:30 IST + buffer)."""
    now = now or now_ist()
    if len(m) and m.index[-1].date() == now.date() and (now.hour, now.minute) < (15, 45):
        return m.iloc[:-1]
    return m


def load_market(refresh: bool = False, max_age_hours: float = 6.0) -> pd.DataFrame:
    """Cached market history; refreshes from yfinance when stale or when refresh=True."""
    path = config.MARKET_CSV
    if path.exists() and not refresh:
        age_h = (time.time() - path.stat().st_mtime) / 3600
        if age_h <= max_age_hours:
            return _read_market(path)
    try:
        m = download_market()
        config.DATA_DIR.mkdir(parents=True, exist_ok=True)
        m.to_csv(path)
        return m
    except Exception as exc:  # network/yfinance problems should not kill an offline analysis
        if path.exists():
            print(f"[warn] market refresh failed ({exc}); using cached data from {path}")
            return _read_market(path)
        raise


def _read_market(path) -> pd.DataFrame:
    return pd.read_csv(path, index_col=0, parse_dates=True).sort_index()


# --------------------------------------------------------------------------- NSE live session


class NSESession:
    """requests session that performs NSE's cookie handshake and retries."""

    def __init__(self, timeout: float = 20.0):
        self.timeout = timeout
        self._s = requests.Session()
        self._s.headers.update(config.NSE_HEADERS)
        self._warm = False

    def _warmup(self) -> None:
        self._s.get(f"{config.NSE_HOME}/option-chain", timeout=self.timeout)
        self._warm = True

    def get_json(self, path: str, params: dict | None = None, retries: int = 3):
        last = "no response"
        for attempt in range(retries):
            try:
                if not self._warm:
                    self._warmup()
                r = self._s.get(config.NSE_HOME + path, params=params, timeout=self.timeout)
                if r.status_code == 200 and r.text.lstrip().startswith(("{", "[")):
                    return r.json()
                last = f"HTTP {r.status_code}"
            except requests.RequestException as exc:
                last = type(exc).__name__
            self._warm = False
            time.sleep(1.5 * (attempt + 1))
        raise RuntimeError(f"NSE request failed for {path}: {last}")


# --------------------------------------------------------------------------- F&O bhavcopy


def _bhav_urls(d: date) -> list[str]:
    old = OLD_BHAV_URL.format(y=d.year, mon=_MONTHS[d.month - 1], dd=f"{d.day:02d}")
    new = NEW_BHAV_URL.format(ymd=d.strftime("%Y%m%d"))
    return [old] if d < NEW_FORMAT_FROM else [new, old]


def _parse_bhav(raw: bytes) -> pd.DataFrame:
    z = zipfile.ZipFile(io.BytesIO(raw))
    df = pd.read_csv(z.open(z.namelist()[0]))
    df.columns = [c.strip() for c in df.columns]
    if "TckrSymb" in df.columns:  # UDiFF format (from July 2024)
        df = df[(df["TckrSymb"] == "NIFTY") & (df["FinInstrmTp"] == "IDO")]
        out = pd.DataFrame(
            {
                "date": pd.to_datetime(df["TradDt"]),
                "expiry": pd.to_datetime(df["XpryDt"]),
                "strike": df["StrkPric"].astype(float),
                "type": df["OptnTp"].str.strip(),
                "open": df["OpnPric"],
                "high": df["HghPric"],
                "low": df["LwPric"],
                "close": df["ClsPric"],
                "settle": df["SttlmPric"],
                "volume": df["TtlTradgVol"],
                "oi": df["OpnIntrst"],
            }
        )
    else:  # legacy format
        df = df[(df["INSTRUMENT"] == "OPTIDX") & (df["SYMBOL"] == "NIFTY")]
        out = pd.DataFrame(
            {
                "date": pd.to_datetime(df["TIMESTAMP"], format="%d-%b-%Y"),
                "expiry": pd.to_datetime(df["EXPIRY_DT"], format="%d-%b-%Y"),
                "strike": df["STRIKE_PR"].astype(float),
                "type": df["OPTION_TYP"].str.strip(),
                "open": df["OPEN"],
                "high": df["HIGH"],
                "low": df["LOW"],
                "close": df["CLOSE"],
                "settle": df["SETTLE_PR"],
                "volume": df["CONTRACTS"],
                "oi": df["OPEN_INT"],
            }
        )
    out = out[(out["volume"] > 0) & (out["close"] > 0) & out["type"].isin(["CE", "PE"])]
    out = out[(out["expiry"] - out["date"]).dt.days.between(0, 70)]
    return out.reset_index(drop=True)[OPTION_COLUMNS]


_local = threading.local()


def _fetch_bhav_day(d: date) -> pd.DataFrame | None:
    """Download and slim one day's file. None means NSE has no file (holiday)."""
    if not hasattr(_local, "session"):
        _local.session = requests.Session()
        _local.session.headers.update({"User-Agent": config.NSE_HEADERS["User-Agent"]})
    for url in _bhav_urls(d):
        for attempt in range(4):
            try:
                r = _local.session.get(url, timeout=60)
            except requests.RequestException:
                time.sleep(2 * (attempt + 1))
                continue
            if r.status_code == 200:
                return _parse_bhav(r.content)
            if r.status_code == 404:
                break
            time.sleep(2 * (attempt + 1))
        else:
            raise RuntimeError(f"giving up on {url}")
    return None


def _day_path(d: date):
    return config.BHAV_DIR / f"{d:%Y%m%d}.csv.gz"


def download_bhavcopies(dates: list[date], workers: int = 4) -> tuple[int, list[date]]:
    """Fetch any day not yet cached. Returns (newly_downloaded, dates_without_a_file)."""
    config.BHAV_DIR.mkdir(parents=True, exist_ok=True)
    todo = [d for d in dates if not _day_path(d).exists()]
    missing: list[date] = []
    done = 0

    def work(d: date):
        time.sleep(random.uniform(0.05, 0.25))
        return d, _fetch_bhav_day(d)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(work, d) for d in todo]
        for i, fut in enumerate(as_completed(futures), 1):
            try:
                d, df = fut.result()
            except Exception as exc:
                print(f"[warn] {exc}")
                continue
            if df is None:
                missing.append(d)
            else:
                df.to_csv(_day_path(d), index=False, compression="gzip")
                done += 1
            if i % 100 == 0 or i == len(todo):
                print(f"  bhavcopy {i}/{len(todo)} fetched")
    return done, sorted(missing)


def consolidate_options() -> pd.DataFrame:
    """Merge the per-day cache into one file used by the backtester."""
    files = sorted(config.BHAV_DIR.glob("*.csv.gz"))
    if not files:
        raise FileNotFoundError("No bhavcopy cache found; run `update-data` first.")
    frames = [pd.read_csv(f, parse_dates=["date", "expiry"]) for f in files]
    allo = pd.concat([f for f in frames if len(f)], ignore_index=True).sort_values(["date", "expiry", "type", "strike"])
    allo.to_csv(OPTIONS_CSV, index=False, compression="gzip")
    return allo


def load_options_history() -> pd.DataFrame:
    if not OPTIONS_CSV.exists():
        return consolidate_options()
    return pd.read_csv(OPTIONS_CSV, parse_dates=["date", "expiry"])

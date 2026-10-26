"""Live NSE option chain: fetch, normalise, summarise and price a structure.

Only the `signal` command uses this module. The models and the backtest never depend on it, and
every function here may fail (NSE throttles scrapers), so callers must treat it as optional.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time

import numpy as np
import pandas as pd

from . import config
from .costs import Leg
from .data import NSESession
from .options import forward_from_parity, implied_vol, max_pain, nearest_available
from .strategy import snap_legs, target_strikes

_DATE_FMT = "%d-%b-%Y"
_STAMP_FORMATS = ("%d-%b-%Y %H:%M:%S", "%d-%b-%Y %H:%M")
EXPIRY_CLOSE = time(15, 30)


def _num(x) -> float:
    try:
        return float(str(x).replace(",", ""))
    except (TypeError, ValueError):
        return float("nan")


def _parse_stamp(text: str) -> datetime:
    for fmt in _STAMP_FORMATS:
        try:
            return datetime.strptime(text, fmt)
        except ValueError:
            continue
    raise ValueError(f"unrecognised NSE timestamp {text!r}")


@dataclass
class Chain:
    expiry: date
    spot: float
    asof: datetime  # NSE snapshot time, naive IST
    quotes: pd.DataFrame  # strike, type, ltp, bid, ask, mid, oi, oi_change, volume


def fetch_expiries(session: NSESession) -> list[date]:
    info = session.get_json("/api/option-chain-contract-info", {"symbol": "NIFTY"})
    return sorted(datetime.strptime(s, _DATE_FMT).date() for s in info["expiryDates"])


def _quotes(rows: list[dict]) -> pd.DataFrame:
    out = []
    for row in rows:
        for opt_type in ("CE", "PE"):
            leg = row.get(opt_type)
            if not leg:
                continue
            out.append(
                {
                    "strike": _num(row.get("strikePrice", leg.get("strikePrice"))),
                    "type": opt_type,
                    "ltp": _num(leg.get("lastPrice")),
                    "bid": _num(leg.get("buyPrice1")),
                    "ask": _num(leg.get("sellPrice1")),
                    "oi": _num(leg.get("openInterest")),
                    "oi_change": _num(leg.get("changeinOpenInterest")),
                    "volume": _num(leg.get("totalTradedVolume")),
                }
            )
    if not out:
        return pd.DataFrame(columns=["strike", "type", "ltp", "bid", "ask", "oi", "oi_change", "volume", "mid"])
    q = pd.DataFrame(out)
    two_sided = (q["bid"] > 0) & (q["ask"] >= q["bid"])
    q["mid"] = np.where(two_sided, (q["bid"] + q["ask"]) / 2.0, np.where(q["ltp"] > 0, q["ltp"], np.nan))
    return q.drop_duplicates(["strike", "type"]).sort_values(["type", "strike"]).reset_index(drop=True)


def fetch_chain(session: NSESession, expiry: date) -> Chain:
    payload = session.get_json(
        "/api/option-chain-v3",
        {"type": "Indices", "symbol": "NIFTY", "expiry": expiry.strftime(_DATE_FMT)},
    )
    rec = payload["records"]
    quotes = _quotes(rec["data"])
    if quotes.empty:
        raise RuntimeError(f"NSE returned an empty chain for {expiry}")
    return Chain(expiry=expiry, spot=_num(rec["underlyingValue"]), asof=_parse_stamp(rec["timestamp"]), quotes=quotes)


def live_bar(session: NSESession) -> dict | None:
    """Provisional Nifty 50 OHLC and India VIX from NSE's index dashboard."""
    payload = session.get_json("/api/allIndices")
    rows = {r.get("index"): r for r in payload.get("data", [])}
    nifty, vix = rows.get("NIFTY 50"), rows.get("INDIA VIX")
    if not nifty or not vix:
        return None
    stamp = _parse_stamp(payload["timestamp"])
    bar = {
        "date": pd.Timestamp(stamp.date()),
        "stamp": stamp,
        "open": _num(nifty["open"]),
        "high": _num(nifty["high"]),
        "low": _num(nifty["low"]),
        "close": _num(nifty["last"]),
        "vix": _num(vix["last"]),
    }
    return bar if all(np.isfinite(v) and v > 0 for k, v in bar.items() if k not in ("date", "stamp")) else None


def years_to_expiry(chain: Chain) -> float:
    end = datetime.combine(chain.expiry, EXPIRY_CLOSE)
    return max((end - chain.asof).total_seconds(), 0.0) / (365.0 * 86400.0)


def analyse(chain: Chain, rate: float = config.RISK_FREE_RATE) -> dict:
    """Option-chain context: forward, ATM IV (own Black-76), straddle, PCR, max pain, OI walls, skew."""
    q, spot = chain.quotes, chain.spot
    t = years_to_expiry(chain)
    calls = q[q["type"] == "CE"].set_index("strike").sort_index()
    puts = q[q["type"] == "PE"].set_index("strike").sort_index()
    both = calls.index.intersection(puts.index)
    near = both[(both >= 0.95 * spot) & (both <= 1.05 * spot)]
    if len(near) == 0:
        near = both

    fwd = forward_from_parity(near.to_numpy(), calls.loc[near, "mid"].to_numpy(), puts.loc[near, "mid"].to_numpy(), t, rate)
    if not np.isfinite(fwd) or abs(fwd / spot - 1) > 0.03:
        fwd = spot

    def iv(df: pd.DataFrame, strike: float, is_call: bool) -> float:
        price = df["mid"].get(strike, np.nan)
        return implied_vol(float(price), fwd, strike, t, rate, is_call) if np.isfinite(price) else float("nan")

    atm = nearest_available(fwd, near.to_numpy())
    atm_ivs = [iv(calls, atm, True), iv(puts, atm, False)]
    atm_iv = float(np.nanmean(atm_ivs)) if np.isfinite(atm_ivs).any() else float("nan")
    straddle = float(calls["mid"].get(atm, np.nan) + puts["mid"].get(atm, np.nan))

    k_put = nearest_available(0.97 * fwd, puts.index.to_numpy())
    k_call = nearest_available(1.03 * fwd, calls.index.to_numpy())
    skew = iv(puts, k_put, False) - iv(calls, k_call, True)

    call_oi, put_oi = calls["oi"].fillna(0.0), puts["oi"].fillna(0.0)
    return {
        "expiry": chain.expiry,
        "asof": chain.asof,
        "spot": spot,
        "years_to_expiry": t,
        "days_to_expiry": t * 365.0,
        "forward": float(fwd),
        "atm_strike": float(atm),
        "atm_iv": atm_iv,
        "straddle": straddle,
        "straddle_pct": straddle / float(fwd),
        "skew_3pct": float(skew),
        "pcr_oi": float(put_oi.sum() / call_oi.sum()) if call_oi.sum() > 0 else float("nan"),
        "pcr_volume": float(puts["volume"].sum() / calls["volume"].sum()) if calls["volume"].sum() > 0 else float("nan"),
        "max_pain": max_pain(both.to_numpy(), call_oi.loc[both].to_numpy(), put_oi.loc[both].to_numpy()),
        "call_walls": [(float(k), float(v)) for k, v in call_oi[call_oi.index > spot].nlargest(3).items()],
        "put_walls": [(float(k), float(v)) for k, v in put_oi[put_oi.index < spot].nlargest(3).items()],
    }


def build_legs(chain: Chain, name: str, bias: int, forward: float, move: float) -> list[Leg] | None:
    """Pick listed strikes for the structure and price each leg at the live mid.

    exit == entry, i.e. `Leg` carries a flat-price scenario that the cost model can use.
    """
    q = chain.quotes.dropna(subset=["mid"])
    available = {t: np.sort(q.loc[q["type"] == t, "strike"].to_numpy()) for t in ("CE", "PE")}
    snapped = snap_legs(target_strikes(name, bias, forward, move), available)
    if snapped is None:
        return None
    legs = []
    for opt_type, side, strike in snapped:
        mid = float(q[(q["type"] == opt_type) & (q["strike"] == strike)]["mid"].iloc[0])
        legs.append(Leg(strike, opt_type, side, entry=mid, exit=mid))
    return legs

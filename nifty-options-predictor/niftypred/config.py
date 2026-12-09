"""Static configuration and market constants."""
from __future__ import annotations

from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
BHAV_DIR = DATA_DIR / "bhav"
MARKET_CSV = DATA_DIR / "market.csv"
OOS_CSV = DATA_DIR / "oos_predictions.csv"
SKILL_JSON = DATA_DIR / "model_skill.json"
BACKTEST_JSON = DATA_DIR / "backtest_summary.json"

# P&L for every historic trade is expressed per lot at today's lot size so
# results from different years are comparable.
LOT_SIZE = 65
STRIKE_STEP = 50

# Used only when a forward cannot be inferred from put-call parity.
RISK_FREE_RATE = 0.065

NIFTY_TICKER = "^NSEI"
VIX_TICKER = "^INDIAVIX"
MARKET_START = "2007-09-17"

# Real option prices are downloaded from this date (old + new NSE file formats work).
BHAV_START = date(2019, 7, 1)

NSE_HOME = "https://www.nseindia.com"
NSE_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
    ),
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "en-US,en;q=0.9",
    "Referer": "https://www.nseindia.com/option-chain",
}

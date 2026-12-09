# NIFTY After-Market Scanner

A Streamlit educational dashboard for NIFTY 50, NIFTY 100 and NIFTY 200 constituents.

## Features
- Downloads index constituent CSV files from NSE archive endpoints.
- Downloads daily OHLCV history from Yahoo Finance using `yfinance`.
- Screens for fresh closing breakouts, breakout retests, strong closes near day high, and positive high-volume sessions.
- Displays SMA20/50/200, RSI(14), relative volume, close position, distance from day high and a descriptive screening score.
- Historical follow-through analysis: subsequent 5- and 10-session close-to-close returns after each signal.
- CSV and Excel exports.
- Optional SMTP summary email.

## Run on Windows
```powershell
py -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

## Run on Ubuntu/macOS
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

Open the local URL printed by Streamlit (normally http://localhost:8501).

## Optional email configuration
Set environment variables before starting Streamlit.

PowerShell:
```powershell
$env:SMTP_USER="your_sender@gmail.com"
$env:SMTP_PASSWORD="your_app_password"
$env:SMTP_HOST="smtp.gmail.com"
$env:SMTP_PORT="587"
streamlit run app.py
```

Ubuntu/macOS:
```bash
export SMTP_USER="your_sender@gmail.com"
export SMTP_PASSWORD="your_app_password"
export SMTP_HOST="smtp.gmail.com"
export SMTP_PORT="587"
streamlit run app.py
```
Use an email-provider app password if required. Do not commit credentials to GitHub or share them.

## Signal definitions
- Fresh breakout: today's close crosses above the prior `breakout lookback` sessions' highest high.
- Breakout retest: within the prior 10 sessions a fresh breakout occurred; today's low comes within the selected tolerance of that breakout level, today's close remains near/above the level, and the candle closes bullish.
- Strong close: positive daily change, close in the selected upper fraction of the day's range, and within the selected distance of the day's high.
- High volume: positive daily change and volume at least the selected multiple of the rolling 20-session average.

## Important limitations
- Yahoo Finance is an unofficial data source; data may be delayed, incomplete, adjusted, rate-limited or unavailable. NSE CSV endpoints may change or block automated requests.
- The app uses daily bars. It does not calculate true intraday VWAP or delivery percentage.
- The score is a transparent descriptive ranking of technical conditions, not a probability, target, or buy/sell recommendation.
- Historical follow-through is a simple event study, not a full trading-system backtest. It does not account for slippage, brokerage, taxes, execution timing, survivorship bias or all corporate actions. Overlapping observations are included.
- Run after the cash-market close and check the displayed latest data date before interpreting the results.
- This project does not place orders or provide personalized financial advice.

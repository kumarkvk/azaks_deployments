NIFTY 50 Support / Resistance Breakout Detector

1. Install Python 3.10 or newer.
2. Open Command Prompt in this folder.
3. Run: py -m venv .venv
4. Activate: .venv\Scripts\activate
5. Install: pip install -r requirements.txt
6. Start: streamlit run app.py

The app fetches Yahoo Finance 5-minute candles for ^NSEI and refreshes automatically.
Default support/resistance levels are transcribed from the TradingView image dated
16-Dec-2026. Update them in the sidebar as market structure changes.

Important:
- Yahoo Finance may not provide meaningful NIFTY spot volume.
- The app does not invent volume or calculate VWAP when volume is unavailable.
- Breakout/breakdown requires a completed 5-minute candle close beyond the configured zone.
- Educational monitoring only; no investment advice or order execution.

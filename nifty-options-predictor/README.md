# nifty-options-predictor

A research toolkit for one question: **can an end-of-day model predict NSE Nifty option trades well enough to pay after costs?**

Short answer, from leak-free tests on 7 years of real NSE option prices: **no.** There is no reliable "Nifty options predictor" in the wild either (survey below), and this project's honest tests agree. What you get is a rigorous, reproducible way to check any such claim, including your own ideas.

> Educational research code. Not investment advice, not a trading system, no warranty. Options can lose 100% of the premium you pay, and short option structures can lose far more than they earn.

## 1. What already exists (survey, Oct 2026)

| Category | Examples | What they do | Verdict |
|---|---|---|---|
| Option-chain / OI analysers | VarunS2002/Python-NSE-Option-Chain-Analyzer (670 stars, GPL-3.0), atrybyme, ashok-kollipara/options-oi, sumitsainidev/OIAnalysis, aadityatamrakar/option_chain_analysis | Pull the NSE chain, show PCR, max pain, OI walls | Descriptive; no predictive validation |
| Rule-based strategies and backtests | Aditya0049/NIFTY-OPTIONS-TRADING-AI (claims a 60.9% win rate), chandrunit/nifty-options-backtester, KanishkDevBangia/nifty-options-backtest | Fixed entry/exit rules replayed on history | A win rate is not a profit; no edge shown after costs |
| ML "predictors" | shahzebkhan-os/nse-options-ml, monikerprivacy-byte/nifty-xgboost-15m-research, many LSTM notebooks | XGBoost / LSTM on price + indicators | Demos; none found with purged walk-forward + real option prices + costs |
| Execution / infrastructure | marketcalls/openalgo (2.9k stars), srikar-kodakandla/fully-automated-nifty-options-trading (258), buzzsubash/algo_trading_strategies_india, aeron7/nsepython (371; its option-chain call broke after an NSE API change), RuchiTanmay/nselib | Data access, broker APIs, order automation | Plumbing, not alpha |
| Commercial | Sensibull, Opstra, Tradetron, Streak, AlgoTest | Strategy builders, payoff / IV analytics, no-code backtesting | Tools, not predictors (not evaluated in depth) |

This is a skim of READMEs and code, not an audit of each repository.

**Reality check.** SEBI's study of FY2024-25: about 91% of individual F&O traders lost money; aggregate net loss about Rs 1.06 lakh crore (+41% year on year); roughly 96 lakh traders (-20%); average loss about Rs 1.1 lakh.

## 2. What this project does

```
update-data -> evaluate -> backtest -> signal
                   \-> chain-test
```

| Module | Role |
|---|---|
| `data.py` | Nifty and India VIX history (yfinance); NSE F&O bhavcopy download, cache and consolidation (old and new NSE file formats) |
| `features.py` | 36 daily features known at the close of day t (returns, trend, RSI/MACD/Bollinger, realised vol, ATR, VIX level/changes/z-score, day of week); targets kept separate |
| `models.py` | Walk-forward logistic + gradient-boosting direction ensemble; HAR-style volatility forecast; metrics, calibration buckets, permutation tests |
| `options.py` | Black-76 pricing, implied vol, forward from put-call parity, max pain |
| `strategy.py` | Long ATM, debit/credit spreads, iron condor; strike selection in multiples of the predicted 1-day move; payoff profile; the decision rule |
| `costs.py` | Date-aware Indian F&O costs: STT schedule, exchange, SEBI, stamp, GST, flat per-order brokerage, slippage |
| `backtest.py` | Replays each structure on the actual bhavcopy prices of the actual listed strikes; bootstrap CIs; family-wise permutation tests |
| `chain.py`, `chainstudy.py` | Live NSE option-chain fetch and analytics; study of PCR / max pain / OI walls / OI build-up / skew as predictors |
| `report.py`, `cli.py` | `signal` output and the `python -m niftypred` commands |

**Pre-registered rule** (fixed before looking at results): P(up) >= 0.55 gives a bullish debit call spread, P(up) <= 0.45 a bearish debit put spread; otherwise, if implied vol is rich versus the forecast (trailing percentile >= 60%), an iron condor; otherwise no trade. Entry at the close of day t, exit at the close of t+1.

## 3. Results (data to 2026-10-23)

**Direction** (walk-forward, 3,701 out-of-sample sessions, 2011-09 to 2026-10)

- Ensemble accuracy 52.9% versus 53.3% for "always up" (p = 0.70). AUC 0.533, Brier skill +0.002.
- The AUC is detectable (p < 0.001) but economically negligible; the quintile buckets are not monotone. Over the last 3 years the AUC is 0.510 (p = 0.31).
- Gross index long/short on the model's sign, no costs: Sharpe 0.47 versus 0.62 for buy and hold.

**Volatility** is more forecastable than direction: QLIKE 0.424 (HAR) < 0.438 (VIX-only) < 0.469 (raw VIX). Implied vol carries a premium: realised variance averaged only about 75% of what raw VIX implied.

**Options backtest** (real prices, 2019-07 to 2026-10, per lot of 65, Rs 20/order, slippage Rs 0.5/unit/order, all statutory charges)

| | trades | avg net / trade | total net |
|---|---|---|---|
| Any structure traded every day (no model) | 1,803 each | all negative; iron condor -Rs 435 | e.g. -Rs 783,666 |
| Nine model-driven configurations | 234 to 1,185 | eight negative; one long-ATM cell +Rs 40 (234 trades, CI -608 to +712) | family-wise p = 0.337 |
| **Pre-registered combined rule** | 1,089 | **-Rs 290** (95% CI -398 to -189) | **-Rs 315,859** (win rate 36%, PF 0.61) |

Cost sensitivity of the combined rule: gross +Rs 78,741; statutory charges only +Rs 54,401; zero-brokerage with slippage 0.5 -Rs 160,099; base -Rs 315,859; slippage 1.5 -Rs 744,859. There is a small gross edge (about +Rs 72 per trade); costs of roughly Rs 360 per trade are several times larger. Iron condors on the days with the richest implied-versus-forecast vol lose less than on average days (-Rs 375 versus -Rs 435 per trade; p = 0.056 against random days) but still lose.

**Option-chain indicators** (`chain-test`, 1,806 sessions)

- Put-heavy PCR, put-wall distance, 3% put skew and OI build-up have small positive rank correlations with the next day's return (rho +0.05 to +0.08); family-wise circular-shift p = 0.018. Signs are stable across chronological thirds and without 2020. It is a contrarian "fear" signal explaining about 0.5% of variance.
- Adding them to a price + VIX model lifts walk-forward AUC from 0.526 to 0.549 (+0.023, 95% block-bootstrap CI -0.002 to +0.052, which includes zero).
- Traded through the same rule: price + VIX only -Rs 212 per trade; with chain features -Rs 190 per trade. The difference is +Rs 5 per session (CI -79 to +86).
- Verdict: a weak, stable, nominally significant signal that costs of about Rs 300 per trade swamp. This study was run once and is exploratory, not pre-registered.

## 4. Quick start (Windows PowerShell, Python 3.12+)

```powershell
cd nifty-options-predictor
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt

.venv\Scripts\python -m niftypred update-data   # Nifty/VIX history + NSE F&O bhavcopies since 2019-07 (first run downloads ~1,800 files, ~22 MB)
.venv\Scripts\python -m niftypred evaluate      # walk-forward direction + volatility models
.venv\Scripts\python -m niftypred backtest      # structures on real option prices, net of costs
.venv\Scripts\python -m niftypred chain-test    # do PCR / max pain / OI walls / skew predict anything?
.venv\Scripts\python -m niftypred signal        # next-session view + live chain; add --live-bar (about 15:20 IST) or --offline
.venv\Scripts\python -m pytest -q               # offline test suite
```

Useful flags: `evaluate --horizon N --min-train 750 --refresh`; `backtest --horizon N --slippage 0.5 --brokerage 20 --permutations 2000` (run `evaluate` with the same horizon first); `chain-test --permutations 5000`; `update-data --since YYYY-MM-DD --workers 4 --skip-options`.

Outputs land in `data\`: `market.csv`, `bhav\` (one slim file per session), `nifty_options.csv.gz`, `oos_predictions.csv`, `model_skill.json`, `backtest_summary.json`, `backtest_trades.csv.gz`, `equity_curves.png`, plus the saved text of the reference runs (`evaluate_output.txt`, `backtest_output.txt`, `chain_test_output.txt`).

`signal` printed NO TRADE on its last run (2026-10-26 pre-market, data as of 2026-10-23): P(up) 0.521, implied/forecast vol ratio 1.06 (18th percentile). The chain for the 27-Oct expiry showed ATM IV 14.4%, straddle Rs 271.7, PCR(OI) 0.74, max pain 22,700.

## 5. How leakage is prevented

- Features in row t use data up to the close of t only; targets live in a separate frame.
- Direction model: row i is predicted by a model fit on rows 0 .. i-horizon (purged), retrained every 21 rows, first prediction after 750 rows. Volatility model: expanding window, retrained every 21 rows, first forecast after 500 rows.
- Trades use the closing price of the listed contracts on day t and on day t+horizon; strikes are snapped to what was actually listed; expiry is the nearest one strictly after the exit day; sessions with any missing leg are dropped and counted.
- Multiple-testing control: pre-registered rule, family-wise max-statistic permutation tests (shuffled predictions in `backtest`; circular-shifted features in `chain-test`), bootstrap confidence intervals (i.i.d. on trade P&L, so slightly optimistic; block bootstrap for the chain-model comparisons).

## 6. Assumptions and limitations

- End-of-day model only. Prices are NSE bhavcopy closes (a daily reference price, not a live bid/ask); the Rs 0.5/unit/order slippage is a crude stand-in for the spread. `--live-bar` has been exercised only against offline stubs, not live during market hours.
- P&L is expressed per lot at today's lot size (65) for all years so they are comparable. Cost rates (especially the exchange transaction charge) are approximate; the STT schedule is hard-coded by date.
- Every leg is assumed closed with an order, even one worth about zero that you would let lapse, so costs are slightly conservative.
- `signal` assumes the next session is the next weekday (no exchange-holiday calendar). The backtest uses actual trading days.
- The circular-shift test is slightly anti-conservative for extremely persistent features.
- One market, one index, one hold period (1 session) by default; other horizons run but were not studied.

## 7. Verification

- **Tests:** 382 offline tests (`python -m pytest -q`, about 50 s). A session-wide guard blocks all network access, and the end-to-end CLI tests run the whole pipeline on synthetic data in a scratch directory.
- **Mutation check:** 240 hand-written single-line faults were injected into the source, one at a time (flipped inequalities, swapped arguments, off-by-one windows, wrong horizons, dropped filters, wrong cost rates). The suite caught 239. The survivor shifts the default `update-data` start date (`config.BHAV_START`) by one day; it is left unpinned on purpose, since a test could only restate the constant. The throwaway harness is not shipped.
- **Reproducibility:** re-running `evaluate`, `backtest` and `chain-test` on the real data reproduces the saved reference outputs byte for byte (including `oos_predictions.csv` and all 12,621 simulated trades), on the same machine and library versions.

## 8. Where an edge could plausibly come from (untested here)

Intraday and tick data, GIFT Nifty and global overnight cues, FII/DII flows, event calendars (RBI, Budget, expiry-day effects), and cutting execution cost (limit orders, fewer legs). Paper-trade first, and size any live test so that losing all of it is acceptable. Execution plumbing, if you ever want it, already exists (e.g. OpenAlgo, Kite Connect).

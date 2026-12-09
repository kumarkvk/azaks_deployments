import csv
from dataclasses import replace
from datetime import date, datetime, time, timedelta
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import indian_stock_screener as screener


class ScreenerTests(unittest.TestCase):
    def setUp(self):
        self.today = date(2026, 12, 9)
        days = [
            self.today - timedelta(days=offset)
            for offset in range(600, 0, -1)
            if (self.today - timedelta(days=offset)).weekday() < 5
        ][-300:]
        self.bars = [
            screener.PriceBar(day, 100 + index * 0.2, 100 + index * 0.2, 1_000_000)
            for index, day in enumerate(days)
        ]
        self.info = {
            "quoteType": "EQUITY", "currency": "INR", "trailingPE": 20.0,
            "returnOnEquity": 0.18, "longName": "Example", "sector": "Technology",
        }

    def candidate(self):
        return screener.calculate_candidate("EXAMPLE.NS", self.info, self.bars, self.today)

    def test_metrics_use_trading_sessions_and_completed_bars(self):
        intraday = screener.PriceBar(self.today, 1, 1, 1_000_000)
        candidate = screener.calculate_candidate(
            "EXAMPLE.NS", self.info, [*self.bars, intraday], self.today
        )
        self.assertAlmostEqual(
            candidate.return_6m,
            self.bars[-1].adjusted_close / self.bars[-127].adjusted_close - 1,
        )
        self.assertAlmostEqual(
            candidate.return_12m,
            self.bars[-1].adjusted_close / self.bars[-253].adjusted_close - 1,
        )
        self.assertAlmostEqual(
            candidate.trend,
            self.bars[-1].adjusted_close
            / (sum(bar.adjusted_close for bar in self.bars[-200:]) / 200) - 1,
        )
        self.assertEqual(candidate.price_date, self.bars[-1].day.isoformat())
        self.assertEqual(candidate.max_drawdown, 0)

    def test_live_adapter_uses_adjusted_returns_and_raw_closes(self):
        history = Mock()
        history.empty = False
        history.columns = ["Adj Close", "Close", "Volume"]
        history.iterrows.return_value = iter([
            (
                datetime.combine(bar.day, time()),
                {"Adj Close": bar.adjusted_close, "Close": bar.close * 2,
                 "Volume": bar.volume},
            )
            for bar in self.bars
        ])
        with patch("yfinance.Ticker") as ticker:
            ticker.return_value.history.return_value = history
            ticker.return_value.get_info.return_value = self.info
            candidate = screener.fetch_candidate("EXAMPLE.NS", self.today)
        self.assertAlmostEqual(candidate.return_6m, self.candidate().return_6m)
        self.assertEqual(candidate.close_inr, self.bars[-1].close * 2)
        self.assertAlmostEqual(candidate.turnover_inr, self.candidate().turnover_inr * 2)

    def test_invalid_fundamentals_are_not_replaced_with_defaults(self):
        for key, value in (
            ("trailingPE", None), ("trailingPE", -1), ("trailingPE", float("inf")),
            ("returnOnEquity", float("nan")), ("returnOnEquity", 0),
            ("currency", "USD"), ("quoteType", "ETF"),
        ):
            with self.subTest(key=key, value=value), self.assertRaises(screener.DataError):
                screener.calculate_candidate(
                    "EXAMPLE.NS", {**self.info, key: value}, self.bars, self.today
                )

    def test_bad_history_is_rejected(self):
        cases = {
            "insufficient": self.bars[-252:],
            "stale": [replace(bar, day=bar.day - timedelta(days=14)) for bar in self.bars],
            "zero": [*self.bars[:-1], replace(self.bars[-1], adjusted_close=0)],
            "nan": [*self.bars[:-1], replace(self.bars[-1], volume=float("nan"))],
            "duplicate": [*self.bars, self.bars[-1]],
            "illiquid": [replace(bar, volume=1) for bar in self.bars],
            "downtrend": [
                replace(bar, adjusted_close=300 - index * 0.2)
                for index, bar in enumerate(self.bars)
            ],
        }
        for label, bars in cases.items():
            with self.subTest(label=label), self.assertRaises(screener.DataError):
                screener.calculate_candidate("EXAMPLE.NS", self.info, bars, self.today)

    def test_ranking_rewards_better_metrics_and_respects_limit(self):
        good = self.candidate()
        bad = replace(
            good, symbol="WORSE.NS", return_6m=0.01, return_12m=0.01,
            trend=0.01, volatility=0.5, max_drawdown=0.5, roe=0.01, pe=100,
        )
        ranked = screener.rank_candidates([bad, good], 10)
        self.assertEqual([item.stock.symbol for item in ranked], ["EXAMPLE.NS", "WORSE.NS"])
        self.assertEqual([item.score for item in ranked], [100.0, 0.0])
        self.assertEqual(len(screener.rank_candidates([bad, good], 1)), 1)
        self.assertEqual(screener.rank_candidates([], 10), [])

    def test_ties_and_single_candidate_are_neutral(self):
        first = self.candidate()
        second = replace(first, symbol="ANOTHER.NS")
        ranked = screener.rank_candidates([first, second], 10)
        self.assertEqual([item.score for item in ranked], [50, 50])
        self.assertEqual(ranked[0].stock.symbol, "ANOTHER.NS")
        self.assertEqual(screener.rank_candidates([first], 10)[0].score, 50)

    def test_csv_constituents_and_nse_symbol_validation(self):
        self.assertEqual(
            screener.parse_constituents("\ufeffSymbol,Industry\nTCS,IT\nM&M,Auto\nTCS,IT\n"),
            ["TCS.NS", "M&M.NS"],
        )
        self.assertEqual(screener.load_symbols("tcs.NS,TCS,BAJAJ-AUTO", None),
                         ["TCS.NS", "BAJAJ-AUTO.NS"])
        for text in ("name\nTCS\n", "Symbol\n", "Symbol\nTCS.BO\n"):
            with self.subTest(text=text), self.assertRaises(screener.DataError):
                screener.parse_constituents(text)

    def test_csv_contains_metrics_and_escapes_upstream_formulas(self):
        candidate = replace(self.candidate(), company="=1+1")
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "shortlist.csv"
            screener.write_csv(path, screener.rank_candidates([candidate], 10), "test-time")
            with path.open(encoding="utf-8", newline="") as handle:
                row = next(csv.DictReader(handle))
        self.assertEqual(row["company"], "'=1+1")
        self.assertEqual(row["symbol"], "EXAMPLE.NS")
        self.assertEqual(row["retrieved_at_utc"], "test-time")
        self.assertEqual(row["price_date"], candidate.price_date)
        self.assertAlmostEqual(float(row["return_6m"]), candidate.return_6m)

    def test_cli_partial_failure_and_csv_output(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "shortlist.csv"
            with (
                patch.object(screener, "fetch_candidate",
                             side_effect=[screener.DataError("Missing data"), self.candidate()]),
                patch("sys.stdout", new_callable=io.StringIO) as stdout,
                patch("sys.stderr", new_callable=io.StringIO) as stderr,
            ):
                status = screener.main([
                    "--symbols", "MISSING,EXAMPLE", "--output", str(path),
                ])
            self.assertTrue(path.is_file())
        self.assertEqual(status, 0)
        self.assertIn("eligible 1; skipped 1", stdout.getvalue())
        self.assertIn("Skipped MISSING.NS: Missing data", stderr.getvalue())
        self.assertIn("not filling", stderr.getvalue())

    def test_cli_no_candidates_fails_without_creating_output(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "shortlist.csv"
            with (
                patch.object(screener, "fetch_candidate",
                             side_effect=screener.DataError("Fails trend")),
                patch("sys.stdout", new_callable=io.StringIO),
                patch("sys.stderr", new_callable=io.StringIO),
            ):
                status = screener.main(["--symbols", "TCS", "--output", str(path)])
            self.assertFalse(path.exists())
        self.assertEqual(status, 1)


if __name__ == "__main__":
    unittest.main()

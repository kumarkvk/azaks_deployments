"""Tests for the `signal` report: formatting helpers, the priced-structure printout and the run_signal flow.

Everything is offline. The market, the clock, the model fits and the NSE endpoints are stubbed, and the
track-record files point at an empty temporary directory.
"""
from __future__ import annotations

import argparse
import json
import re
import types
from datetime import date, datetime, time

import numpy as np
import pandas as pd
import pytest

from niftypred import chain as C
from niftypred import config
from niftypred import data as D
from niftypred import features as F
from niftypred import models as M
from niftypred import report as R
from niftypred.costs import CostModel
from niftypred.strategy import DIRECTIONAL, Decision, decide, target_strikes
from helpers import RATE, bs76, random_market

LOT = config.LOT_SIZE
SIGNAL_DAY = date(2026, 10, 23)  # a Friday: the last completed session
EXIT_DAY = date(2026, 10, 26)  # the next weekday
EXPIRY = date(2026, 10, 27)
ASOF = datetime(2026, 10, 23, 15, 29, 58)
SPOT = 22_500.0
STRIKES = np.arange(21_500.0, 23_501.0, 50.0)
NAN = float("nan")

CASES = [
    ("long_atm", +1), ("long_atm", -1), ("debit_spread", +1), ("debit_spread", -1),
    ("credit_spread", +1), ("credit_spread", -1), ("iron_condor", 0),
]


def money(value: float) -> str:
    return "unlimited" if not np.isfinite(value) else f"Rs {value:,.0f}"


# --------------------------------------------------------------------------- synthetic NSE chain and endpoints


def _leg(price, half, oi, volume):
    return {"lastPrice": price, "buyPrice1": price - half, "sellPrice1": price + half,
            "openInterest": oi, "changeinOpenInterest": 0, "totalTradedVolume": volume}


def nse_rows(*, spot=SPOT, expiry=EXPIRY, asof=ASOF, vol=0.15, strikes=STRIKES, half=0.05,
             call_oi=100.0, put_oi=150.0, oi_at=None):
    """NSE-format chain rows priced off Black-76 at a flat vol; `oi_at` maps (type, strike) to open interest."""
    t = (datetime.combine(expiry, time(15, 30)) - asof).total_seconds() / (365 * 86400)
    fwd = spot * np.exp(RATE * t)
    calls, puts = bs76(fwd, strikes, t, vol, True), bs76(fwd, strikes, t, vol, False)
    oi_at = oi_at or {}
    return [
        {
            "strikePrice": float(k),
            "CE": _leg(float(c), half, oi_at.get(("CE", float(k)), call_oi), 10.0),
            "PE": _leg(float(p), half, oi_at.get(("PE", float(k)), put_oi), 20.0),
        }
        for k, c, p in zip(strikes, calls, puts)
    ]


def make_chain(**kw):
    rows = nse_rows(**kw)
    return C.Chain(expiry=kw.get("expiry", EXPIRY), spot=kw.get("spot", SPOT), asof=kw.get("asof", ASOF),
                   quotes=C._quotes(rows))


def snapshot(**kw):
    """The /api/option-chain-v3 payload for the same chain."""
    asof = kw.get("asof", ASOF)
    return {"records": {"data": nse_rows(**kw), "underlyingValue": kw.get("spot", SPOT),
                        "timestamp": f"{asof:%d-%b-%Y %H:%M:%S}"}}


def chain_for(asof=ASOF, **kw):
    """Serves the chain of whichever expiry is requested, priced as of `asof`."""
    def serve(params):
        return snapshot(expiry=datetime.strptime(params["expiry"], "%d-%b-%Y").date(), asof=asof, **kw)
    return serve


def indices(stamp, *, open_=19_950.0, high=20_100.0, low=19_900.0, last=20_000.0, vix=15.2, drop=None):
    rows = [
        {"index": "NIFTY 50", "open": open_, "high": high, "low": low, "last": last},
        {"index": "INDIA VIX", "open": 15.0, "high": 15.6, "low": 14.8, "last": vix},
        {"index": "NIFTY BANK", "open": 1.0, "high": 1.0, "low": 1.0, "last": 1.0},
    ]
    return {"data": [r for r in rows if r["index"] != drop], "timestamp": stamp}


def expiries(*texts):
    return {"expiryDates": list(texts)}


class FakeNSE:
    """Serves canned NSE JSON by path. A callable payload receives the query params; an Exception is raised."""

    def __init__(self, payloads):
        self.payloads, self.calls = payloads, []

    def get_json(self, path, params=None):
        self.calls.append((path, params))
        payload = self.payloads[path]
        if callable(payload):
            payload = payload(params)
        if isinstance(payload, Exception):
            raise payload
        return payload


class Untouchable:
    def get_json(self, *args, **kwargs):
        raise AssertionError("the session must not be used")


def mid(chain, typ, strike):
    q = chain.quotes
    return float(q[(q["type"] == typ) & (q["strike"] == strike)]["mid"].iloc[0])


# --------------------------------------------------------------------------- independent restatements


LEG_LINE = re.compile(r"^\s+(BUY|SELL)\s+([\d,]+) (CE|PE)\s+bid\s+(-?\d+\.\d+)\s+ask\s+(-?\d+\.\d+)\s+mid\s+(-?\d+\.\d+)$", re.M)


def printed_legs(text):
    """[(side, type, strike, bid, ask, mid)] for every BUY/SELL line in a printed structure."""
    return [
        (1 if side == "BUY" else -1, typ, float(strike.replace(",", "")), float(bid), float(ask), float(m))
        for side, strike, typ, bid, ask, m in LEG_LINE.findall(text)
    ]


def brute_force_payoff(chain, legs):
    """(net premium per unit, max profit, max loss, breakevens) at expiry, from a price grid (no strategy code)."""
    s = np.arange(0.0, 90_000.0, 0.5)
    pnl, premium = np.zeros_like(s), 0.0
    for side, typ, strike, *_ in legs:
        price = mid(chain, typ, strike)
        intrinsic = np.maximum(s - strike, 0.0) if typ == "CE" else np.maximum(strike - s, 0.0)
        pnl += side * (intrinsic - price)
        premium -= side * price
    flips = np.flatnonzero(pnl[:-1] * pnl[1:] < 0)
    breakevens = [s[i] + 0.5 * pnl[i] / (pnl[i] - pnl[i + 1]) for i in flips]
    max_profit = float("inf") if pnl[-1] - pnl[-2] > 1e-6 else float(pnl.max())
    return premium, max_profit, float(-pnl.min()), breakevens


def expected_costs(chain, legs, brokerage, slippage, entry_day, exit_day):
    """(brokerage+GST, STT/exchange/other, slippage) of opening every leg on entry_day and closing it on exit_day."""
    cm = CostModel()
    fees = other = slip = 0.0
    for side, typ, strike, *_ in legs:
        turnover = mid(chain, typ, strike) * LOT
        for order_side, day in ((side, entry_day), (-side, exit_day)):
            exch, sebi = cm.exchange_txn_rate * turnover, cm.sebi_rate * turnover
            fees += brokerage + cm.gst_rate * (brokerage + exch + sebi)
            other += exch + sebi + (cm.stt_rate(day) * turnover if order_side < 0 else cm.stamp_rate * turnover)
            slip += slippage * LOT
    return fees, other, slip


def show_structure(capsys, structure, bias, *, chain=None, analysis=None, daily_sigma=0.01, brokerage=20.0,
                   slippage=0.5, asof=SIGNAL_DAY, exit_day=EXIT_DAY):
    chain = chain if chain is not None else make_chain()
    analysis = analysis if analysis is not None else C.analyse(chain)
    args = argparse.Namespace(brokerage=brokerage, slippage=slippage)
    R._print_structure(Decision("TRADE", bias, structure, "test"), chain, analysis, daily_sigma, args, asof, exit_day)
    return capsys.readouterr().out, chain


# --------------------------------------------------------------------------- small helpers


def test_rs_formats_whole_rupees_and_flags_unbounded_amounts():
    assert R._rs(1_234_567.4) == "Rs 1,234,567"
    assert R._rs(-1_500.0) == "Rs -1,500"
    assert R._rs(float("inf")) == "unlimited"


@pytest.mark.parametrize(
    "day, expected",
    [
        (date(2026, 10, 21), date(2026, 10, 22)),  # Wed -> Thu
        (date(2026, 10, 23), date(2026, 10, 26)),  # Fri -> Mon
        (date(2026, 10, 24), date(2026, 10, 26)),  # Sat -> Mon
        (date(2026, 10, 25), date(2026, 10, 26)),  # Sun -> Mon
        (date(2026, 12, 31), date(2027, 1, 1)),  # across the year end
    ],
)
def test_next_weekday_skips_the_weekend(day, expected):
    assert R._next_weekday(day) == expected
    assert expected.weekday() < 5


def test_every_structure_the_strategy_can_name_has_a_label():
    assert set(R.LABELS) == {(s, b) for s in DIRECTIONAL for b in (+1, -1)} | {("iron_condor", 0)}


@pytest.mark.parametrize("p, edge", [(0.9, NAN), (0.1, NAN), (0.5, 0.9)])
def test_every_decision_the_rule_emits_can_be_labelled(p, edge):
    d = decide(p, edge)
    assert d.action == "TRADE" and (d.structure, d.bias) in R.LABELS


@pytest.mark.parametrize("key", sorted(R.LABELS), ids=[R.LABELS[k] for k in sorted(R.LABELS)])
def test_labels_describe_the_legs_the_strategy_builds(key):
    structure, bias = key
    label = R.LABELS[key]
    legs = target_strikes(structure, bias, SPOT, 225.0)
    kinds = {typ for typ, _, _ in legs}
    if kinds == {"CE"}:
        assert "call" in label and "put" not in label
    elif kinds == {"PE"}:
        assert "put" in label and "call" not in label
    else:
        assert label.startswith("iron condor")
    assert ("bull" not in label) or bias == +1
    assert ("bear" not in label) or bias == -1
    # a vertical is a debit when the leg nearer the money is the one bought; a higher score = richer option
    score = lambda typ, k: -k if typ == "CE" else k
    for typ in kinds:
        pair = [(side, score(t, k)) for t, side, k in legs if t == typ]
        if len(pair) == 2:
            paid = sum(side * rich for side, rich in pair)
            assert ("(debit)" in label) == (paid > 0)
            assert ("(credit)" in label) == (paid < 0)


# --------------------------------------------------------------------------- the optional live bar


def test_no_live_bar_requested_means_no_session_use_and_no_output(market, capsys):
    out, bar = R._with_live_bar(market, Untouchable(), wanted=False)
    assert out is market and bar is None
    assert capsys.readouterr().out == ""


def test_a_live_bar_without_a_session_warns_and_keeps_the_market(market, capsys):
    out, bar = R._with_live_bar(market, None, wanted=True)
    assert out is market and bar is None
    assert capsys.readouterr().out == "[warn] --live-bar needs network access; ignored with --offline\n"


def test_a_failing_dashboard_falls_back_to_the_last_completed_bar(market, capsys):
    out, bar = R._with_live_bar(market, FakeNSE({"/api/allIndices": ConnectionError("dashboard down")}), wanted=True)
    assert out is market and bar is None
    assert capsys.readouterr().out == "[warn] live bar unavailable (dashboard down); using the last completed bar\n"


def test_an_incomplete_dashboard_is_ignored_quietly(market, capsys):
    nse = FakeNSE({"/api/allIndices": indices("26-Oct-2026 15:20:00", drop="INDIA VIX")})
    out, bar = R._with_live_bar(market, nse, wanted=True)
    assert out is market and bar is None
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize("days_back", [0, 3], ids=["same-day-as-the-last-bar", "older-than-the-last-bar"])
def test_a_bar_that_is_not_newer_than_the_market_is_ignored(market, capsys, days_back):
    day = market.index[-1] - pd.offsets.BDay(days_back)
    out, bar = R._with_live_bar(market, FakeNSE({"/api/allIndices": indices(f"{day:%d-%b-%Y} 15:20:00")}), wanted=True)
    assert out is market and bar is None
    assert capsys.readouterr().out == ""


def test_a_newer_provisional_bar_is_appended_without_touching_the_original(market):
    day = market.index[-1] + pd.offsets.BDay(1)
    nse = FakeNSE({"/api/allIndices": indices(f"{day:%d-%b-%Y} 15:20:00")})
    before = market.copy()
    out, bar = R._with_live_bar(market, nse, wanted=True)
    pd.testing.assert_frame_equal(market, before)
    pd.testing.assert_frame_equal(out.iloc[:-1], before, check_freq=False)
    assert len(out) == len(market) + 1 and out.index[-1] == day
    assert out.iloc[-1].to_dict() == {"open": 19_950.0, "high": 20_100.0, "low": 19_900.0, "close": 20_000.0, "vix": 15.2}
    assert bar["close"] == 20_000.0 and bar["stamp"] == datetime(day.year, day.month, day.day, 15, 20)


# --------------------------------------------------------------------------- track record

SKILL = {
    "oos_start": "2011-09-01", "oos_end": "2026-10-23",
    "ensemble": {"accuracy": 0.5291, "baseline_accuracy": 0.5329, "auc": 0.5334},
    "last_3y": {"accuracy": 0.5102, "auc": 0.5099},
}
BACKTEST = {
    "window": ["2019-07-01", "2026-10-23"], "brokerage_per_order": 20.0, "slippage_per_unit": 0.5,
    "combined_rule": {"trades": 1089, "avg_net": -290.4, "total_net": -315859.2, "profit_factor": 0.6123},
    "family_p_value": 0.337,
}
SKILL_LINE = ("Track record, walk-forward 2011-09-01 -> 2026-10-23: accuracy 52.9% (always-up 53.3%), AUC 0.533; "
              "last 3y accuracy 51.0%, AUC 0.510")
BACKTEST_LINE = ("Backtest of this exact rule on real NSE prices 2019-07-01 -> 2026-10-23, net of costs (Rs 20/order, "
                 "slippage 0.5/unit): 1089 trades, avg Rs -290/lot, total Rs -315,859, profit factor 0.61; "
                 "family-wise p-value for model skill 0.34")
NO_SKILL_LINE = "Track record: run `evaluate` to measure how well the model has actually done."
NO_BACKTEST_LINE = "Backtest: run `backtest` to see how this rule fared on real option prices."


@pytest.fixture
def records(monkeypatch, tmp_path):
    """Point the saved-results files at an empty temporary directory."""
    monkeypatch.setattr(config, "SKILL_JSON", tmp_path / "model_skill.json")
    monkeypatch.setattr(config, "BACKTEST_JSON", tmp_path / "backtest_summary.json")
    return tmp_path


@pytest.mark.parametrize(
    "have_skill, have_backtest, expected",
    [
        (True, True, [SKILL_LINE, BACKTEST_LINE]),
        (True, False, [SKILL_LINE, NO_BACKTEST_LINE]),
        (False, True, [NO_SKILL_LINE, BACKTEST_LINE]),
        (False, False, [NO_SKILL_LINE, NO_BACKTEST_LINE]),
    ],
)
def test_track_record_reports_whichever_saved_results_exist(records, capsys, have_skill, have_backtest, expected):
    if have_skill:
        config.SKILL_JSON.write_text(json.dumps(SKILL))
    if have_backtest:
        config.BACKTEST_JSON.write_text(json.dumps(BACKTEST))
    R._print_track_record()
    assert capsys.readouterr().out.splitlines() == expected


# --------------------------------------------------------------------------- option-chain context

CONTEXT = re.compile(
    r"Option-chain context for the (\S+) expiry \(([\d.]+) days at the (\S+ \S+) snapshot\):\n"
    r"  forward ([\d,.]+) \| ATM ([\d,]+) IV ([\d.]+)% \| ATM straddle Rs ([\d,.]+) \(([\d.]+)%\) \| "
    r"3% skew \(put IV - call IV\) ([+-][\d.]+)%\n"
    r"  PCR\(OI\) ([\d.]+) \| PCR\(volume\) ([\d.]+) \| max pain ([\d,]+) \| call OI walls (.*) \| put OI walls (.*)\n"
)


def num(text):
    return float(text.replace(",", ""))


def test_context_block_reports_the_analysed_chain(capsys):
    oi_at = {
        ("CE", 23_000.0): 5_000.0, ("CE", 23_250.0): 4_000.0, ("CE", 22_800.0): 3_000.0, ("CE", 22_000.0): 9_999.0,
        ("PE", 22_000.0): 5_000.0, ("PE", 21_750.0): 4_000.0, ("PE", 22_200.0): 3_000.0, ("PE", 23_000.0): 9_999.0,
    }
    rows = nse_rows(oi_at=oi_at)
    R._print_context(C.analyse(C.Chain(EXPIRY, SPOT, ASOF, C._quotes(rows))))
    found = CONTEXT.search(capsys.readouterr().out)
    assert found, "the context block no longer matches the expected layout"
    expiry, days, stamp, fwd, atm, iv, straddle, straddle_pct, skew, pcr_oi, pcr_vol, pain, calls, puts = found.groups()

    t = (datetime.combine(EXPIRY, time(15, 30)) - ASOF).total_seconds() / (365 * 86400)
    forward = SPOT * np.exp(RATE * t)
    expected_straddle = float(bs76(forward, 22_500.0, t, 0.15, True) + bs76(forward, 22_500.0, t, 0.15, False))
    call_oi = np.array([r["CE"]["openInterest"] for r in rows])
    put_oi = np.array([r["PE"]["openInterest"] for r in rows])
    strikes = np.array([r["strikePrice"] for r in rows])
    pain_by_settle = [(call_oi * np.maximum(s - strikes, 0) + put_oi * np.maximum(strikes - s, 0)).sum() for s in strikes]

    assert (expiry, stamp) == ("27-Oct-2026", "23-Oct 15:29")
    assert float(days) == pytest.approx(t * 365, abs=0.05)
    assert num(fwd) == pytest.approx(forward, abs=0.1)
    assert num(atm) == 22_500
    assert float(iv) == pytest.approx(15.0, abs=0.05)
    assert num(straddle) == pytest.approx(expected_straddle, abs=0.1)
    assert float(straddle_pct) == pytest.approx(100 * expected_straddle / forward, abs=0.01)
    assert abs(float(skew)) < 0.05  # a flat-vol chain has no skew
    assert float(pcr_oi) == pytest.approx(put_oi.sum() / call_oi.sum(), abs=0.005)
    assert float(pcr_vol) == pytest.approx(2.0)
    assert num(pain) == strikes[int(np.argmin(pain_by_settle))]
    assert calls == "23,000, 23,250, 22,800"  # the 22,000 call is below spot and is not a resistance wall
    assert puts == "22,000, 21,750, 22,200"  # the 23,000 put is above spot and is not a support wall


def test_context_block_says_n_a_when_there_are_no_oi_walls(capsys):
    a = C.analyse(make_chain())
    R._print_context({**a, "call_walls": [], "put_walls": []})
    assert "call OI walls n/a | put OI walls n/a" in capsys.readouterr().out


# --------------------------------------------------------------------------- the priced structure


@pytest.mark.parametrize("structure, bias", CASES, ids=[R.LABELS[c] for c in CASES])
def test_structure_block_matches_an_independent_payoff_calculation(capsys, structure, bias):
    out, chain = show_structure(capsys, structure, bias)
    legs = printed_legs(out)
    label = R.LABELS[(structure, bias)]

    assert [(side, typ) for side, typ, *_ in legs] == [(side, typ) for typ, side, _ in target_strikes(structure, bias, SPOT, 225.0)]
    for _, typ, strike, bid, ask, price in legs:
        quote = chain.quotes.set_index(["type", "strike"]).loc[(typ, strike)]
        assert (bid, ask, price) == pytest.approx((quote["bid"], quote["ask"], quote["mid"]), abs=0.005)

    premium, max_profit, max_loss, breakevens = brute_force_payoff(chain, legs)
    assert ("(debit)" not in label) or premium < 0
    assert ("(credit)" not in label) or premium > 0
    assert f"Structure: {label}, expiry 27-Oct-2026, 1 lot = 65 units" in out
    assert (
        f"net {'credit' if premium >= 0 else 'debit'} {money(abs(premium) * LOT)} per lot | max loss {money(max_loss * LOT)} "
        f"| max profit {money(max_profit * LOT)} | breakevens at expiry {', '.join(f'{round(b, 2):,.0f}' for b in breakevens)}"
    ) in out


def test_a_long_call_has_unlimited_profit_and_a_long_put_does_not(capsys):
    out, _ = show_structure(capsys, "long_atm", +1)
    assert "max profit unlimited" in out
    out, _ = show_structure(capsys, "long_atm", -1)
    assert "max profit Rs" in out and "unlimited" not in out


@pytest.mark.parametrize(
    "structure, bias, brokerage, slippage, entry_day, exit_day",
    [
        pytest.param("debit_spread", +1, 20.0, 0.5, SIGNAL_DAY, EXIT_DAY, id="call-spread-defaults"),
        pytest.param("debit_spread", -1, 35.0, 1.5, SIGNAL_DAY, EXIT_DAY, id="put-spread-pricey-broker"),
        pytest.param("debit_spread", +1, 0.0, 0.0, SIGNAL_DAY, EXIT_DAY, id="frictionless"),
        pytest.param("iron_condor", 0, 20.0, 0.5, SIGNAL_DAY, EXIT_DAY, id="condor-eight-orders"),
        pytest.param("long_atm", +1, 20.0, 0.5, SIGNAL_DAY, EXIT_DAY, id="single-leg-two-orders"),
        pytest.param("debit_spread", +1, 20.0, 0.5, date(2026, 3, 31), date(2026, 4, 1), id="stt-rate-changes-overnight"),
    ],
)
def test_round_trip_cost_line_follows_the_charge_schedule(capsys, structure, bias, brokerage, slippage, entry_day, exit_day):
    out, chain = show_structure(capsys, structure, bias, brokerage=brokerage, slippage=slippage, asof=entry_day, exit_day=exit_day)
    legs = printed_legs(out)
    fees, other, slip = expected_costs(chain, legs, brokerage, slippage, entry_day, exit_day)
    _, _, max_loss, _ = brute_force_payoff(chain, legs)
    total = fees + other + slip
    assert slip == pytest.approx(slippage * LOT * 2 * len(legs))  # two orders per leg
    assert (
        f"round-trip cost even if prices do not move: {money(total)} (brokerage+GST {money(fees)}, "
        f"STT/exchange/other {money(other)}, slippage {money(slip)}) = {total / (max_loss * LOT):.0%} of max loss"
    ) in out


def test_the_stt_scenario_really_distinguishes_entry_from_exit_dates():
    cm = CostModel()
    assert cm.stt_rate(date(2026, 3, 31)) != cm.stt_rate(date(2026, 4, 1))


def test_a_chain_without_a_clean_structure_says_to_stand_aside(capsys):
    thin = make_chain(strikes=np.array([22_500.0]))
    out, _ = show_structure(capsys, "debit_spread", +1, chain=thin, analysis={"forward": 22_516.0})
    assert out == "The live chain does not offer a clean version of this structure; stand aside.\n"


# --------------------------------------------------------------------------- run_signal: offline


def signal_args(**kw):
    base = dict(offline=True, refresh=False, live_bar=False, slippage=0.5, brokerage=20.0)
    return argparse.Namespace(**{**base, **kw})


def run(capsys, **kw):
    R.run_signal(signal_args(**kw))
    return capsys.readouterr().out


@pytest.fixture
def env(monkeypatch, records):
    """A synthetic market ending on SIGNAL_DAY, a Saturday-noon clock, empty result files and a forbidden network."""
    m = random_market()
    m.index = pd.bdate_range(end=pd.Timestamp(SIGNAL_DAY), periods=len(m))
    seen = types.SimpleNamespace(market=m, refresh=[])

    def load_market(refresh=False, **_):
        seen.refresh.append(refresh)
        return seen.market

    def forbidden(*args, **kwargs):
        raise AssertionError("the network was touched")

    monkeypatch.setattr(D, "load_market", load_market)
    monkeypatch.setattr(D, "now_ist", lambda: datetime(2026, 10, 24, 12, 0, tzinfo=D.IST))
    monkeypatch.setattr(D, "NSESession", forbidden)
    return seen


def force_models(monkeypatch, p=0.5, sigma=0.01, edge=NAN):
    """Pin the model outputs so every branch of the decision rule is reachable."""
    monkeypatch.setattr(M, "fit_latest", lambda X, y, factories=None: {"ensemble": p, "logit": p - 0.01, "gbm": p + 0.01})
    monkeypatch.setattr(
        M, "fit_vol_latest",
        lambda m: {"var": sigma**2, "daily_sigma": sigma, "annualised_vol": sigma * np.sqrt(M.TRADING_DAYS)},
    )
    monkeypatch.setattr(M, "live_edge_pct", lambda ratio, past, window=M.TRADING_DAYS: edge)


def test_offline_signal_runs_the_real_models_end_to_end(env, capsys):
    out = run(capsys)
    m = env.market
    spot, vix = m["close"].iloc[-1], m["vix"].iloc[-1]
    up_rate = F.prepare_dataset(m, 1)[1]["up"].dropna().mean()
    banner = "=" * 79
    assert out.startswith(f"{banner}\nNIFTY OPTIONS SIGNAL\n{R.DISCLAIMER}\n{banner}\n")
    assert out.rstrip().endswith(R.DISCLAIMER) and out.count(R.DISCLAIMER) == 2
    assert f"Data as of 2026-10-23 (final daily bar): Nifty {spot:,.2f}, India VIX {vix:.2f}" in out
    assert f"Question answered: will the close of about 2026-10-26 be above {spot:,.2f}? (one-session hold, as in the backtest)" in out
    assert re.search(rf"^Direction  P\(up\) = 0\.\d{{3}} \(logit 0\.\d{{3}}, gbm 0\.\d{{3}}\); long-run up-rate {up_rate:.1%}$", out, re.M)
    assert re.search(r"^Volatility forecast one-session sigma \d\.\d\d% \(annualised \d+\.\d%\) vs India VIX ", out, re.M)
    assert re.search(r"^DECISION: (TRADE|NO TRADE) - ", out, re.M)
    assert NO_SKILL_LINE in out and NO_BACKTEST_LINE in out
    assert "[warn]" not in out and "[hint]" not in out and "Structure:" not in out
    assert env.refresh == [False]


def test_the_refresh_flag_reaches_the_market_loader(env, monkeypatch, capsys):
    force_models(monkeypatch)
    run(capsys, refresh=True)
    assert env.refresh == [True]


def test_the_percentile_history_is_the_past_ratios_without_the_newest_bar(env, monkeypatch, capsys):
    force_models(monkeypatch)
    seen = {}
    monkeypatch.setattr(M, "live_edge_pct", lambda ratio, past, window=M.TRADING_DAYS: seen.update(past=past) or 0.5)
    run(capsys)
    full = M.vol_edge(env.market["vix"], M.walk_forward_vol(env.market)["var_har"])["implied_over_forecast"]
    pd.testing.assert_series_equal(seen["past"], full.iloc[:-1])  # today is ranked against the past, not itself


def test_saved_results_appear_in_the_signal_output(env, monkeypatch, capsys):
    force_models(monkeypatch)
    config.SKILL_JSON.write_text(json.dumps(SKILL))
    config.BACKTEST_JSON.write_text(json.dumps(BACKTEST))
    out = run(capsys)
    assert SKILL_LINE in out and BACKTEST_LINE in out
    assert out.index("Volatility forecast") < out.index(SKILL_LINE) < out.index(BACKTEST_LINE) < out.index("DECISION:")


def k(x):
    """The nearest 50-point strike, formatted as the report prints it."""
    return f"{round(x / 50) * 50:,.0f}"


@pytest.mark.parametrize(
    "p, edge, decision, legs",
    [
        pytest.param(0.90, NAN, "TRADE - P(up)=0.900 >= 0.55",
                     lambda s, mv: f"BUY {k(s)} CE, SELL {k(s + mv)} CE", id="confident-up"),
        pytest.param(0.10, NAN, "TRADE - P(up)=0.100 <= 0.45",
                     lambda s, mv: f"BUY {k(s)} PE, SELL {k(s - mv)} PE", id="confident-down"),
        pytest.param(0.50, 0.90, "TRADE - no directional view (P(up)=0.500) but implied/forecast vol is in its top 40% range",
                     lambda s, mv: f"SELL {k(s + 0.75 * mv)} CE, BUY {k(s + 1.5 * mv)} CE, SELL {k(s - 0.75 * mv)} PE, BUY {k(s - 1.5 * mv)} PE",
                     id="rich-vol-condor"),
        pytest.param(0.50, 0.10, "NO TRADE - P(up)=0.500 inside (0.45, 0.55) and vol not rich", None, id="cheap-vol"),
        pytest.param(0.50, NAN, "NO TRADE - P(up)=0.500 inside (0.45, 0.55) and vol not rich", None, id="no-vol-history"),
    ],
)
def test_offline_decision_branches_and_unpriced_legs(env, monkeypatch, capsys, p, edge, decision, legs):
    force_models(monkeypatch, p=p, sigma=0.01, edge=edge)
    out = run(capsys)
    spot, vix = env.market["close"].iloc[-1], env.market["vix"].iloc[-1]
    ratio = vix / 100 / (0.01 * np.sqrt(252))
    assert f"\nDECISION: {decision}\n" in out
    assert f"Direction  P(up) = {p:.3f} (logit {p - 0.01:.3f}, gbm {p + 0.01:.3f});" in out
    rank = f", percentile rank {edge:.0%} over the past year" if np.isfinite(edge) else ""
    assert f"Volatility forecast one-session sigma 1.00% (annualised 15.9%) vs India VIX {vix:.2f} -> implied/forecast {ratio:.2f}{rank}\n" in out
    if legs is None:
        assert "Ideal legs" not in out
    else:
        assert f"Ideal legs (unpriced, not snapped to listed strikes): {legs(spot, 0.01 * spot)}\n" in out
    assert "Structure:" not in out and "Option-chain context" not in out


def test_live_bar_is_ignored_offline_with_a_warning(env, monkeypatch, capsys):
    force_models(monkeypatch)
    out = run(capsys, live_bar=True)
    assert "[warn] --live-bar needs network access; ignored with --offline" in out
    assert "(final daily bar)" in out and "PROVISIONAL" not in out


def test_a_market_whose_newest_bar_lacks_features_is_refused(env, monkeypatch, capsys):
    force_models(monkeypatch)
    broken = env.market.copy()
    broken.iloc[-1, broken.columns.get_loc("vix")] = np.nan
    env.market = broken
    with pytest.raises(SystemExit, match="too little history"):
        R.run_signal(signal_args())


def test_a_market_too_short_for_any_features_is_refused_not_crashed(env, monkeypatch):
    force_models(monkeypatch)
    short = random_market(150)
    short.index = pd.bdate_range(end=pd.Timestamp(SIGNAL_DAY), periods=len(short))
    env.market = short
    with pytest.raises(SystemExit, match="too little history"):
        R.run_signal(signal_args())


def test_the_still_forming_bar_is_dropped_during_market_hours(env, monkeypatch, capsys):
    force_models(monkeypatch)
    forming = env.market.copy()
    forming.loc[pd.Timestamp("2026-10-26")] = forming.iloc[-1]  # today's partial bar, written by the data vendor
    env.market = forming
    monkeypatch.setattr(D, "now_ist", lambda: datetime(2026, 10, 26, 11, 0, tzinfo=D.IST))
    out = run(capsys)
    assert "Data as of 2026-10-23 (final daily bar)" in out
    assert "Question answered: will the close of about 2026-10-26" in out


# --------------------------------------------------------------------------- run_signal: online


def serve(monkeypatch, payloads):
    nse = FakeNSE(payloads)
    monkeypatch.setattr(D, "NSESession", lambda: nse)
    return nse


STANDARD_EXPIRIES = expiries("03-Nov-2026", "26-Oct-2026", "27-Oct-2026", "20-Oct-2026")  # deliberately unsorted


def standard_feed(**kw):
    return {"/api/option-chain-contract-info": STANDARD_EXPIRIES, "/api/option-chain-v3": chain_for(**kw)}


def test_online_trade_prices_the_structure_from_the_live_chain(env, monkeypatch, capsys):
    force_models(monkeypatch, p=0.9)
    nse = serve(monkeypatch, standard_feed())
    out = run(capsys, offline=False)
    # the nearest expiry strictly after the exit day: 26-Oct is the exit day itself and is skipped
    assert nse.calls == [
        ("/api/option-chain-contract-info", {"symbol": "NIFTY"}),
        ("/api/option-chain-v3", {"type": "Indices", "symbol": "NIFTY", "expiry": "27-Oct-2026"}),
    ]
    assert "Structure: bull call spread (debit), expiry 27-Oct-2026, 1 lot = 65 units" in out
    assert [(side, typ) for side, typ, *_ in printed_legs(out)] == [(+1, "CE"), (-1, "CE")]
    assert "Ideal legs" not in out and "[warn]" not in out and "[hint]" not in out
    assert out.index("DECISION:") < out.index("Structure:") < out.index("Option-chain context") < out.rindex(R.DISCLAIMER)
    assert out.rstrip().endswith(R.DISCLAIMER) and out.count(R.DISCLAIMER) == 2


def test_online_iron_condor_has_two_bought_and_two_sold_wings(env, monkeypatch, capsys):
    force_models(monkeypatch, p=0.5, edge=0.9)
    serve(monkeypatch, standard_feed())
    out = run(capsys, offline=False)
    legs = printed_legs(out)
    assert "Structure: iron condor (credit)" in out and "net credit Rs" in out
    assert sorted((side, typ) for side, typ, *_ in legs) == [(-1, "CE"), (-1, "PE"), (1, "CE"), (1, "PE")]


def test_online_no_trade_still_prints_the_chain_context(env, monkeypatch, capsys):
    force_models(monkeypatch, p=0.5, edge=0.1)
    serve(monkeypatch, standard_feed())
    out = run(capsys, offline=False)
    assert "DECISION: NO TRADE" in out and "Structure:" not in out and "Ideal legs" not in out
    assert "Option-chain context for the 27-Oct-2026 expiry (4.0 days at the 23-Oct 15:29 snapshot)" in out


def test_trading_cost_options_reach_the_online_structure_block(env, monkeypatch, capsys):
    force_models(monkeypatch, p=0.9)
    serve(monkeypatch, standard_feed())
    out = run(capsys, offline=False, slippage=1.0, brokerage=0.0)
    fees, other, slip = expected_costs(make_chain(), printed_legs(out), 0.0, 1.0, SIGNAL_DAY, EXIT_DAY)
    assert slip == 260.0  # a two-leg spread is four orders: Rs 1.0 x 65 units x 4
    assert f"(brokerage+GST {money(fees)}, STT/exchange/other {money(other)}, slippage {money(slip)})" in out


def test_an_unreachable_nse_falls_back_to_unpriced_legs(env, monkeypatch, capsys):
    force_models(monkeypatch, p=0.9)
    serve(monkeypatch, {"/api/option-chain-contract-info": ConnectionError("boom")})
    out = run(capsys, offline=False)
    assert "[warn] live option chain unavailable (ConnectionError: boom)" in out
    assert "Ideal legs (unpriced, not snapped to listed strikes): BUY" in out
    assert "Structure:" not in out and "Option-chain context" not in out


def test_no_expiry_after_the_exit_session_is_reported(env, monkeypatch, capsys):
    force_models(monkeypatch, p=0.9)
    serve(monkeypatch, {"/api/option-chain-contract-info": expiries("20-Oct-2026", "26-Oct-2026")})
    out = run(capsys, offline=False)
    assert "[warn] live option chain unavailable (RuntimeError: no listed expiry after the exit session)" in out
    assert "Ideal legs (unpriced" in out


def test_an_empty_chain_snapshot_is_reported(env, monkeypatch, capsys):
    force_models(monkeypatch, p=0.9)
    empty = {"records": {"data": [], "underlyingValue": SPOT, "timestamp": "23-Oct-2026 15:29:58"}}
    serve(monkeypatch, {"/api/option-chain-contract-info": STANDARD_EXPIRIES, "/api/option-chain-v3": empty})
    out = run(capsys, offline=False)
    assert "[warn] live option chain unavailable (RuntimeError: NSE returned an empty chain for 2026-10-27)" in out
    assert "Ideal legs (unpriced" in out


def test_a_chain_newer_than_the_model_bar_triggers_a_staleness_warning(env, monkeypatch, capsys):
    force_models(monkeypatch, p=0.9)
    serve(monkeypatch, standard_feed(asof=datetime(2026, 10, 26, 10, 0, 0)))
    out = run(capsys, offline=False)
    assert ("[warn] the chain snapshot (26-Oct 10:00) is newer than the model's bar (2026-10-23); "
            "the model view is stale - use --live-bar") in out
    assert "Structure: bull call spread" in out  # a warning, not a refusal


def test_live_bar_uses_todays_provisional_bar_and_the_following_expiry(env, monkeypatch, capsys):
    force_models(monkeypatch, p=0.9)
    market = env.market
    stamp = "26-Oct-2026 15:20:00"
    nse = serve(monkeypatch, {**standard_feed(asof=datetime(2026, 10, 26, 15, 21, 0)),
                              "/api/allIndices": indices(stamp, last=20_000.0, vix=15.2)})
    before = market.copy()
    out = run(capsys, offline=False, live_bar=True)
    pd.testing.assert_frame_equal(market, before)  # the cached history is not modified
    assert nse.calls[0] == ("/api/allIndices", None)
    assert "Data as of 2026-10-26 (PROVISIONAL bar from NSE at 15:20): Nifty 20,000.00, India VIX 15.20" in out
    assert "Question answered: will the close of about 2026-10-27 be above 20,000.00?" in out
    # the exit day is now 27-Oct, so the 27-Oct expiry is no longer strictly after it
    assert nse.calls[-1] == ("/api/option-chain-v3", {"type": "Indices", "symbol": "NIFTY", "expiry": "03-Nov-2026"})
    assert "expiry 03-Nov-2026" in out
    assert "[hint]" not in out and "newer than the model's bar" not in out


def test_live_bar_failure_falls_back_to_the_final_bar(env, monkeypatch, capsys):
    force_models(monkeypatch, p=0.9)
    serve(monkeypatch, {**standard_feed(), "/api/allIndices": ConnectionError("dashboard down")})
    out = run(capsys, offline=False, live_bar=True)
    assert "[warn] live bar unavailable (dashboard down); using the last completed bar" in out
    assert "Data as of 2026-10-23 (final daily bar)" in out
    assert "Structure: bull call spread" in out


@pytest.mark.parametrize(
    "now, offline, live_bar, expect_hint",
    [
        pytest.param(datetime(2026, 10, 26, 9, 14), False, False, False, id="before-the-open"),
        pytest.param(datetime(2026, 10, 26, 9, 15), False, False, True, id="at-the-open"),
        pytest.param(datetime(2026, 10, 26, 15, 44), False, False, True, id="just-before-the-buffer-ends"),
        pytest.param(datetime(2026, 10, 26, 15, 45), False, False, False, id="after-the-buffer"),
        pytest.param(datetime(2026, 10, 24, 11, 0), False, False, False, id="saturday"),
        pytest.param(datetime(2026, 10, 26, 11, 0), True, False, False, id="offline"),
        pytest.param(datetime(2026, 10, 26, 11, 0), False, True, False, id="already-using-the-live-bar"),
    ],
)
def test_open_market_hint(env, monkeypatch, capsys, now, offline, live_bar, expect_hint):
    force_models(monkeypatch, p=0.5)
    monkeypatch.setattr(D, "now_ist", lambda: now.replace(tzinfo=D.IST))
    serve(monkeypatch, {
        "/api/option-chain-contract-info": ConnectionError("skip"),
        "/api/allIndices": indices("26-Oct-2026 11:00:00"),
    })
    out = run(capsys, offline=offline, live_bar=live_bar)
    hint = "[hint] the market is open: add --live-bar (best around 15:20 IST) to use today's provisional bar"
    assert (hint in out) is expect_hint

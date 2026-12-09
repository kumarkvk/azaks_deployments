from datetime import date, datetime

import numpy as np
import pandas as pd
import pytest

from niftypred import chain as C
from helpers import RATE, bs76

SPOT = 22_500.0
EXPIRY = date(2026, 11, 26)
ASOF = datetime(2026, 10, 26, 10, 0, 0)
T = (31 + 5.5 / 24) / 365  # 26 Oct 10:00 -> 26 Nov 15:30, counted independently of the module
STRIKES = np.arange(21_000.0, 24_001.0, 50.0)  # 61 strikes centred on 22,500
QUOTE_COLUMNS = ["strike", "type", "ltp", "bid", "ask", "oi", "oi_change", "volume", "mid"]


def _leg(ltp=0.0, bid=0.0, ask=0.0, oi=0.0, volume=0.0, strike=None):
    leg = {"lastPrice": ltp, "buyPrice1": bid, "sellPrice1": ask, "openInterest": oi,
           "changeinOpenInterest": 0, "totalTradedVolume": volume}
    if strike is not None:
        leg["strikePrice"] = strike
    return leg


def make_chain(*, vol=0.15, skew=0.0, call_oi=100.0, put_oi=150.0, call_oi_at=None, put_oi_at=None,
               strikes=STRIKES, dead_calls=(), price_forward_mult=1.0, half=0.1):
    """A chain priced off Black-76 with a known smile: sigma(K) = vol - skew * ln(K / F)."""
    fwd = SPOT * np.exp(RATE * T) * price_forward_mult
    sigma = vol - skew * np.log(strikes / fwd)
    calls, puts = bs76(fwd, strikes, T, sigma, True), bs76(fwd, strikes, T, sigma, False)
    call_oi_at, put_oi_at = call_oi_at or {}, put_oi_at or {}
    rows = []
    for k, c, p in zip(strikes, calls, puts):
        k, c, p = float(k), float(c), float(p)
        ce = _leg() if k in dead_calls else _leg(c, c - half, c + half, call_oi_at.get(k, call_oi), 10.0)
        pe = _leg(p, p - half, p + half, put_oi_at.get(k, put_oi), 20.0)
        rows.append({"strikePrice": k, "CE": ce, "PE": pe})
    return C.Chain(expiry=EXPIRY, spot=SPOT, asof=ASOF, quotes=C._quotes(rows))


@pytest.fixture(scope="module")
def flat():
    return make_chain()


# --------------------------------------------------------------------------- quote normalisation


def test_quote_mid_prefers_a_two_sided_market_then_the_last_trade():
    rows = [
        {"strikePrice": 100, "CE": _leg(ltp=90, bid=100, ask=102), "PE": _leg(ltp=55.5)},
        {"strikePrice": 200, "CE": _leg(ltp=7.5, bid=0, ask=10), "PE": _leg(ltp=0)},
        {"strikePrice": 300, "CE": _leg(ltp=8.0, bid=105, ask=100), "PE": _leg(ltp=0, bid=105, ask=100)},
    ]
    mid = C._quotes(rows).set_index(["type", "strike"])["mid"]
    assert mid[("CE", 100)] == 101.0  # two-sided -> mid, not the stale last trade
    assert mid[("PE", 100)] == 55.5  # no bid/ask -> last trade
    assert mid[("CE", 200)] == 7.5  # one-sided -> last trade
    assert np.isnan(mid[("PE", 200)])  # nothing to go on
    assert mid[("CE", 300)] == 8.0  # crossed book is not trusted
    assert np.isnan(mid[("PE", 300)])


def test_a_locked_market_is_still_two_sided():
    mid = C._quotes([{"strikePrice": 100, "CE": _leg(ltp=8.0, bid=50, ask=50)}]).set_index("type")["mid"]
    assert mid["CE"] == 50.0  # bid == ask is a valid quote; only a crossed book is distrusted


def test_quotes_parse_comma_formatted_numbers():
    row = C._quotes([{"strikePrice": "22,500", "CE": _leg(ltp="1,234.50", bid="1,230.00", ask="1,240.00", oi="12,345")}]).iloc[0]
    assert row["strike"] == 22_500 and row["mid"] == 1235.0 and row["oi"] == 12_345


def test_quotes_are_deduplicated_and_sorted_by_type_then_strike():
    rows = [
        {"strikePrice": 300, "CE": _leg(ltp=1.0), "PE": _leg(ltp=2.0)},
        {"strikePrice": 100, "CE": _leg(ltp=3.0), "PE": _leg(ltp=4.0)},
        {"strikePrice": 100, "CE": _leg(ltp=9.0)},  # repeated strike: the first entry wins
    ]
    q = C._quotes(rows)
    assert list(zip(q["type"], q["strike"])) == [("CE", 100), ("CE", 300), ("PE", 100), ("PE", 300)]
    assert q.loc[(q["type"] == "CE") & (q["strike"] == 100), "ltp"].iloc[0] == 3.0


def test_quotes_skip_missing_legs_and_fall_back_to_the_leg_strike():
    q = C._quotes([{"CE": _leg(ltp=5.0, strike=22_500)}, {"strikePrice": 22_550, "PE": None}])
    assert list(zip(q["type"], q["strike"])) == [("CE", 22_500)]


def test_quotes_of_nothing_is_an_empty_frame_with_the_standard_columns():
    q = C._quotes([])
    assert q.empty and list(q.columns) == QUOTE_COLUMNS


@pytest.mark.parametrize(
    "text, expected",
    [("26-Oct-2026 10:00:05", datetime(2026, 10, 26, 10, 0, 5)), ("26-Oct-2026 10:00", datetime(2026, 10, 26, 10, 0))],
)
def test_parse_stamp_accepts_both_nse_formats(text, expected):
    assert C._parse_stamp(text) == expected


def test_parse_stamp_rejects_unknown_formats():
    with pytest.raises(ValueError):
        C._parse_stamp("yesterday")


def test_years_to_expiry_runs_to_the_expiry_close_and_never_goes_negative():
    mk = lambda asof: C.Chain(expiry=EXPIRY, spot=1.0, asof=asof, quotes=C._quotes([]))
    assert C.years_to_expiry(mk(datetime(2026, 11, 25, 15, 30))) == pytest.approx(1 / 365)
    assert C.years_to_expiry(mk(ASOF)) == pytest.approx(T)
    assert C.years_to_expiry(mk(datetime(2026, 11, 26, 16, 0))) == 0.0


# --------------------------------------------------------------------------- analytics


def test_analyse_recovers_forward_vol_and_straddle_from_flat_vol_prices(flat):
    a = C.analyse(flat)
    fwd = SPOT * np.exp(RATE * T)
    straddle = bs76(fwd, 22_650.0, T, 0.15, True) + bs76(fwd, 22_650.0, T, 0.15, False)
    assert a["years_to_expiry"] == pytest.approx(T) and a["days_to_expiry"] == pytest.approx(T * 365)
    assert a["forward"] == pytest.approx(fwd, rel=1e-6)
    assert a["atm_strike"] == 22_650.0
    assert a["atm_iv"] == pytest.approx(0.15, abs=5e-4)
    assert a["straddle"] == pytest.approx(straddle, rel=1e-6)
    assert a["straddle_pct"] == pytest.approx(straddle / fwd, rel=1e-6)
    assert a["skew_3pct"] == pytest.approx(0.0, abs=1e-3)


def test_analyse_put_call_ratios(flat):
    a = C.analyse(flat)
    assert a["pcr_oi"] == pytest.approx(150 / 100)
    assert a["pcr_volume"] == pytest.approx(20 / 10)


def test_max_pain_of_a_symmetric_book_is_the_centre_strike():
    assert C.analyse(make_chain(call_oi=100.0, put_oi=100.0))["max_pain"] == 22_500.0


def test_skew_is_the_put_minus_call_iv_gap_at_three_percent_away():
    s = 0.10
    a = C.analyse(make_chain(skew=s))
    k_put, k_call = (round(x / 50) * 50 for x in (0.97 * a["forward"], 1.03 * a["forward"]))
    assert a["skew_3pct"] == pytest.approx(s * np.log(k_call / k_put), abs=5e-4)
    assert a["skew_3pct"] > 0  # downside puts are richer than upside calls


def test_oi_walls_rank_open_interest_on_the_correct_side_of_spot():
    a = C.analyse(
        make_chain(
            call_oi_at={23_000.0: 5_000.0, 23_500.0: 4_000.0, 22_800.0: 3_000.0, 22_000.0: 9_999.0},  # 22,000 call is below spot
            put_oi_at={22_000.0: 5_000.0, 21_500.0: 4_000.0, 22_200.0: 3_000.0, 23_000.0: 9_999.0},  # 23,000 put is above spot
        )
    )
    assert a["call_walls"] == [(23_000.0, 5_000.0), (23_500.0, 4_000.0), (22_800.0, 3_000.0)]
    assert a["put_walls"] == [(22_000.0, 5_000.0), (21_500.0, 4_000.0), (22_200.0, 3_000.0)]


def test_a_strike_at_the_spot_is_neither_a_call_wall_nor_a_put_wall():
    a = C.analyse(make_chain(call_oi_at={SPOT: 9_999.0}, put_oi_at={SPOT: 9_999.0}))
    assert SPOT not in [k for k, _ in a["call_walls"]]
    assert SPOT not in [k for k, _ in a["put_walls"]]


@pytest.mark.parametrize("side", ["below", "above"])
def test_the_parity_forward_ignores_strikes_more_than_five_percent_from_spot(side):
    chain = make_chain()
    q = chain.quotes
    far = (q["strike"] < 0.95 * SPOT) if side == "below" else (q["strike"] > 1.05 * SPOT)
    assert far.sum() >= 10
    q.loc[far, "mid"] = 100.0  # equal call and put prices look like a perfect parity pair, but too far out to trust
    assert C.analyse(chain)["forward"] == pytest.approx(SPOT * np.exp(RATE * T), rel=1e-6)


def test_a_parity_forward_far_from_spot_is_rejected_in_favour_of_spot():
    assert C.analyse(make_chain(price_forward_mult=1.05))["forward"] == SPOT


# --------------------------------------------------------------------------- leg construction


def _mid(chain, typ, strike):
    q = chain.quotes
    return float(q[(q["type"] == typ) & (q["strike"] == strike)]["mid"].iloc[0])


def test_build_legs_snaps_to_listed_strikes_and_prices_at_the_mid(flat):
    fwd = 22_625.5
    move = 0.01 * fwd
    legs = C.build_legs(flat, "debit_spread", +1, fwd, move)
    k_atm, k_up = (round(x / 50) * 50 for x in (fwd, fwd + move))
    assert [(leg.opt_type, leg.side, leg.strike) for leg in legs] == [("CE", +1, k_atm), ("CE", -1, k_up)]
    for leg in legs:
        assert leg.entry == leg.exit == pytest.approx(_mid(flat, "CE", leg.strike))  # flat-price scenario


def test_build_legs_gives_up_when_the_structure_degenerates():
    thin = make_chain(strikes=np.array([22_650.0]))
    assert C.build_legs(thin, "debit_spread", +1, 22_625.5, 226.0) is None


def test_build_legs_ignores_strikes_without_a_usable_quote():
    chain = make_chain(dead_calls={22_650.0, 22_700.0})
    legs = C.build_legs(chain, "debit_spread", +1, 22_625.5, 226.0)
    assert [leg.strike for leg in legs] == [22_600.0, 22_850.0]  # the ATM leg moved to the nearest *quoted* strike
    assert all(np.isfinite(leg.entry) and leg.entry > 0 for leg in legs)


# --------------------------------------------------------------------------- NSE endpoints (stubbed)


class StubSession:
    def __init__(self, payloads):
        self.payloads, self.calls = payloads, []

    def get_json(self, path, params=None):
        self.calls.append((path, params))
        return self.payloads[path]


def _snapshot(rows):
    return {"records": {"data": rows, "underlyingValue": 22_594.8, "timestamp": "26-Oct-2026 10:00:05"}}


def test_fetch_expiries_are_parsed_and_sorted():
    s = StubSession({"/api/option-chain-contract-info": {"expiryDates": ["03-Nov-2026", "27-Oct-2026", "24-Nov-2026"]}})
    assert C.fetch_expiries(s) == [date(2026, 10, 27), date(2026, 11, 3), date(2026, 11, 24)]
    assert s.calls == [("/api/option-chain-contract-info", {"symbol": "NIFTY"})]


def test_fetch_chain_parses_the_snapshot():
    rows = [{"strikePrice": 22_500, "CE": _leg(150.0, 149.0, 151.0, 1_000, 10), "PE": _leg(60.0, 59.0, 61.0, 2_000, 20)}]
    s = StubSession({"/api/option-chain-v3": _snapshot(rows)})
    c = C.fetch_chain(s, date(2026, 11, 26))
    assert (c.expiry, c.spot, c.asof) == (date(2026, 11, 26), 22_594.8, datetime(2026, 10, 26, 10, 0, 5))
    assert c.quotes.set_index("type")["mid"].to_dict() == {"CE": 150.0, "PE": 60.0}
    assert s.calls == [("/api/option-chain-v3", {"type": "Indices", "symbol": "NIFTY", "expiry": "26-Nov-2026"})]


def test_fetch_chain_rejects_an_empty_snapshot():
    with pytest.raises(RuntimeError, match="empty chain"):
        C.fetch_chain(StubSession({"/api/option-chain-v3": _snapshot([])}), date(2026, 11, 26))


def _indices(vix_last=14.4, nifty_last=22_594.8, drop=None):
    rows = [
        {"index": "NIFTY 50", "open": 22_500.0, "high": 22_650.0, "low": 22_480.0, "last": nifty_last},
        {"index": "INDIA VIX", "open": 14.0, "high": 14.8, "low": 13.9, "last": vix_last},
        {"index": "NIFTY BANK", "open": 1.0, "high": 1.0, "low": 1.0, "last": 1.0},
    ]
    return StubSession({"/api/allIndices": {"data": [r for r in rows if r["index"] != drop], "timestamp": "26-Oct-2026 11:30:00"}})


def test_live_bar_reads_nifty_and_vix_from_the_index_dashboard():
    bar = C.live_bar(_indices())
    assert bar["date"] == pd.Timestamp("2026-10-26") and bar["stamp"] == datetime(2026, 10, 26, 11, 30)
    assert (bar["open"], bar["high"], bar["low"], bar["close"], bar["vix"]) == (22_500.0, 22_650.0, 22_480.0, 22_594.8, 14.4)


@pytest.mark.parametrize(
    "session",
    [
        pytest.param(_indices(drop="INDIA VIX"), id="no-vix"),
        pytest.param(_indices(drop="NIFTY 50"), id="no-nifty"),
        pytest.param(_indices(vix_last=0.0), id="zero-vix"),
        pytest.param(_indices(nifty_last="-"), id="unparseable"),
    ],
)
def test_live_bar_is_none_when_the_dashboard_is_incomplete(session):
    assert C.live_bar(session) is None

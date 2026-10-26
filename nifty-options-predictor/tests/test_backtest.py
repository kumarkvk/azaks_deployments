from datetime import date

import numpy as np
import pandas as pd
import pytest

from niftypred import backtest as B
from niftypred import config
from niftypred.costs import CostModel, Leg
from niftypred.strategy import decide
from helpers import RATE, bs76, option_frame, random_market

# --------------------------------------------------------------------------- cost wiring


def _trades(**cols):
    return pd.DataFrame(cols)


def test_net_pnl_subtracts_statutory_brokerage_gst_and_slippage():
    t = _trades(gross=[1000.0], cost_statutory=[50.0], n_orders=[4])
    # 20 * 1.18 * 4 orders brokerage+GST, 0.5 * 65 * 4 orders slippage
    assert B.net_pnl(t).iloc[0] == pytest.approx(1000 - 50 - 94.4 - 130)
    assert B.net_pnl(t, slippage=0.0, brokerage=0.0).iloc[0] == pytest.approx(950.0)


def test_pivot_pnl_names_columns_by_structure_and_direction():
    t = _trades(
        date=pd.to_datetime(["2025-03-03"] * 4),
        structure=["debit_spread", "debit_spread", "iron_condor", "long_atm"],
        bias=[1, -1, 0, 1],
        gross=[10.0, 20.0, 30.0, 40.0],
        cost_statutory=[0.0] * 4,
        n_orders=[4, 4, 8, 2],
    )
    wide = B.pivot_pnl(t, gross=True)
    assert sorted(wide.columns) == ["debit_spread_dn", "debit_spread_up", "iron_condor", "long_atm_up"]
    assert wide.iloc[0].to_dict() == {"debit_spread_dn": 20.0, "debit_spread_up": 10.0, "iron_condor": 30.0, "long_atm_up": 40.0}


# --------------------------------------------------------------------------- selection rules


def test_bias_thresholds_are_inclusive():
    p = np.array([0.55, 0.45, 0.50, 0.70, 0.30, np.nan])
    assert B.bias_from_p(p, 0.55, 0.45).tolist() == [1, -1, 0, 1, -1, 0]


def test_directional_pnl_follows_bias_and_is_nan_without_one():
    out = B.directional_pnl(np.array([1.0, 2.0, 3.0]), np.array([-1.0, -2.0, -3.0]), np.array([1, -1, 0]))
    assert out[:2].tolist() == [1.0, -2.0] and np.isnan(out[2])


def test_combined_rule_prefers_direction_then_rich_vol_then_nothing():
    wide = pd.DataFrame(
        {
            "debit_spread_up": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
            "debit_spread_dn": [-1.0, -2.0, -3.0, -4.0, -5.0, -6.0],
            "iron_condor": [100.0, 200.0, 300.0, 400.0, 500.0, 600.0],
        }
    )
    p = np.array([0.60, 0.40, 0.50, 0.50, np.nan, 0.60])
    edge = np.array([0.99, 0.0, 0.70, 0.50, 0.99, np.nan])
    out = B.combined_rule(wide, p, edge)
    assert out[0] == 10.0  # confident up wins even when vol is rich
    assert out[1] == -2.0  # confident down
    assert out[2] == 300.0  # no view, vol rich -> iron condor
    assert np.isnan(out[3])  # no view, vol not rich
    assert np.isnan(out[4])  # no forecast -> no trade
    assert out[5] == 60.0  # a missing vol edge does not block a directional trade


def test_backtest_rule_agrees_with_the_live_decision_rule_everywhere():
    """The rule that was backtested must be the rule `signal` applies."""
    wide = pd.DataFrame({"debit_spread_up": [1.0], "debit_spread_dn": [2.0], "iron_condor": [3.0]})
    payoff = {("TRADE", 1): 1.0, ("TRADE", -1): 2.0, ("TRADE", 0): 3.0}
    for p in np.round(np.arange(0.30, 0.701, 0.01), 2):
        for edge in (np.nan, 0.0, 0.59, 0.60, 0.9):
            d = decide(float(p), float(edge))
            expected = payoff.get((d.action, d.bias), np.nan)
            got = B.combined_rule(wide, np.array([p]), np.array([edge]))[0]
            assert (np.isnan(got) and np.isnan(expected)) or got == expected, (p, edge)


# --------------------------------------------------------------------------- statistics


def test_summarize_known_series():
    s = B.summarize([100.0, -50.0, 200.0, -100.0], window_years=1.0)
    assert s["trades"] == 4
    assert s["win_rate"] == 0.5
    assert s["avg_net"] == pytest.approx(37.5)
    assert s["total_net"] == pytest.approx(150.0)
    assert s["profit_factor"] == pytest.approx(2.0)
    assert s["max_drawdown"] == pytest.approx(100.0)  # peak 250 -> 150
    assert s["worst_trade"] == -100.0
    x = np.array([100.0, -50.0, 200.0, -100.0])
    assert s["sharpe"] == pytest.approx(x.mean() / x.std(ddof=1) * np.sqrt(4))
    assert s["ci_low"] <= s["avg_net"] <= s["ci_high"]


def test_summarize_edge_cases():
    assert B.summarize(np.array([]), 1.0) == {"trades": 0}
    assert B.summarize([np.nan, np.nan], 1.0) == {"trades": 0}
    assert B.summarize([1.0, np.nan, -1.0], 1.0)["trades"] == 2
    assert B.summarize([5.0, 5.0], 1.0)["profit_factor"] == float("inf")
    assert np.isnan(B.summarize([5.0, 5.0], 1.0)["sharpe"])
    assert np.isnan(B.summarize([5.0], 1.0)["sharpe"])


def test_summarize_counts_a_zero_pnl_trade_as_not_a_win():
    assert B.summarize([100.0, 0.0, -50.0], 1.0)["win_rate"] == pytest.approx(1 / 3)


def test_summarize_drawdown_is_measured_from_the_starting_equity():
    assert B.summarize([-100.0, 50.0], 1.0)["max_drawdown"] == pytest.approx(100.0)  # a losing start is a drawdown


def test_summarize_annualises_the_sharpe_ratio_by_trades_per_year():
    x = np.array([100.0, -50.0, 200.0, -100.0])
    s = B.summarize(x, window_years=2.0)  # 4 trades over 2 years: 2 per year
    assert s["sharpe"] == pytest.approx(x.mean() / x.std(ddof=1) * np.sqrt(2))


def test_summarize_bootstrap_interval_is_the_central_95_percent():
    x = np.random.default_rng(3).normal(0.0, 1.0, 400)
    s = B.summarize(x, window_years=1.0, n_boot=20_000)
    se = x.std(ddof=0) / np.sqrt(len(x))  # standard error of a resampled mean
    assert (s["ci_high"] - s["ci_low"]) / 2 == pytest.approx(1.96 * se, rel=0.05)
    assert (s["ci_high"] + s["ci_low"]) / 2 == pytest.approx(x.mean(), abs=0.15 * se)


def test_mask_permutation_pvalue_separates_best_and_worst_selections():
    pnl = np.arange(100.0) - 50.0
    worst, best = pnl < -40, pnl >= 40
    assert B.mask_permutation_pvalue(pnl, worst) > 0.95
    assert B.mask_permutation_pvalue(pnl, best) < 0.01


def test_mask_permutation_pvalue_is_never_zero_and_counts_ties_against_the_selection():
    pnl = np.arange(100.0) - 50.0
    assert B.mask_permutation_pvalue(pnl, pnl >= 40, n_perm=200) == pytest.approx(1 / 201)  # (0 + 1) / (n_perm + 1)
    flat = np.full(50, 3.0)  # any 10 days earn exactly what the selected 10 did
    assert B.mask_permutation_pvalue(flat, np.arange(50) < 10, n_perm=100) == 1.0


def _family_inputs(informative: bool, n=400, seed=0):
    rng = np.random.default_rng(seed)
    truth = rng.choice([-1.0, 1.0], n)  # which direction actually pays
    up = truth * 10 + rng.normal(0, 5, n)
    dn = -truth * 10 + rng.normal(0, 5, n)
    p = 0.5 + 0.1 * truth + rng.normal(0, 0.01, n) if informative else rng.uniform(0.3, 0.7, n)
    configs = [(0.55, 0.45, "ds"), (0.52, 0.48, "ds")]
    return {"ds": up}, {"ds": dn}, p, configs


def test_family_permutation_test_detects_foresight():
    up, dn, p, configs = _family_inputs(informative=True)
    res = B.family_permutation_test(up, dn, p, configs, n_perm=300)
    assert res["p_value"].max() < 0.01 and res["p_value_familywise"].iloc[0] < 0.01


def test_family_permutation_test_does_not_reward_noise():
    up, dn, p, configs = _family_inputs(informative=False)
    res = B.family_permutation_test(up, dn, p, configs, n_perm=300)
    assert res["p_value_familywise"].iloc[0] > 0.01
    # correcting for the number of configurations can only make the best result look less significant
    best = res.loc[res["total_net"].idxmax()]
    assert res["p_value_familywise"].iloc[0] >= best["p_value"]


def test_family_permutation_pvalues_are_never_zero_and_count_ties_against_the_model():
    n = 40
    truth = np.tile([-1.0, 1.0], n // 2)
    p = np.where(truth > 0, 0.7, 0.3)  # perfect foresight: no shuffle can match it
    res = B.family_permutation_test(
        {"ds": 10 * truth}, {"ds": -10 * truth}, p, [(0.55, 0.45, "ds"), (0.6, 0.4, "ds")], n_perm=300
    )
    assert res["p_value"].tolist() == pytest.approx([1 / 301] * 2)  # (0 + 1) / (n_perm + 1)
    assert res["p_value_familywise"].tolist() == pytest.approx([1 / 301] * 2)

    flat = {"ds": np.full(n, 5.0)}  # shuffling the forecasts cannot change the total, so every shuffle ties
    res = B.family_permutation_test(flat, flat, np.linspace(0.3, 0.7, n), [(0.55, 0.45, "ds")], n_perm=50)
    assert res["p_value"].iloc[0] == 1.0 and res["p_value_familywise"].iloc[0] == 1.0


# --------------------------------------------------------------------------- simulate


SESSIONS = pd.bdate_range("2025-03-03", "2025-03-14")  # Mon..Fri, two weeks
EXPIRIES = [pd.Timestamp(x) for x in ("2025-03-04", "2025-03-11", "2025-03-18")]  # weekly Tuesdays
VAR = 1e-4  # a 1% predicted daily move


def _synthetic(drop_dates=(), sessions=SESSIONS, expiries=EXPIRIES):
    rng = np.random.default_rng(5)
    close = 22_500 * np.exp(np.cumsum(rng.normal(0, 0.004, len(sessions))))
    market = pd.DataFrame({"open": close, "high": close, "low": close, "close": close, "vix": 14.0}, index=sessions)
    opts = option_frame(dict(zip(sessions, close)), expiries, vol=0.15)
    opts = opts[~opts["date"].isin(list(drop_dates))]
    oos = pd.DataFrame({"var_har": VAR}, index=sessions)
    return opts, market, oos


def _prices(opts):
    return {(r.date, r.expiry, r.strike, r.type): r.close for r in opts.itertuples()}


def _parse_legs(text):
    for token in text.split():
        yield (+1 if token[0] == "+" else -1), float(token[1:-2]), token[-2:]


@pytest.fixture(scope="module")
def sim():
    opts, market, oos = _synthetic()
    trades, info = B.simulate(opts, market, oos)
    return opts, market, trades, info


def test_simulate_opens_seven_positions_per_tradable_session(sim):
    _, _, trades, info = sim
    assert len(trades) == 9 * 7  # every session but the last has a next-session exit
    assert trades.groupby("date").size().eq(7).all()
    assert SESSIONS[-1] not in set(trades["date"])
    assert trades.groupby("structure")["bias"].apply(lambda s: sorted(s.unique())).to_dict() == {
        "credit_spread": [-1, 1], "debit_spread": [-1, 1], "iron_condor": [0], "long_atm": [-1, 1],
    }
    assert len(info) == 9


def test_simulate_skips_the_contract_that_expires_on_the_exit_day(sim):
    _, _, trades, _ = sim
    by_date = trades.groupby("date")["expiry"].first()
    assert by_date[pd.Timestamp("2025-03-03")] == date(2025, 3, 11)  # the 4 Mar expiry is the exit day
    assert by_date[pd.Timestamp("2025-03-04")] == date(2025, 3, 11)
    assert by_date[pd.Timestamp("2025-03-10")] == date(2025, 3, 18)  # the 11 Mar expiry is the exit day


def test_simulate_gross_pnl_equals_an_independent_price_lookup(sim):
    opts, market, trades, _ = sim
    px = {(r.date, r.expiry, r.strike, r.type): r.close for r in opts.itertuples()}
    next_day = dict(zip(SESSIONS[:-1], SESSIONS[1:]))
    for row in trades.itertuples():
        d, e = row.date, pd.Timestamp(row.expiry)
        gross = 0.0
        for side, strike, typ in _parse_legs(row.legs):
            gross += side * (px[(next_day[d], e, strike, typ)] - px[(d, e, strike, typ)])
        assert row.gross == pytest.approx(config.LOT_SIZE * gross, abs=1e-6), row.legs
        assert row.n_orders == 2 * len(row.legs.split())


def test_simulate_statutory_cost_matches_the_cost_model(sim):
    opts, _, trades, _ = sim
    px = {(r.date, r.expiry, r.strike, r.type): r.close for r in opts.itertuples()}
    next_day = dict(zip(SESSIONS[:-1], SESSIONS[1:]))
    statutory = CostModel(brokerage_per_order=0.0, slippage_per_unit=0.0)
    for row in trades.head(14).itertuples():
        e = pd.Timestamp(row.expiry)
        legs = [
            Leg(k, typ, side, px[(row.date, e, k, typ)], px[(next_day[row.date], e, k, typ)])
            for side, k, typ in _parse_legs(row.legs)
        ]
        expected = statutory.round_trip(legs, config.LOT_SIZE, row.date.date(), next_day[row.date].date())["total"]
        assert row.cost_statutory == pytest.approx(expected)
    assert (B.net_pnl(trades) < trades["gross"]).all()  # costs only ever subtract


def test_simulate_builds_the_intended_structures(sim):
    _, _, trades, _ = sim
    for row in trades.itertuples():
        legs = list(_parse_legs(row.legs))
        types = {t for _, _, t in legs}
        if row.structure == "iron_condor":
            assert types == {"CE", "PE"} and sum(s for s, _, _ in legs) == 0 and len(legs) == 4
            assert row.entry_premium > 0  # net credit
        elif row.structure == "credit_spread":
            assert types == ({"PE"} if row.bias > 0 else {"CE"}) and len(legs) == 2
            assert row.entry_premium > 0
        elif row.structure == "debit_spread":
            assert types == ({"CE"} if row.bias > 0 else {"PE"}) and len(legs) == 2
            assert row.entry_premium < 0 and row.max_loss == pytest.approx(-row.entry_premium)
        else:
            assert types == ({"CE"} if row.bias > 0 else {"PE"}) and len(legs) == 1
            assert row.entry_premium < 0 and row.max_loss == pytest.approx(-row.entry_premium)


def test_simulate_day_info_recovers_forward_vol_and_move(sim):
    _, market, _, info = sim
    d = pd.Timestamp("2025-03-03")
    t = (date(2025, 3, 11) - d.date()).days / 365.0
    assert info.loc[d, "forward"] == pytest.approx(market.loc[d, "close"] * np.exp(RATE * t), rel=1e-9)
    assert info.loc[d, "atm_iv"] == pytest.approx(0.15, abs=1e-3)
    assert info.loc[d, "move"] == pytest.approx(info.loc[d, "forward"] * np.sqrt(VAR))
    assert info.loc[d, "atm_straddle"] > 0


def test_simulate_centres_the_atm_straddle_on_the_forward_not_the_spot(sim):
    opts, _, _, info = sim
    off_spot = 0
    for d, row in info.iterrows():
        chain = opts[(opts["date"] == d) & (opts["expiry"] == pd.Timestamp(row["expiry"]))]
        strikes = np.sort(chain["strike"].unique())
        atm = strikes[np.argmin(np.abs(strikes - row["forward"]))]
        at = chain[chain["strike"] == atm].set_index("type")["close"]
        assert row["atm_straddle"] == pytest.approx(at["CE"] + at["PE"])
        off_spot += atm != strikes[np.argmin(np.abs(strikes - row["spot"]))]
    assert off_spot >= 3  # without days where the two differ this check could not tell them apart


def test_simulate_holds_each_position_for_the_requested_number_of_sessions():
    opts, market, oos = _synthetic()
    trades, info = B.simulate(opts, market, oos, horizon=2)
    assert len(trades) == 8 * 7 and len(info) == 8  # the last two sessions have no exit two sessions later
    px = _prices(opts)
    exit_of = dict(zip(SESSIONS[:-2], SESSIONS[2:]))
    for row in trades.itertuples():
        exit_day, e = exit_of[row.date], pd.Timestamp(row.expiry)
        assert row.expiry == min(x.date() for x in EXPIRIES if x > exit_day)  # first expiry after the exit
        gross = sum(s * (px[(exit_day, e, k, t)] - px[(row.date, e, k, t)]) for s, k, t in _parse_legs(row.legs))
        assert row.gross == pytest.approx(config.LOT_SIZE * gross, abs=1e-6), row.legs
    friday = trades[trades["date"] == pd.Timestamp("2025-03-07")]
    assert (friday["expiry"] == date(2025, 3, 18)).all()  # its exit day, 11 Mar, is itself an expiry


def test_simulate_charges_statutory_costs_at_the_rate_in_force_on_each_order_date():
    sessions = pd.bdate_range("2026-03-30", "2026-04-07")
    expiries = [pd.Timestamp(x) for x in ("2026-03-31", "2026-04-07", "2026-04-14")]
    opts, market, oos = _synthetic(sessions=sessions, expiries=expiries)
    trades, _ = B.simulate(opts, market, oos)
    entry, exit_ = pd.Timestamp("2026-03-31"), pd.Timestamp("2026-04-01")  # STT goes from 0.10% to 0.15% in between
    day = trades[trades["date"] == entry]
    assert len(day) == 7
    px = _prices(opts)
    statutory = CostModel(brokerage_per_order=0.0, slippage_per_unit=0.0)
    for row in day.itertuples():
        e = pd.Timestamp(row.expiry)
        legs = [Leg(k, t, s, px[(entry, e, k, t)], px[(exit_, e, k, t)]) for s, k, t in _parse_legs(row.legs)]
        expected = statutory.round_trip(legs, config.LOT_SIZE, entry.date(), exit_.date())["total"]
        swapped = statutory.round_trip(legs, config.LOT_SIZE, exit_.date(), entry.date())["total"]
        assert row.cost_statutory == pytest.approx(expected), row.legs
        assert abs(expected - swapped) > 0.01, row.legs  # the boundary is what makes this test discriminating


@pytest.mark.parametrize("scale, trusted", [(1.02, True), (1.05, False)])
def test_simulate_trusts_the_parity_forward_only_within_three_percent_of_spot(scale, trusted):
    _, market, oos = _synthetic()
    opts = option_frame(dict(zip(SESSIONS, market["close"] * scale)), EXPIRIES, vol=0.15)  # chain mispriced vs the close
    _, info = B.simulate(opts, market, oos)
    d = pd.Timestamp("2025-03-03")
    t = (date(2025, 3, 11) - d.date()).days / 365.0
    spot = market.loc[d, "close"]
    assert info.loc[d, "spot"] == pytest.approx(spot)
    assert info.loc[d, "forward"] == pytest.approx(spot * scale * np.exp(RATE * t) if trusted else spot, rel=1e-9)


@pytest.mark.parametrize("n_strikes, traded", [(4, False), (5, True)])
def test_simulate_needs_five_strikes_quoted_on_both_sides(n_strikes, traded):
    opts, market, oos = _synthetic()
    d = pd.Timestamp("2025-03-05")
    nearest = sorted(opts.loc[opts["date"] == d, "strike"].unique(), key=lambda k: abs(k - market.loc[d, "close"]))
    thin = opts[(opts["date"] != d) | opts["strike"].isin(nearest[:n_strikes])]
    _, info = B.simulate(thin, market, oos)
    assert (d in info.index) is traded
    assert len(info) == (9 if traded else 8)


def test_simulate_needs_the_exit_day_chain():
    opts, market, oos = _synthetic(drop_dates=[pd.Timestamp("2025-03-06")])
    trades, _ = B.simulate(opts, market, oos)
    traded = set(trades["date"])
    assert pd.Timestamp("2025-03-05") not in traded  # its exit day has no prices
    assert pd.Timestamp("2025-03-06") not in traded  # no entry prices either
    assert pd.Timestamp("2025-03-04") in traded and pd.Timestamp("2025-03-07") in traded


def test_simulate_returns_empty_frames_when_nothing_can_be_traded():
    opts, market, _ = _synthetic()
    oos = pd.DataFrame({"var_har": [np.nan] * len(SESSIONS)}, index=SESSIONS)
    trades, info = B.simulate(opts, market, oos)
    assert trades.empty and info.empty
    assert {"date", "structure", "gross", "n_orders"} <= set(trades.columns)


def test_end_to_end_synthetic_pipeline_runs_and_is_deterministic():
    from niftypred import models as M

    market = random_market(n=420, seed=11)
    oos = M.walk_forward_vol(market, min_train=330)
    last = oos.dropna(subset=["var_har"]).index
    spots = dict(zip(last, market.loc[last, "close"]))
    expiries = list(pd.date_range(last[0], last[-1] + pd.Timedelta(days=14), freq="7D"))
    opts = option_frame(spots, expiries, vol=0.16)

    t1, _ = B.simulate(opts, market, oos)
    t2, _ = B.simulate(opts, market, oos)
    pd.testing.assert_frame_equal(t1, t2)
    wide = B.pivot_pnl(t1)
    assert {"debit_spread_up", "debit_spread_dn", "iron_condor"} <= set(wide.columns)
    p = np.where(np.arange(len(wide)) % 2 == 0, 0.6, 0.5)
    edge = np.full(len(wide), 0.9)
    pnl = B.combined_rule(wide, p, edge)
    assert np.isfinite(pnl).all()  # every day trades something under this schedule
    assert B.summarize(pnl, 0.1)["trades"] == len(wide)

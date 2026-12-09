import math

import numpy as np
import pytest

from niftypred import options as O

RATE = 0.065


@pytest.mark.parametrize("strike", [21_000, 22_000, 22_500, 23_500])
def test_put_call_parity(strike):
    f, t, vol = 22_500.0, 7 / 365, 0.17
    c = O.black76(f, strike, t, vol, RATE, True)
    p = O.black76(f, strike, t, vol, RATE, False)
    assert c - p == pytest.approx(math.exp(-RATE * t) * (f - strike), abs=1e-8)


@pytest.mark.parametrize("is_call", [True, False])
@pytest.mark.parametrize("vol", [0.08, 0.15, 0.45])
@pytest.mark.parametrize("strike", [21_500, 22_500, 23_500])
def test_implied_vol_round_trip(strike, vol, is_call):
    f, t = 22_500.0, 14 / 365
    price = O.black76(f, strike, t, vol, RATE, is_call)
    assert O.implied_vol(price, f, strike, t, RATE, is_call) == pytest.approx(vol, abs=1e-4)


def test_implied_vol_rejects_arbitrage_violations():
    f, k, t = 22_500.0, 22_000.0, 7 / 365
    intrinsic = math.exp(-RATE * t) * (f - k)
    assert math.isnan(O.implied_vol(intrinsic - 1.0, f, k, t, RATE, True))
    assert math.isnan(O.implied_vol(f + 1.0, f, k, t, RATE, True))


def test_zero_vol_price_is_discounted_intrinsic():
    assert O.black76(22_500.0, 22_000.0, 0.01, 0.0, RATE, True) == pytest.approx(500.0 * math.exp(-RATE * 0.01))
    assert O.black76(22_500.0, 22_000.0, 0.01, 0.0, RATE, False) == 0.0


def test_delta_of_put_is_call_delta_minus_one():
    f, k, t, vol = 22_500.0, 22_300.0, 10 / 365, 0.16
    assert O.delta(f, k, t, vol, False) == pytest.approx(O.delta(f, k, t, vol, True) - 1.0)
    assert 0.5 < O.delta(f, f, t, vol, True) < 0.55


def test_forward_from_parity_recovers_forward():
    f, t, vol = 22_634.0, 5 / 365, 0.16
    strikes = np.arange(22_000, 23_300, 50.0)
    calls = np.array([O.black76(f, k, t, vol, RATE, True) for k in strikes])
    puts = np.array([O.black76(f, k, t, vol, RATE, False) for k in strikes])
    assert O.forward_from_parity(strikes, calls, puts, t, RATE) == pytest.approx(f, abs=1e-6)


def test_forward_from_parity_trusts_the_pair_closest_to_parity_not_the_stalest_one():
    f, t, vol = 22_634.0, 5 / 365, 0.16
    strikes = np.arange(22_000, 23_300, 50.0)
    calls = np.array([O.black76(f, k, t, vol, RATE, True) for k in strikes])
    puts = np.array([O.black76(f, k, t, vol, RATE, False) for k in strikes])
    calls[0] += 40.0  # stale wing quotes: far from parity, so they must lose to the near-the-money pair
    puts[-1] += 40.0
    assert O.forward_from_parity(strikes, calls, puts, t, RATE) == pytest.approx(f, abs=1e-6)


def test_forward_from_parity_skips_missing_prices():
    strikes = np.array([22_500.0, 22_550.0, 22_600.0])
    calls = np.array([np.nan, 100.0, 70.0])
    puts = np.array([60.0, 0.0, 80.0])
    assert math.isfinite(O.forward_from_parity(strikes, calls, puts, 0.01, RATE))
    assert math.isnan(O.forward_from_parity(strikes, np.full(3, np.nan), puts, 0.01, RATE))


@pytest.mark.parametrize("t", [0.0, -0.01])
def test_pricing_on_or_after_expiry_uses_a_one_hour_floor_instead_of_failing(t):
    f, k, vol = 22_500.0, 22_500.0, 0.2
    price = O.black76(f, k, t, vol, RATE, True)
    assert price > 0 and price == pytest.approx(O.black76(f, k, O.MIN_T, vol, RATE, True))
    assert O.delta(f, k, t, vol, True) == pytest.approx(O.delta(f, k, O.MIN_T, vol, True))
    assert 0.5 < O.delta(f, k, t, vol, True) < 0.51


@pytest.mark.parametrize("t", [0.0, -0.01])
def test_implied_vol_bounds_use_the_same_floored_time_as_the_pricer(t):
    f, k = 22_500.0, 22_200.0
    price = math.exp(-RATE * O.MIN_T) * (f - k) + 1e-4  # a hair above the discounted intrinsic value
    iv = O.implied_vol(price, f, k, t, RATE, True)
    assert math.isfinite(iv)
    assert O.black76(f, k, t, iv, RATE, True) == pytest.approx(price, abs=1e-5)


def test_max_pain_minimises_option_buyer_payout():
    strikes = np.array([100.0, 110.0, 120.0])
    assert O.max_pain(strikes, [10, 20, 30], [30, 20, 10]) == 110.0
    assert O.max_pain(strikes, [50, 0, 0], [0, 0, 0]) == 100.0  # calls only at 100: pain is lowest at or below it
    assert O.max_pain(strikes, [0, 0, 0], [0, 0, 50]) == 120.0  # puts only at 120: pain is lowest at or above it


def test_nearest_available_and_round_to_step():
    assert O.nearest_available(22_612, [22_500, 22_600, 22_650]) == 22_600.0
    assert O.round_to_step(22_626.0, 50) == 22_650.0
    assert O.round_to_step(22_624.0, 50) == 22_600.0

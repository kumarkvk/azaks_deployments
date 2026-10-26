import numpy as np
import pytest

from niftypred.costs import Leg
from niftypred.strategy import decide, net_premium, payoff_profile, snap_legs, target_strikes

F, MOVE = 22_600.0, 226.0  # forward and a 1% predicted daily move


def test_debit_spread_targets():
    assert target_strikes("debit_spread", +1, F, MOVE) == [("CE", +1, 22_600.0), ("CE", -1, 22_850.0)]
    assert target_strikes("debit_spread", -1, F, MOVE) == [("PE", +1, 22_600.0), ("PE", -1, 22_350.0)]


def test_credit_spread_targets_sit_outside_the_expected_move():
    assert target_strikes("credit_spread", +1, F, MOVE) == [("PE", -1, 22_450.0), ("PE", +1, 22_250.0)]
    assert target_strikes("credit_spread", -1, F, MOVE) == [("CE", -1, 22_750.0), ("CE", +1, 22_950.0)]


def test_iron_condor_is_symmetric_and_ignores_bias():
    legs = target_strikes("iron_condor", 0, F, MOVE)
    assert legs == [("CE", -1, 22_750.0), ("CE", +1, 22_950.0), ("PE", -1, 22_450.0), ("PE", +1, 22_250.0)]
    assert legs == target_strikes("iron_condor", +1, F, MOVE)


def test_long_atm_and_unknown_structure():
    assert target_strikes("long_atm", +1, F, MOVE) == [("CE", +1, 22_600.0)]
    assert target_strikes("long_atm", -1, F, MOVE) == [("PE", +1, 22_600.0)]
    with pytest.raises(ValueError):
        target_strikes("butterfly", 0, F, MOVE)


def test_snap_moves_targets_to_listed_strikes():
    listed = {"CE": np.array([22_500.0, 22_600.0, 22_700.0, 22_900.0]), "PE": np.array([22_300.0])}
    assert snap_legs([("CE", +1, 22_600.0), ("CE", -1, 22_850.0)], listed) == [("CE", +1, 22_600.0), ("CE", -1, 22_900.0)]


def test_snap_rejects_collapsed_or_unlisted_structures():
    listed = {"CE": np.array([22_600.0, 22_900.0]), "PE": np.array([22_300.0])}
    assert snap_legs([("CE", +1, 22_600.0), ("CE", -1, 22_650.0)], listed) is None  # both legs land on 22600
    assert snap_legs([("PE", +1, 22_600.0)], {"CE": listed["CE"]}) is None  # no puts listed
    assert snap_legs([("PE", +1, 22_600.0)], {"CE": listed["CE"], "PE": np.array([])}) is None


def test_snap_rejects_legs_that_were_never_apart():
    listed = {"CE": np.array([22_500.0, 22_550.0]), "PE": np.array([22_450.0, 22_500.0])}
    for name in ("debit_spread", "credit_spread", "iron_condor"):
        targets = target_strikes(name, +1, 22_500.0, 0.0)  # a zero predicted move puts both legs on one strike
        assert snap_legs(targets, listed) is None, name


def test_bull_call_spread_payoff():
    legs = [Leg(22_600, "CE", +1, 100.0, 100.0), Leg(22_800, "CE", -1, 40.0, 40.0)]
    p = payoff_profile(legs)
    assert p["net_premium"] == pytest.approx(-60.0) == net_premium(legs)
    assert p["max_loss"] == pytest.approx(60.0)
    assert p["max_profit"] == pytest.approx(140.0)
    assert p["breakevens"] == [22_660.0]


def test_iron_condor_payoff_has_two_breakevens_and_capped_loss():
    legs = [
        Leg(22_750, "CE", -1, 30.0), Leg(22_950, "CE", +1, 10.0),
        Leg(22_450, "PE", -1, 30.0), Leg(22_250, "PE", +1, 10.0),
    ]
    p = payoff_profile(legs)
    assert p["max_profit"] == pytest.approx(40.0)
    assert p["max_loss"] == pytest.approx(160.0)
    assert p["breakevens"] == [22_410.0, 22_790.0]


def test_naked_and_long_options_have_open_ended_payoffs():
    long_call = payoff_profile([Leg(22_600, "CE", +1, 120.0, 120.0)])
    assert long_call["max_profit"] == float("inf") and long_call["max_loss"] == pytest.approx(120.0)
    assert long_call["breakevens"] == [22_720.0]
    assert payoff_profile([Leg(22_600, "CE", -1, 120.0, 120.0)])["max_loss"] == float("inf")


@pytest.mark.parametrize(
    "p_up, edge, action, bias, structure",
    [
        (0.55, 0.0, "TRADE", +1, "debit_spread"),
        (0.60, None, "TRADE", +1, "debit_spread"),
        (0.45, 0.0, "TRADE", -1, "debit_spread"),
        (0.50, 0.60, "TRADE", 0, "iron_condor"),
        (0.50, 0.59, "NO TRADE", 0, None),
        (0.52, float("nan"), "NO TRADE", 0, None),
        (0.50, None, "NO TRADE", 0, None),
    ],
)
def test_decision_rule(p_up, edge, action, bias, structure):
    d = decide(p_up, edge)
    assert (d.action, d.bias, d.structure) == (action, bias, structure)

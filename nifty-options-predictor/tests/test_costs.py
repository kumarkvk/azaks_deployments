from datetime import date

import pytest

from niftypred.costs import CostModel, Leg

DAY = date(2025, 1, 2)  # STT 0.10% on option premium (sell side) since 2024-10-01


def test_stt_schedule_changes_on_effective_dates():
    cm = CostModel()
    assert cm.stt_rate(date(2023, 3, 31)) == pytest.approx(0.0005)
    assert cm.stt_rate(date(2023, 4, 1)) == pytest.approx(0.000625)
    assert cm.stt_rate(date(2024, 9, 30)) == pytest.approx(0.000625)
    assert cm.stt_rate(date(2024, 10, 1)) == pytest.approx(0.001)
    assert cm.stt_rate(date(2026, 4, 1)) == pytest.approx(0.0015)


def test_stt_is_sell_side_and_stamp_duty_is_buy_side():
    cm = CostModel()
    buy, sell = cm.order_cost(+1, 100.0, 65, DAY), cm.order_cost(-1, 100.0, 65, DAY)
    assert buy["stt"] == 0 and buy["stamp"] == pytest.approx(0.00003 * 100 * 65)
    assert sell["stamp"] == 0 and sell["stt"] == pytest.approx(0.001 * 100 * 65)


def test_flat_brokerage_does_not_scale_with_turnover():
    cm = CostModel()
    assert cm.order_cost(+1, 5.0, 65, DAY)["brokerage"] == 20.0
    assert cm.order_cost(+1, 500.0, 65, DAY)["brokerage"] == 20.0


def test_brokerage_cap_applies_to_tiny_orders():
    cm = CostModel(brokerage_cap_rate=0.0003)
    assert cm.order_cost(+1, 5.0, 65, DAY)["brokerage"] == pytest.approx(0.0003 * 5 * 65)


def test_gst_applies_to_brokerage_exchange_and_sebi_only():
    c = CostModel().order_cost(-1, 100.0, 65, DAY)
    assert c["gst"] == pytest.approx(0.18 * (c["brokerage"] + c["exchange"] + c["sebi"]))


def test_unfilled_zero_price_order_pays_no_brokerage_or_stt():
    c = CostModel().order_cost(-1, 0.0, 65, DAY)
    assert c["brokerage"] == 0 and c["stt"] == 0


def test_default_charges_for_a_single_order_match_hand_computed_values():
    cm = CostModel()  # turnover is Rs 6,500; exchange 0.03503%, SEBI Rs 10 per crore, stamp 0.003%, GST 18%
    gst = 0.18 * (20.0 + 2.27695 + 0.0065)
    assert cm.order_cost(+1, 100.0, 65, DAY) == pytest.approx(
        {"brokerage": 20.0, "stt": 0.0, "exchange": 2.27695, "sebi": 0.0065, "stamp": 0.195, "gst": gst, "slippage": 32.5}
    )
    assert cm.order_cost(-1, 100.0, 65, DAY) == pytest.approx(
        {"brokerage": 20.0, "stt": 6.5, "exchange": 2.27695, "sebi": 0.0065, "stamp": 0.0, "gst": gst, "slippage": 32.5}
    )


def test_round_trip_sums_every_order():
    legs = [Leg(22_600, "CE", +1, 100.0, 140.0), Leg(22_800, "CE", -1, 40.0, 70.0)]
    rt = CostModel().round_trip(legs, 65, DAY, date(2025, 1, 3))
    assert rt["brokerage"] == pytest.approx(4 * 20.0)
    assert rt["slippage"] == pytest.approx(4 * 0.5 * 65)
    # sells: closing the long leg at 140 and opening the short leg at 40
    assert rt["stt"] == pytest.approx(0.001 * 65 * (140.0 + 40.0))
    assert rt["total"] == pytest.approx(sum(v for k, v in rt.items() if k != "total"))

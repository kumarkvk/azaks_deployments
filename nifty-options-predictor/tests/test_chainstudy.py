import warnings

import numpy as np
import pandas as pd
import pytest
from scipy.signal import lfilter
from scipy.stats import spearmanr

from niftypred import chainstudy as S
from helpers import RATE, option_frame

# --------------------------------------------------------------------------- circular-shift permutation test


def _ar1(rng, n, phi):
    return lfilter([1.0], [1.0, -phi], rng.normal(size=n))


def test_circular_shift_rho_is_spearman_and_family_p_is_not_below_the_top_feature_p():
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"a": rng.normal(size=200), "b": rng.normal(size=200)})
    y = pd.Series(0.3 * X["a"] + rng.normal(size=200))
    table, p_family = S.circular_shift_test(X, y, n_perm=200)
    for col in X:
        assert table.loc[col, "spearman_rho"] == pytest.approx(spearmanr(X[col], y)[0])
    assert list(table.columns) == ["n", "spearman_rho", "p_value"]
    # the max-statistic p-value can only be more conservative than the p-value of the strongest feature
    assert p_family >= table.loc[table["spearman_rho"].abs().idxmax(), "p_value"]


def test_circular_shift_drops_rows_with_missing_values():
    rng = np.random.default_rng(2)
    X = pd.DataFrame(rng.normal(size=(200, 2)), columns=["a", "b"])
    y = pd.Series(rng.normal(size=200))
    X.loc[:9, "a"] = np.nan
    y.iloc[100:105] = np.nan
    table, _ = S.circular_shift_test(X, y, n_perm=100)
    keep = X.notna().all(axis=1) & y.notna()
    assert (table["n"] == 185).all()
    assert table.loc["b", "spearman_rho"] == pytest.approx(spearmanr(X.loc[keep, "b"], y[keep])[0])


def test_circular_shift_finds_a_planted_signal_and_not_the_noise():
    rng = np.random.default_rng(3)
    X = pd.DataFrame(rng.normal(size=(400, 3)), columns=["signal", "noise1", "noise2"])
    y = pd.Series(0.5 * X["signal"] + rng.normal(size=400))
    table, p_family = S.circular_shift_test(X, y, n_perm=500)
    assert p_family < 0.01 and table.loc["signal", "p_value"] < 0.01
    assert table.loc[["noise1", "noise2"], "p_value"].min() > 0.01


def test_circular_shift_family_test_has_the_right_size_on_independent_data():
    rejections = 0
    for seed in range(100):
        rng = np.random.default_rng(500 + seed)
        X = pd.DataFrame(rng.normal(size=(300, 4)), columns=list("abcd"))
        _, p_family = S.circular_shift_test(X, pd.Series(rng.normal(size=300)), n_perm=200)
        rejections += p_family < 0.05
    assert rejections / 100 < 0.12  # nominal 5%


def test_circular_shift_survives_persistent_series_where_the_naive_test_does_not():
    circular, naive = 0, 0
    for seed in range(60):
        rng = np.random.default_rng(900 + seed)
        X = pd.DataFrame({c: _ar1(rng, 300, 0.9) for c in "abcd"})
        y = pd.Series(_ar1(rng, 300, 0.9))  # independent of X, but both drift slowly
        _, p_family = S.circular_shift_test(X, y, n_perm=200)
        circular += p_family < 0.05
        naive += min(spearmanr(X[c], y)[1] for c in X) < 0.05
    assert naive / 60 > 0.5  # an ordinary p-value is fooled by autocorrelation
    assert circular / 60 < 0.15


def test_circular_shift_leaves_a_constant_feature_undefined_instead_of_significant():
    rng = np.random.default_rng(4)
    X = pd.DataFrame({"noise": rng.normal(size=300), "flat": 1.0})
    y = pd.Series(rng.normal(size=300))
    table, p_family = S.circular_shift_test(X, y, n_perm=500)
    assert np.isnan(table.loc["flat", "spearman_rho"]) and np.isnan(table.loc["flat", "p_value"])
    # NaN comparisons used to count as "exceeds every permutation": p = 1/501, the smallest possible
    solo_table, solo_family = S.circular_shift_test(X[["noise"]], y, n_perm=500)
    assert p_family == pytest.approx(solo_family, abs=2 / 501)
    assert table.loc["noise", "p_value"] == pytest.approx(solo_table.loc["noise", "p_value"], abs=2 / 501)
    assert p_family > 5 / 501 and table.loc["noise", "p_value"] > 5 / 501


def test_circular_shift_with_no_defined_correlation_reports_nan_not_significance():
    rng = np.random.default_rng(5)
    flat = pd.DataFrame({"a": 2.0, "b": -1.0}, index=range(200))
    table, p_family = S.circular_shift_test(flat, pd.Series(rng.normal(size=200)), n_perm=100)
    assert table["spearman_rho"].isna().all() and table["p_value"].isna().all() and np.isnan(p_family)
    X = pd.DataFrame(rng.normal(size=(200, 2)), columns=["a", "b"])
    table, p_family = S.circular_shift_test(X, pd.Series(0.0, index=range(200)), n_perm=100)  # a constant target
    assert table["p_value"].isna().all() and np.isnan(p_family)


def test_circular_shift_leaves_a_constant_feature_undefined_without_a_divide_warning():
    rng = np.random.default_rng(6)
    X = pd.DataFrame({"noise": rng.normal(size=100), "flat": 3.0})
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        table, _ = S.circular_shift_test(X, pd.Series(rng.normal(size=100)), n_perm=50)
    assert np.isnan(table.loc["flat", "spearman_rho"])
    assert not [w for w in caught if "divide" in str(w.message)]


def test_circular_shift_p_values_are_never_zero_even_for_a_perfect_relationship():
    x = np.random.default_rng(8).normal(size=60)
    table, p_family = S.circular_shift_test(pd.DataFrame({"a": x}), pd.Series(x), n_perm=600)
    assert table.loc["a", "spearman_rho"] == pytest.approx(1.0)
    # no admissible shift reproduces the target, so the observed arrangement is the only one at least as extreme
    assert table.loc["a", "p_value"] == pytest.approx(1 / 601)
    assert p_family == pytest.approx(1 / 601)


def test_circular_shift_counts_exact_ties_against_the_feature():
    x = np.tile(np.random.default_rng(9).normal(size=20), 6)  # period 20: shifts of 40, 60 and 80 reproduce the target
    table, p_family = S.circular_shift_test(pd.DataFrame({"a": x}), pd.Series(x), n_perm=2000)
    # 3 of the 78 admissible shifts (21..98) tie with the observed correlation, so p is near 3/78
    assert 0.02 < table.loc["a", "p_value"] < 0.08
    assert 0.02 < p_family < 0.08


def test_circular_shift_keeps_every_shift_at_least_min_shift_from_the_original_alignment(monkeypatch):
    shifts, real_roll = [], np.roll
    monkeypatch.setattr(S.np, "roll", lambda a, s, *args, **kw: shifts.append(s) or real_roll(a, s, *args, **kw))
    rng = np.random.default_rng(10)
    S.circular_shift_test(pd.DataFrame({"a": rng.normal(size=100)}), pd.Series(rng.normal(size=100)), n_perm=500, min_shift=30)
    assert len(shifts) == 500
    assert min(shifts) >= 30 and max(shifts) <= 100 - 30


# --------------------------------------------------------------------------- resampling helpers


def test_block_bootstrap_indices_are_consecutive_runs_inside_the_sample():
    idx = S._block_idx(np.random.default_rng(0), 100, block=21)
    assert len(idx) == 100 and idx.min() >= 0 and idx.max() < 100
    assert (np.diff(idx[:84].reshape(4, 21), axis=1) == 1).all()


def test_block_bootstrap_can_start_a_block_on_every_valid_position_including_the_last():
    rng = np.random.default_rng(0)
    seen = np.zeros(20, dtype=bool)
    for _ in range(200):
        seen[S._block_idx(rng, 20, block=5)] = True
    assert seen.all()  # the final observation is only reachable from the last valid block start


def test_period_stability_layout_and_values():
    rng = np.random.default_rng(1)
    idx = pd.bdate_range("2019-01-01", periods=900)  # runs through 2020
    X = pd.DataFrame({"a": rng.normal(size=900), "b": rng.normal(size=900)}, index=idx)
    y = pd.Series(0.2 * X["a"] + rng.normal(size=900), index=idx)
    t = S.period_stability(X, y, n_chunks=3)

    chunks = list(t.columns[1:4])
    assert t.columns[0] == "all" and t.columns[-1] == "without 2020" and len(t.columns) == 5
    assert all(c.endswith("(n=300)") for c in chunks) and chunks[0].startswith("2019-01..")
    assert t.loc["a", "all"] == pytest.approx(spearmanr(X["a"], y)[0])
    assert t.loc["a", chunks[0]] == pytest.approx(spearmanr(X["a"].iloc[:300], y.iloc[:300])[0])
    keep = idx.year != 2020
    assert t.loc["b", "without 2020"] == pytest.approx(spearmanr(X["b"][keep], y[keep])[0])


def test_paired_gain_of_identical_or_constant_difference_has_a_degenerate_interval():
    x = np.random.default_rng(0).normal(size=200)
    assert S.paired_gain(x, x, n_boot=100) == {"mean": 0.0, "ci_low": 0.0, "ci_high": 0.0}
    g = S.paired_gain(x + 10.0, x, n_boot=100)
    assert (g["mean"], g["ci_low"], g["ci_high"]) == pytest.approx((10.0, 10.0, 10.0))


def test_paired_gain_interval_brackets_the_mean():
    rng = np.random.default_rng(1)
    g = S.paired_gain(rng.normal(5, 20, 400), rng.normal(0, 20, 400), n_boot=500)
    assert g["ci_low"] < g["mean"] < g["ci_high"]


def test_paired_gain_interval_is_the_central_95_percent_of_the_resampled_means():
    a = np.random.default_rng(12).normal(size=400)
    g = S.paired_gain(a, np.zeros(400), block=1, n_boot=20_000)  # block=1 is the ordinary bootstrap: sd(mean) = sd / sqrt(n)
    sd_mean = a.std() / np.sqrt(len(a))
    assert g["ci_high"] - g["ci_low"] == pytest.approx(2 * 1.96 * sd_mean, rel=0.04)
    assert (g["ci_low"] + g["ci_high"]) / 2 == pytest.approx(g["mean"], abs=0.1 * sd_mean)


# --------------------------------------------------------------------------- chain features from option prices


SESSIONS = pd.bdate_range("2025-01-06", periods=40)
EXPIRIES = list(pd.date_range("2025-01-09", periods=12, freq="7D"))  # Thursdays


@pytest.fixture(scope="module")
def spots():
    close = 22_000 * np.exp(np.cumsum(np.random.default_rng(3).normal(0, 0.004, len(SESSIONS))))
    return dict(zip(SESSIONS, close))


@pytest.fixture(scope="module")
def market(spots):
    return pd.DataFrame({"close": pd.Series(spots)})


def test_constant_open_interest_gives_constant_put_call_ratios(spots, market):
    f = S.chain_features(option_frame(spots, EXPIRIES), market)
    assert list(f.columns) == S.CHAIN_FEATURES and list(f.index) == list(SESSIONS)
    assert f["pcr_oi_near"].eq(1.5).all() and f["pcr_oi_all"].eq(1.5).all()
    assert f["pcr_vol_near"].eq(2.0).all()
    assert np.isnan(f["d_pcr_oi_all"].iloc[0]) and f["d_pcr_oi_all"].iloc[1:].abs().max() < 1e-12


def test_pcr_change_is_the_day_over_day_difference(spots, market):
    def growing_puts(d, e, strikes, typ):
        return np.full(len(strikes), 100.0 if typ == "CE" else 100.0 * (1 + 0.01 * SESSIONS.get_loc(d)))

    f = S.chain_features(option_frame(spots, EXPIRIES, oi_fn=growing_puts), market)
    assert f["pcr_oi_all"].iloc[10] == pytest.approx(1.10)
    assert f["d_pcr_oi_all"].iloc[1:].to_numpy() == pytest.approx(0.01)


def test_the_near_put_call_ratio_uses_only_the_first_expiry(spots, market):
    def put_heavy_front(d, e, strikes, typ):
        front = e == min(x for x in EXPIRIES if x > d)
        return np.full(len(strikes), 300.0 if typ == "PE" and front else 100.0)

    f = S.chain_features(option_frame(spots, EXPIRIES, oi_fn=put_heavy_front), market)
    assert f["pcr_oi_near"].to_numpy() == pytest.approx(3.0)
    assert ((f["pcr_oi_all"] > 1.0) & (f["pcr_oi_all"] < 3.0)).all()  # the later expiries dilute the all-expiry ratio


def test_skew_feature_is_the_put_minus_call_iv_gap_at_three_percent(spots, market):
    s = 0.10
    f = S.chain_features(option_frame(spots, EXPIRIES, skew=s), market)
    for d in f.index:
        expiry = min(e for e in EXPIRIES if (e - d).days >= 7)  # first expiry at least a week out
        fwd = spots[d] * np.exp(RATE * (expiry - d).days / 365)
        k_put, k_call = (round(x / 50) * 50 for x in (0.97 * fwd, 1.03 * fwd))
        assert f.loc[d, "skew3"] == pytest.approx(s * np.log(k_call / k_put), abs=3e-4), d
    assert (f["skew3"] > 0).all()


def test_skew_uses_the_first_expiry_at_least_a_full_week_away():
    d = pd.Timestamp("2025-01-09")
    spots = {d: 22_500.0}
    expiries_and_skews = [(d + pd.Timedelta(days=6), 0.50), (d + pd.Timedelta(days=7), 0.10), (d + pd.Timedelta(days=14), 0.30)]
    opts = pd.concat([option_frame(spots, [e], skew=s) for e, s in expiries_and_skews], ignore_index=True)
    f = S.chain_features(opts, pd.DataFrame({"close": pd.Series(spots)}))
    fwd = 22_500.0 * np.exp(RATE * 7 / 365)
    k_put, k_call = (round(x / 50) * 50 for x in (0.97 * fwd, 1.03 * fwd))
    # six days is too close and fourteen is not the first choice: only the seven-day expiry's 0.10 skew may show
    assert f.loc[d, "skew3"] == pytest.approx(0.10 * np.log(k_call / k_put), abs=3e-4)


def test_a_strike_exactly_at_spot_is_neither_the_call_wall_nor_the_put_wall():
    spots = {d: 22_500.0 for d in SESSIONS[:5]}

    def oi(d, e, strikes, typ):
        out = np.full(len(strikes), 100.0)
        out[np.isclose(strikes, 22_500.0)] = 10_000.0  # the biggest position of all sits exactly at spot
        out[np.isclose(strikes, 22_600.0 if typ == "CE" else 22_400.0)] = 500.0
        return out

    f = S.chain_features(option_frame(spots, EXPIRIES, oi_fn=oi), pd.DataFrame({"close": pd.Series(spots)}))
    assert f["call_wall_dist"].to_numpy() == pytest.approx(100 / 22_500)
    assert f["put_wall_dist"].to_numpy() == pytest.approx(100 / 22_500)


def test_oi_wall_distances_locate_the_open_interest_spikes(spots, market):
    def spike(d, e, strikes, typ):
        oi = np.full(len(strikes), 100.0)
        oi[np.argmin(np.abs(strikes - spots[d] * (1.02 if typ == "CE" else 0.98)))] = 10_000.0
        return oi

    f = S.chain_features(option_frame(spots, EXPIRIES, oi_fn=spike), market)
    assert (f["call_wall_dist"] - 0.02).abs().max() < 0.0013  # within half a strike step
    assert (f["put_wall_dist"] - 0.02).abs().max() < 0.0013


def test_max_pain_sits_near_spot_when_open_interest_is_symmetric(spots, market):
    f = S.chain_features(option_frame(spots, EXPIRIES, oi=(100.0, 100.0)), market)
    assert f["maxpain_dist"].abs().max() < 0.005


def test_oi_build_up_matches_an_independent_recomputation(spots, market):
    opts = option_frame(spots, EXPIRIES)
    f = S.chain_features(opts, market)
    live = opts[opts["expiry"] > opts["date"]]
    d_oi = live.groupby("date")["oi"].sum().pct_change()
    expected = d_oi * np.sign(np.log(market["close"] / market["close"].shift(1)))
    pd.testing.assert_series_equal(f["d_oi_pct"], d_oi, check_names=False, check_freq=False)
    pd.testing.assert_series_equal(f["buildup"], expected, check_names=False, check_freq=False)


def test_chain_features_ignore_sessions_after_the_one_being_described(spots, market):
    opts = option_frame(spots, EXPIRIES, skew=0.05)
    full = S.chain_features(opts, market)
    k = 25
    cut = S.chain_features(opts[opts["date"] <= SESSIONS[k - 1]], market.iloc[:k])
    pd.testing.assert_frame_equal(cut, full.iloc[:k])


# --------------------------------------------------------------------------- incremental value of the chain features


def test_incremental_value_credits_a_signal_that_only_the_chain_features_carry():
    rng = np.random.default_rng(4)
    n = 500
    idx = pd.bdate_range("2021-01-01", periods=n)
    price_X = pd.DataFrame(rng.normal(size=(n, 3)), columns=["p1", "p2", "p3"], index=idx)
    chain_X = pd.DataFrame(rng.normal(size=(n, 2)), columns=["c1", "c2"], index=idx)
    y = pd.Series((1.5 * chain_X["c1"] + rng.normal(size=n) > 0).astype(float), index=idx)

    table, gain, probs = S.incremental_value(price_X, y, chain_X, min_train=150, n_boot=50)
    assert list(table.index) == ["price + VIX only", "price + VIX + chain"]
    assert list(table.columns) == ["n", "accuracy", "baseline_accuracy", "auc", "brier_skill_vs_prior"]
    assert list(probs.columns) == ["p_base", "p_full"] and len(probs) == table["n"].iloc[0] == table["n"].iloc[1]
    assert gain["auc_gain"] > 0.1
    assert gain["auc_gain"] == pytest.approx(table["auc"].iloc[1] - table["auc"].iloc[0])
    assert gain["ci_low"] < gain["auc_gain"] < gain["ci_high"]  # the interval is for the gain, not its negative


def test_incremental_value_reports_no_gain_when_the_extra_features_are_noise():
    rng = np.random.default_rng(5)
    n = 500
    idx = pd.bdate_range("2021-01-01", periods=n)
    price_X = pd.DataFrame(rng.normal(size=(n, 3)), columns=["p1", "p2", "p3"], index=idx)
    chain_X = pd.DataFrame(rng.normal(size=(n, 2)), columns=["c1", "c2"], index=idx)
    y = pd.Series((price_X["p1"] + rng.normal(size=n) > 0).astype(float), index=idx)

    _, gain, _ = S.incremental_value(price_X, y, chain_X, min_train=150, n_boot=50)
    assert abs(gain["auc_gain"]) < 0.1

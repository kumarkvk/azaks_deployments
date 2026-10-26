import numpy as np
import pandas as pd
import pytest
from scipy import stats

from niftypred import features as F
from niftypred import models as M

# --------------------------------------------------------------------------- features and targets


def test_features_at_row_t_do_not_depend_on_later_rows(market):
    full = F.build_features(market)
    pd.testing.assert_frame_equal(F.build_features(market.iloc[:300]), full.iloc[:300], check_freq=False)


@pytest.mark.parametrize("h", [1, 5])
def test_targets_look_exactly_h_sessions_ahead(market, h):
    t = F.build_targets(market, h)
    c = market["close"].to_numpy()
    assert t["fwd_ret"].iloc[10] == pytest.approx(np.log(c[10 + h] / c[10]))
    assert t["fwd_ret"].iloc[-h:].isna().all() and t["fwd_ret"].iloc[:-h].notna().all()
    assert t["up"].iloc[-h:].isna().all()  # an unknown outcome is NaN, never a silent 0
    assert set(t["up"].dropna().unique()) <= {0.0, 1.0}
    assert t["fwd_var1"].iloc[10] == pytest.approx(F.day_variance(market).iloc[11])


def test_prepare_dataset_returns_complete_aligned_rows(market):
    X, T = F.prepare_dataset(market)
    assert X.notna().all().all()
    assert X.index.equals(T.index)
    assert len(X) <= len(market) - 199  # the 200-session SMA alone needs 200 bars


def _bars(closes, vix=15.0):
    """Hand-made bars: each open is the previous close and the range is 0.1% either side of the close."""
    c = np.asarray(closes, dtype=float)
    idx = pd.bdate_range("2023-01-02", periods=len(c))
    return pd.DataFrame({"open": np.r_[c[0], c[:-1]], "high": c * 1.001, "low": c * 0.999, "close": c, "vix": vix}, index=idx)


@pytest.mark.parametrize("t", [260, 333, 419])
def test_features_match_their_textbook_definitions(market, t):
    f = F.build_features(market).iloc[t]
    o, h, lo, c, v = (market[k].to_numpy() for k in ("open", "high", "low", "close", "vix"))
    r1 = np.r_[np.nan, np.log(c[1:] / c[:-1])]
    gap = np.r_[np.nan, np.log(o[1:] / c[:-1])]
    dv = np.maximum(gap**2 + np.log(h / lo) ** 2 / (4 * np.log(2)), 1e-8)
    lv = np.log(v[max(0, t - 251) : t + 1])
    want = {
        "gap": gap[t],
        "intraday": np.log(c[t] / o[t]),
        "range_pct": (h[t] - lo[t]) / c[t],
        "close_pos": (c[t] - lo[t]) / (h[t] - lo[t]),
        **{f"ret_{n}": np.log(c[t] / c[t - n]) for n in (1, 2, 3, 5, 10, 21, 63)},
        **{f"dist_sma{n}": np.log(c[t] / c[t - n + 1 : t + 1].mean()) for n in (20, 50, 200)},
        "bb_pctb": (c[t] - c[t - 19 : t + 1].mean()) / (2 * c[t - 19 : t + 1].std(ddof=1)),
        "dd_252": c[t] / c[max(0, t - 251) : t + 1].max() - 1,
        **{f"rv_{n}": r1[t - n + 1 : t + 1].std(ddof=1) * np.sqrt(252) for n in (5, 10, 21)},
        "rv_day_5": np.sqrt(dv[t - 4 : t + 1].mean() * 252),
        "rv_day_21": np.sqrt(dv[t - 20 : t + 1].mean() * 252),
        "vix": v[t],
        "vix_chg_1": np.log(v[t] / v[t - 1]),
        "vix_chg_5": np.log(v[t] / v[t - 5]),
        "vix_z252": (lv[-1] - lv.mean()) / lv.std(ddof=1),
        "ret1_vs_implied": r1[t] / (v[t] / 100 / np.sqrt(252)),
    }
    want["vix_minus_rv21"] = v[t] / 100 - want["rv_21"]
    for name, expected in want.items():
        assert f[name] == pytest.approx(expected), name
    assert f["dd_252"] <= 0


def test_rsi_follows_wilders_smoothing(market):
    d = np.diff(market["close"].to_numpy())
    gain, loss = np.maximum(d, 0), np.maximum(-d, 0)
    avg_gain, avg_loss, want = gain[0], loss[0], {}
    for j in range(1, len(d)):  # d[j] is the move into row j + 1
        avg_gain = avg_gain * 13 / 14 + gain[j] / 14
        avg_loss = avg_loss * 13 / 14 + loss[j] / 14
        want[j + 1] = 100 - 100 / (1 + avg_gain / avg_loss)
    rsi = F.rsi(market["close"], 14)
    for row in (20, 100, 300, 419):
        assert rsi.iloc[row] == pytest.approx(want[row])
    assert rsi.iloc[:13].isna().all()


def test_rsi_saturates_at_the_extremes():
    assert F.rsi(pd.Series(np.arange(1.0, 41.0)), 14).iloc[-1] == 100.0
    assert F.rsi(pd.Series(np.arange(40.0, 0.0, -1.0)), 14).iloc[-1] == 0.0


def test_streak_counts_consecutive_closes_in_one_direction_and_caps_at_six():
    moves = [1] * 8 + [-1] * 3 + [0] + [1] * 2 + [-1] * 8
    streak = F.build_features(_bars(100 + np.cumsum([0, *moves])))["streak"].tolist()
    want, run = [], 0
    for s in [0, *moves]:  # the first row has no return
        run = 0 if s == 0 else (run + s if run * s > 0 else s)
        want.append(max(-6, min(6, run)))
    assert streak == want
    assert max(want) == 6 and min(want) == -6


def test_day_of_week_dummies_are_one_hot_with_monday_first(market):
    f = F.build_features(market)
    dummies = f[[f"dow_{d}" for d in range(5)]].to_numpy()
    assert (dummies.sum(axis=1) == 1).all()
    assert dummies.argmax(axis=1).tolist() == market.index.dayofweek.tolist()
    assert f.loc["2022-01-05", "dow_2"] == 1.0  # a Wednesday


def test_close_position_is_undefined_for_a_zero_range_bar():
    m = _bars([100.0, 101.0, 102.0, 103.0])
    m.loc[m.index[2], ["open", "high", "low", "close"]] = [102.0, 102.0, 102.0, 102.5]  # high == low, stray close tick
    pos = F.build_features(m)["close_pos"]
    assert np.isnan(pos.iloc[2])
    assert pos.drop(m.index[2]).tolist() == pytest.approx([0.5, 0.5, 0.5])


def test_day_variance_is_gap_squared_plus_parkinson_range_variance():
    m = _bars([100.0, 102.0, 101.0])
    m.loc[m.index[1], ["open", "high", "low"]] = [101.0, 103.0, 100.5]
    dv = F.day_variance(m)
    assert np.isnan(dv.iloc[0])  # no previous close, so no overnight gap
    assert dv.iloc[1] == pytest.approx(np.log(101.0 / 100.0) ** 2 + np.log(103.0 / 100.5) ** 2 / (4 * np.log(2)))


def test_day_variance_never_reaches_zero():
    m = _bars([100.0, 100.0, 100.0])
    m.loc[m.index[1], ["open", "high", "low"]] = 100.0  # no gap and no range
    assert F.day_variance(m).iloc[1] == 1e-8


def test_an_unchanged_close_is_not_an_up_move():
    up = F.build_targets(_bars([100.0, 100.0, 101.0, 100.5]), horizon=1)["up"]
    assert up.iloc[:3].tolist() == [0.0, 1.0, 0.0] and np.isnan(up.iloc[3])


# --------------------------------------------------------------------------- walk-forward direction


def _spy(log):
    class Spy:
        """Column 0 of X carries the row number, so each fit/predict pair reveals which rows it saw."""

        def fit(self, X, y):
            self.newest = X[-1, 0]
            return self

        def predict_proba(self, X):
            log.append((self.newest, X[0, 0]))
            return np.full((len(X), 2), 0.5)

    return Spy


@pytest.mark.parametrize("horizon", [1, 5])
def test_walk_forward_trains_only_on_targets_realised_by_the_scoring_row(horizon):
    n = 200
    X = pd.DataFrame({"i": np.arange(n, dtype=float)})
    y = pd.Series(np.tile([0.0, 1.0], n // 2))
    log: list = []
    out = M.walk_forward_direction(X, y, horizon=horizon, min_train=60, retrain_every=10, factories={"spy": _spy(log)})
    assert len(log) == (n - 60) // 10
    for newest_train_row, first_scored_row in log:
        # the row-j target is known only at the close of row j+horizon
        assert newest_train_row + horizon == first_scored_row
    assert out["spy"].iloc[:60].isna().all() and out["spy"].iloc[60:].notna().all()


class _Const:
    """A model that always forecasts P(up) = p."""

    def __init__(self, p):
        self.p = p

    def fit(self, X, y):
        return self

    def predict_proba(self, X):
        return np.tile([1 - self.p, self.p], (len(X), 1))


def test_walk_forward_ensemble_is_the_mean_of_the_models():
    X = pd.DataFrame({"i": np.arange(120.0)})
    y = pd.Series(np.tile([0.0, 1.0], 60))
    out = M.walk_forward_direction(X, y, min_train=60, factories={"a": lambda: _Const(0.3), "b": lambda: _Const(0.7)})
    assert list(out.columns) == ["a", "b", "ensemble"]
    assert out["ensemble"].iloc[60:].eq(0.5).all()


def test_walk_forward_ensemble_is_unscored_when_any_model_has_no_forecast():
    X = pd.DataFrame({"i": np.arange(120.0)})
    y = pd.Series(np.tile([0.0, 1.0], 60))
    out = M.walk_forward_direction(X, y, min_train=60, factories={"a": lambda: _Const(0.3), "b": lambda: _Const(np.nan)})
    assert out["a"].iloc[60:].eq(0.3).all()
    assert out["ensemble"].isna().all()  # never a silent average over fewer models


def test_walk_forward_leaves_rows_unscored_when_the_training_labels_are_one_class():
    X = pd.DataFrame({"i": np.arange(120.0)})
    out = M.walk_forward_direction(X, pd.Series(np.zeros(120)), min_train=60, factories={"spy": _spy([])})
    assert out["ensemble"].isna().all()


def test_flipping_future_labels_cannot_change_earlier_predictions():
    rng = np.random.default_rng(1)
    n, min_train, every, cut = 300, 120, 20, 200
    X = pd.DataFrame(rng.normal(size=(n, 4)), columns=list("abcd"))
    y = pd.Series((X["a"] + rng.normal(size=n) > 0).astype(float))
    flipped = y.copy()
    flipped.iloc[cut:] = 1.0 - flipped.iloc[cut:]

    a = M.walk_forward_direction(X, y, min_train=min_train, retrain_every=every)
    b = M.walk_forward_direction(X, flipped, min_train=min_train, retrain_every=every)

    first_affected = cut + every  # first retraining block whose training rows reach a flipped label
    pd.testing.assert_frame_equal(a.iloc[:first_affected], b.iloc[:first_affected])
    assert not np.allclose(a["ensemble"].iloc[first_affected:], b["ensemble"].iloc[first_affected:])


def test_fit_latest_trains_on_known_targets_and_scores_the_newest_row():
    seen: dict = {}

    class Spy:
        def fit(self, X, y):
            seen["n"], seen["y"] = len(y), y.copy()
            return self

        def predict_proba(self, X):
            seen["x"] = X.copy()
            return np.tile([0.3, 0.7], (len(X), 1))

    X = pd.DataFrame({"i": np.arange(10.0)})
    y = pd.Series([0.0, 1.0] * 4 + [np.nan, np.nan])
    probs = M.fit_latest(X, y, {"spy": Spy})
    assert probs == {"spy": pytest.approx(0.7), "ensemble": pytest.approx(0.7)}
    assert seen["n"] == 8 and set(seen["y"]) == {0, 1}
    assert seen["x"].tolist() == [[9.0]]


def test_prior_forecast_uses_only_realised_outcomes():
    y = pd.Series([1.0, 0.0, 1.0, 1.0, 0.0])
    p = M.prior_forecast(y, horizon=1)
    assert np.isnan(p.iloc[0])
    assert p.iloc[1:].tolist() == pytest.approx([1.0, 0.5, 2 / 3, 0.75])


# --------------------------------------------------------------------------- direction metrics


def test_direction_metrics_for_a_perfect_forecaster():
    y = pd.Series([1, 0, 1, 1, 0, 1, 0, 1, 1, 1] * 10, dtype=float)
    prior = pd.Series(y.expanding().mean().shift(1))
    m = M.direction_metrics(y.copy(), y, prior)
    assert m["accuracy"] == 1.0 and m["auc"] == 1.0 and m["brier"] == 0.0
    assert m["baseline_accuracy"] == pytest.approx(0.7)
    assert m["accuracy_p_value"] < 1e-6 and m["auc_p_value"] < 1e-6
    assert m["brier_skill_vs_prior"] == pytest.approx(1.0)


def test_direction_metrics_for_an_uninformative_forecaster():
    rng = np.random.default_rng(0)
    y = pd.Series(rng.integers(0, 2, 2000).astype(float))
    p = pd.Series(rng.uniform(0.3, 0.7, 2000))
    m = M.direction_metrics(p, y)
    assert 0.45 < m["auc"] < 0.55
    assert m["auc_p_value"] > 0.01
    assert "brier_skill_vs_prior" not in m


def test_direction_metrics_ignore_rows_without_a_forecast_or_outcome():
    y = pd.Series([1.0, 0.0, np.nan, 1.0])
    p = pd.Series([0.9, 0.1, 0.5, np.nan])
    assert M.direction_metrics(p, y)["n"] == 2


def test_direction_metrics_treat_a_forecast_of_exactly_one_half_as_a_down_call():
    y = pd.Series([0.0, 0.0, 1.0, 0.0])
    assert M.direction_metrics(pd.Series([0.5] * 4), y)["accuracy"] == 0.75


def test_direction_auc_p_value_is_the_mann_whitney_normal_approximation():
    rng = np.random.default_rng(5)
    n = 60
    y = pd.Series((rng.uniform(size=n) < 0.5).astype(float))
    p = pd.Series(0.5 + 0.1 * (y - 0.5) + rng.normal(0, 0.1, n))  # continuous, so no ties
    u = stats.mannwhitneyu(p[y == 1], p[y == 0], alternative="greater", method="asymptotic", use_continuity=False)
    got = M.direction_metrics(p, y)
    assert got["auc"] == pytest.approx(u.statistic / ((y == 1).sum() * (y == 0).sum()))
    assert got["auc_p_value"] == pytest.approx(u.pvalue, rel=1e-9)


def test_bucket_table_is_monotone_in_forecast_and_covers_all_rows():
    rng = np.random.default_rng(2)
    p = pd.Series(rng.uniform(0.2, 0.8, 500))
    y = pd.Series((rng.uniform(size=500) < p).astype(float))
    t = M.bucket_table(p, pd.Series(rng.normal(0, 0.01, 500)), y, q=5)
    assert t.index.tolist() == [1, 2, 3, 4, 5]  # numbered from 1, lowest forecasts first
    assert t["n"].sum() == 500
    assert t["avg_p"].is_monotonic_increasing
    assert t["actual_up_rate"].iloc[-1] > t["actual_up_rate"].iloc[0]


def test_index_strategy_stats_follow_the_sign_of_the_forecast():
    p = pd.Series([0.6, 0.4, 0.7])
    r = pd.Series([0.01, -0.02, 0.03])
    s = M.index_strategy_stats(p, r)
    assert s["long_short_mean_bps"] == pytest.approx(200.0)  # +1%, +2%, +3%
    assert s["buy_hold_mean_bps"] == pytest.approx(1e4 * 0.02 / 3)
    assert s["pct_long"] == pytest.approx(2 / 3)


def test_index_strategy_sharpe_is_annualised_by_the_holding_period():
    p = pd.Series([0.6, 0.4, 0.7, 0.55])
    r = pd.Series([0.01, -0.02, 0.03, 0.005])
    s = M.index_strategy_stats(p, r, horizon=5)
    strat = np.array([0.01, 0.02, 0.03, 0.005])  # long, short, long, long
    per_year = np.sqrt(252 / 5)  # one non-overlapping 5-session trade every 5 sessions
    assert s["long_short_sharpe"] == pytest.approx(strat.mean() / strat.std(ddof=1) * per_year)
    assert s["buy_hold_sharpe"] == pytest.approx(r.mean() / r.std(ddof=1) * per_year)


# --------------------------------------------------------------------------- volatility


def test_walk_forward_vol_columns_and_warmup(market):
    fc = M.walk_forward_vol(market, min_train=150)
    assert list(fc.columns) == ["var_har", "var_vix_only", "var_vix_raw", "realized_var"]
    assert fc["var_har"].iloc[:150].isna().all() and fc["var_har"].iloc[150:].gt(0).all()
    assert fc["var_vix_raw"].gt(0).all()


def test_vol_forecasts_ignore_rows_after_the_forecast_date(market):
    base = M.walk_forward_vol(market, min_train=150)
    cols = ["var_har", "var_vix_only", "var_vix_raw"]  # realized_var is a forward-looking target by design
    # 22 consecutive cut-offs hit every alignment with the 21-row retraining blocks, including the one where the first
    # row scored by a block is the row just before the cut (its own next-day target must not be in its training set)
    for cut in range(300, 322):
        rewritten = market.copy()
        rewritten.iloc[cut:] = rewritten.iloc[cut:] * 1.5
        other = M.walk_forward_vol(rewritten, min_train=150)
        before = base.index < market.index[cut]
        pd.testing.assert_frame_equal(base.loc[before, cols], other.loc[before, cols], obj=f"forecasts before cut {cut}")
        assert not np.allclose(base.loc[~before, "var_har"].dropna(), other.loc[~before, "var_har"].dropna())


def test_har_design_columns_are_log_variance_averages_and_log_implied_variance(market):
    d = M.har_design(market)
    dv = F.day_variance(market).to_numpy()
    for t in (40, 300):
        assert d["lv1"].iloc[t] == pytest.approx(np.log(dv[t]))
        assert d["lv5"].iloc[t] == pytest.approx(np.log(dv[t - 4 : t + 1].mean()))
        assert d["lv21"].iloc[t] == pytest.approx(np.log(dv[t - 20 : t + 1].mean()))
        assert d["lvix"].iloc[t] == pytest.approx(np.log((market["vix"].iloc[t] / 100) ** 2 / 252))
    assert d["lv21"].iloc[:21].isna().all() and d["lv21"].iloc[21:].notna().all()  # dv[0] needs a prior close


def test_raw_vix_forecast_is_the_implied_daily_variance_and_realized_is_the_next_day(market):
    fc = M.walk_forward_vol(market, min_train=150)
    vix = market["vix"].reindex(fc.index)
    pd.testing.assert_series_equal(fc["var_vix_raw"], (vix / 100) ** 2 / 252, check_names=False)
    pd.testing.assert_series_equal(
        fc["realized_var"], F.day_variance(market).shift(-1).reindex(fc.index), check_names=False
    )


def test_fit_vol_latest_is_log_variance_ols_with_duan_smearing(market):
    r = M.fit_vol_latest(market)
    d = M.har_design(market)
    y = np.log(F.day_variance(market).shift(-1))
    known = d.notna().all(axis=1) & y.notna()
    A = np.column_stack([np.ones(known.sum()), d.loc[known].to_numpy()])
    beta = np.linalg.lstsq(A, y[known].to_numpy(), rcond=None)[0]
    resid = y[known].to_numpy() - A @ beta
    smear = np.mean(np.exp(resid))
    assert smear > 1.1 and abs(smear - np.mean(np.exp(-resid))) > 0.02 * smear  # the residual sign matters here
    assert r["smear"] == pytest.approx(smear)
    assert list(r["coef"].values()) == pytest.approx(beta)
    assert r["var"] == pytest.approx(np.exp(np.r_[1.0, d.iloc[-1].to_numpy()] @ beta) * smear)


def test_fit_vol_latest_reports_consistent_units(market):
    r = M.fit_vol_latest(market)
    assert r["var"] > 0
    assert r["daily_sigma"] == pytest.approx(np.sqrt(r["var"]))
    assert r["annualised_vol"] == pytest.approx(np.sqrt(r["var"] * 252))
    assert set(r["coef"]) == {"const", "lv1", "lv5", "lv21", "lvix"}


def test_vol_metrics_score_a_perfect_forecast_as_zero_loss():
    realized = pd.Series(np.linspace(1e-4, 4e-4, 50))
    fc = pd.DataFrame({"var_har": realized, "var_vix_only": 2 * realized, "var_vix_raw": realized, "realized_var": realized})
    vm = M.vol_metrics(fc)
    assert vm.loc["var_har", "qlike"] == pytest.approx(0.0, abs=1e-12)
    assert vm.loc["var_vix_only", "qlike"] == pytest.approx(0.5 - np.log(0.5) - 1)  # realized / forecast = 0.5


def _vol_inputs(n=400, seed=3):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2022-01-03", periods=n)
    vix = pd.Series(15 + rng.normal(0, 2, n), index=idx)
    var = pd.Series(np.exp(rng.normal(np.log(1e-4), 0.3, n)), index=idx)
    return vix, var


def test_live_edge_matches_the_backtest_edge_when_there_are_no_ties():
    vix, var = _vol_inputs()
    edge = M.vol_edge(vix, var)
    ratio = edge["implied_over_forecast"]
    for t in (260, 300, 399):
        assert M.live_edge_pct(ratio.iloc[t], ratio.iloc[:t]) == pytest.approx(edge["edge_pct"].iloc[t])


def test_live_edge_needs_enough_history_and_a_finite_ratio():
    past = pd.Series(np.linspace(0.5, 1.5, 200))
    assert np.isnan(M.live_edge_pct(1.0, past.iloc[:124]))
    assert np.isfinite(M.live_edge_pct(1.0, past.iloc[:125]))
    assert np.isnan(M.live_edge_pct(np.nan, past))


def test_live_edge_only_ranks_against_the_trailing_window():
    past = pd.Series([100.0] * 100 + [0.0] * 251)
    assert M.live_edge_pct(1.0, past) == pytest.approx(1.0)  # older, larger values fall outside the window
    assert M.live_edge_pct(-1.0, past) == pytest.approx(1 / 252)


def test_live_edge_counts_past_values_equal_to_today_as_not_above_it():
    past = pd.Series(np.repeat([1.0, 2.0, 2.0, 3.0], 40))  # 160 sessions, 120 of them <= 2
    assert M.live_edge_pct(2.0, past) == pytest.approx((120 + 1) / 161)
    assert M.live_edge_pct(1.0, pd.Series(np.ones(200))) == pytest.approx(1.0)


def test_vol_edge_ratio_is_annual_implied_vol_over_annualised_forecast_vol():
    vix, var = pd.Series([20.0, 25.0]), pd.Series([1e-4, 4e-4])  # forecast daily sigma 1% and 2%
    ratio = M.vol_edge(vix, var)["implied_over_forecast"]
    assert ratio.tolist() == pytest.approx([0.20 / np.sqrt(1e-4 * 252), 0.25 / np.sqrt(4e-4 * 252)])


def test_vol_edge_needs_half_a_window_of_history():
    vix, var = _vol_inputs(60)
    pct = M.vol_edge(vix, var, window=20)["edge_pct"]
    assert pct.iloc[:9].isna().all() and pct.iloc[9:].notna().all()

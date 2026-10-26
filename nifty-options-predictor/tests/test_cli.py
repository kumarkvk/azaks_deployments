"""The command line: parsing and dispatch, `update-data` with the network stubbed, and the whole research pipeline
(chain-test -> evaluate -> backtest -> chain-test -> signal) run end to end on synthetic data in a scratch directory."""
from __future__ import annotations

import contextlib
import io
import json
import re
import shutil
import subprocess
import sys
import types
from datetime import date
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from helpers import option_frame, random_market
from niftypred import backtest as B
from niftypred import chainstudy as CS
from niftypred import cli, config
from niftypred import data as D
from niftypred import features as F
from niftypred import models as M
from niftypred.costs import CostModel
from niftypred.strategy import DIRECTIONAL

ROOT = Path(__file__).resolve().parents[1]

HANDLER = {
    "backtest": "cmd_backtest",
    "evaluate": "cmd_evaluate",
    "update-data": "cmd_update_data",
    "signal": "cmd_signal",
    "chain-test": "cmd_chain_test",
}
DEFAULTS = {
    "backtest": dict(horizon=1, slippage=0.5, brokerage=20.0, permutations=2000),
    "evaluate": dict(horizon=1, min_train=750, refresh=False),
    "update-data": dict(since=config.BHAV_START.isoformat(), workers=4, skip_options=False),
    "signal": dict(live_bar=False, offline=False, refresh=False, slippage=0.5, brokerage=20.0),
    "chain-test": dict(permutations=5000, slippage=0.5, brokerage=20.0),
}


def parse(*argv: str):
    return cli.build_parser().parse_args(list(argv))


# --------------------------------------------------------------------------- parsing and dispatch


@pytest.mark.parametrize("command", HANDLER)
def test_each_command_is_wired_to_its_handler(command):
    assert parse(command).func is getattr(cli, HANDLER[command])


@pytest.mark.parametrize("command", DEFAULTS)
def test_defaults_and_the_complete_set_of_options(command):
    expected = DEFAULTS[command] | {"command": command, "func": getattr(cli, HANDLER[command])}
    assert vars(parse(command)) == expected


def test_the_commands_that_cost_a_trade_share_the_cost_model_defaults():
    model = CostModel()
    for command in ("backtest", "signal", "chain-test"):
        args = parse(command)
        assert (args.slippage, args.brokerage) == (model.slippage_per_unit, model.brokerage_per_order), command


def test_options_are_converted_to_their_declared_types():
    a = parse("backtest", "--horizon", "3", "--slippage", "1", "--brokerage", "0", "--permutations", "50")
    assert (a.horizon, a.slippage, a.brokerage, a.permutations) == (3, 1.0, 0.0, 50)
    assert isinstance(a.horizon, int) and isinstance(a.slippage, float) and isinstance(a.brokerage, float)
    a = parse("evaluate", "--horizon", "5", "--min-train", "300", "--refresh")
    assert (a.horizon, a.min_train, a.refresh) == (5, 300, True)
    a = parse("update-data", "--since", "2024-01-02", "--workers", "8", "--skip-options")
    assert (a.since, a.workers, a.skip_options) == ("2024-01-02", 8, True)
    a = parse("signal", "--live-bar", "--offline", "--refresh", "--slippage", "1.5", "--brokerage", "0")
    assert (a.live_bar, a.offline, a.refresh, a.slippage, a.brokerage) == (True, True, True, 1.5, 0.0)
    a = parse("chain-test", "--permutations", "10", "--slippage", "0", "--brokerage", "40")
    assert (a.permutations, a.slippage, a.brokerage) == (10, 0.0, 40.0)


@pytest.mark.parametrize(
    "argv",
    [
        [],
        ["nonsense"],
        ["backtest", "--horizon", "x"],
        ["backtest", "--horizon", "1.5"],
        ["evaluate", "--min-train"],
        ["signal", "--bogus"],
        ["update-data", "--workers", "four"],
        ["chain-test", "--permutations", "1e3"],
    ],
    ids=lambda argv: " ".join(argv) or "no command",
)
def test_a_malformed_command_line_exits_with_a_usage_error(argv, capsys):
    with pytest.raises(SystemExit) as exc:
        cli.main(argv)
    assert exc.value.code == 2
    assert "usage: niftypred" in capsys.readouterr().err


@pytest.mark.parametrize("argv", [["--help"], *([c, "--help"] for c in HANDLER)], ids=lambda argv: " ".join(argv))
def test_help_renders_for_the_tool_and_for_every_command(argv, capsys):
    with pytest.raises(SystemExit) as exc:  # a stray '%' in an option's help text only blows up here
        cli.main(argv)
    assert exc.value.code == 0
    out = capsys.readouterr().out
    assert out.startswith("usage: niftypred" + "".join(f" {a}" for a in argv[:-1]))
    if argv == ["--help"]:
        assert all(command in out for command in HANDLER)


@pytest.mark.parametrize("command", HANDLER)
def test_main_runs_only_the_selected_handler(command, monkeypatch):
    called = []
    for name in HANDLER.values():
        monkeypatch.setattr(cli, name, lambda args, name=name: called.append((name, args.command)))
    cli.main([command])
    assert called == [(HANDLER[command], command)]


def test_python_dash_m_niftypred_runs_the_cli():
    def run(*argv):
        return subprocess.run(
            [sys.executable, "-m", "niftypred", *argv], cwd=ROOT, capture_output=True, text=True, timeout=120
        )

    ok = run("--help")
    assert ok.returncode == 0 and "update-data" in ok.stdout
    bad = run()
    assert bad.returncode == 2 and "usage: niftypred" in bad.stderr


# --------------------------------------------------------------------------- update-data (network stubbed)


@pytest.fixture
def fetch(monkeypatch):
    """Replace the three network-facing steps of `update-data` and record how the command used them."""
    rec = types.SimpleNamespace(
        market=random_market(30, seed=3), done=0, missing=[], refresh=None, requested=None, workers=None, consolidated=0
    )

    def load_market(refresh=False, **_):
        rec.refresh = refresh
        return rec.market

    def download_bhavcopies(dates, workers):
        rec.requested, rec.workers = list(dates), workers
        return rec.done, rec.missing

    def consolidate_options():
        rec.consolidated += 1
        return pd.DataFrame({"date": np.resize(rec.market.index[-3:].to_numpy(), 1234)})

    monkeypatch.setattr(D, "load_market", load_market)
    monkeypatch.setattr(D, "download_bhavcopies", download_bhavcopies)
    monkeypatch.setattr(D, "consolidate_options", consolidate_options)
    return rec


def test_update_data_skip_options_refreshes_only_the_index_history(fetch, capsys):
    cli.main(["update-data", "--skip-options"])
    m = fetch.market
    assert capsys.readouterr().out == (
        f"market: 30 rows {m.index[0].date()} -> {m.index[-1].date()} | "
        f"last close {m['close'].iloc[-1]:.2f}, India VIX {m['vix'].iloc[-1]:.2f}\n"
    )
    assert fetch.refresh is True  # an explicit refresh, never the cache
    assert fetch.requested is None and fetch.consolidated == 0


def test_update_data_requests_option_files_from_the_cutoff_session_onwards(fetch, capsys):
    since = fetch.market.index[10]
    fetch.done = 17
    cli.main(["update-data", "--since", str(since.date()), "--workers", "8"])
    wanted = [d.date() for d in fetch.market.index[10:]]  # the cutoff session itself is included
    assert fetch.requested == wanted and fetch.workers == 8 and fetch.consolidated == 1
    days = fetch.market.index[-3:]
    assert capsys.readouterr().out.splitlines()[1:] == [
        f"fetching NSE F&O bhavcopy for up to {len(wanted)} sessions since {since.date()} (cached days are skipped)",
        f"options history: 1,234 rows, 3 sessions, {days[0].date()} -> {days[-1].date()} (+17 new files)",
    ]


def test_update_data_default_cutoff_is_the_first_bhavcopy_session(fetch, capsys):
    cutoff = pd.Timestamp(config.BHAV_START)
    before = pd.bdate_range(end=cutoff - pd.Timedelta(days=1), periods=5)
    after = pd.bdate_range(start=cutoff, periods=5)
    fetch.market = random_market(10).set_axis(before.append(after))
    cli.main(["update-data"])
    assert fetch.requested == [d.date() for d in after] and fetch.workers == 4
    assert f"for up to 5 sessions since {config.BHAV_START}" in capsys.readouterr().out


def test_update_data_names_at_most_the_last_five_sessions_without_a_file(fetch, capsys):
    fetch.missing = [d.date() for d in fetch.market.index[10:17]]
    cli.main(["update-data", "--since", str(fetch.market.index[10].date())])
    line = capsys.readouterr().out.splitlines()[2]
    assert line == f"no file published for 7 sessions (holidays / not yet published): {fetch.missing[-5:]}"
    assert line.count("datetime.date") == 5


class _Stop(Exception):
    pass


@pytest.mark.parametrize("flags, expected", [([], False), (["--refresh"], True)])
def test_evaluate_refreshes_the_index_history_only_when_asked(monkeypatch, flags, expected):
    seen = []

    def load_market(refresh=False, **_):
        seen.append(refresh)
        raise _Stop

    monkeypatch.setattr(D, "load_market", load_market)
    with pytest.raises(_Stop):
        cli.main(["evaluate", *flags])
    assert seen == [expected]


# --------------------------------------------------------------------------- backtest preconditions


def test_backtest_without_saved_predictions_says_to_run_evaluate_first(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "OOS_CSV", tmp_path / "oos_predictions.csv")
    with pytest.raises(SystemExit, match="run `evaluate` first"):
        cli.main(["backtest"])


def test_backtest_refuses_predictions_saved_for_another_horizon(tmp_path, monkeypatch):
    (tmp_path / "oos_predictions.csv").write_text("date\n")
    (tmp_path / "model_skill.json").write_text(json.dumps({"horizon": 5}))
    monkeypatch.setattr(config, "OOS_CSV", tmp_path / "oos_predictions.csv")
    monkeypatch.setattr(config, "SKILL_JSON", tmp_path / "model_skill.json")
    with pytest.raises(SystemExit, match=re.escape("saved predictions use horizon=5; re-run evaluate --horizon 1")):
        cli.main(["backtest"])


def test_backtest_replays_the_horizon_the_predictions_were_made_for(tmp_path, monkeypatch):
    (tmp_path / "oos_predictions.csv").write_text("date,p_ensemble\n")
    (tmp_path / "model_skill.json").write_text(json.dumps({"horizon": 3}))
    monkeypatch.setattr(config, "OOS_CSV", tmp_path / "oos_predictions.csv")
    monkeypatch.setattr(config, "SKILL_JSON", tmp_path / "model_skill.json")
    monkeypatch.setattr(D, "load_market", lambda *args, **kwargs: "market")
    monkeypatch.setattr(D, "load_options_history", lambda *args, **kwargs: "options")
    seen = []

    def simulate(opts, market, predictions, horizon):
        seen.append((opts, market, horizon))
        raise _Stop

    monkeypatch.setattr(B, "simulate", simulate)
    with pytest.raises(_Stop):
        cli.main(["backtest", "--horizon", "3"])
    assert seen == [("options", "market", 3)]


# --------------------------------------------------------------------------- the whole pipeline, end to end

N_SESSIONS = 520
MIN_TRAIN = 100
EXPECTED_FILES = [
    "backtest_summary.json",
    "backtest_trades.csv.gz",
    "equity_curves.png",
    "market.csv",
    "model_skill.json",
    "nifty_options.csv.gz",
    "oos_predictions.csv",
]


def section(text: str, start: str, end: str | None = None) -> str:
    i = text.index(start)
    return text[i : text.index(end, i + len(start))] if end else text[i:]


def cells(text: str, label: str) -> list[str]:
    """The whitespace-separated values that follow a row label at the start of a printed table row."""
    for line in text.splitlines():
        if line.startswith(label):
            return line[len(label):].split()
    raise AssertionError(f"no table row starting with {label!r}")


def num(cell: str) -> float:
    return float(cell.replace(",", "").replace("%", ""))


def assert_in_order(text: str, *markers: str) -> None:
    pos = 0
    for marker in markers:
        found = text.find(marker, pos)
        assert found >= 0, f"{marker!r} is missing or out of order"
        pos = found + len(marker)


def redirect_data(patch: pytest.MonkeyPatch, work: Path) -> None:
    """Point every path the commands read or write at a scratch directory."""
    for name, file in (
        ("MARKET_CSV", "market.csv"),
        ("OOS_CSV", "oos_predictions.csv"),
        ("SKILL_JSON", "model_skill.json"),
        ("BACKTEST_JSON", "backtest_summary.json"),
    ):
        patch.setattr(config, name, work / file)
    patch.setattr(config, "DATA_DIR", work)
    patch.setattr(config, "BHAV_DIR", work / "bhav")
    patch.setattr(D, "OPTIONS_CSV", work / "nifty_options.csv.gz")


@pytest.fixture(scope="module")
def pipeline(tmp_path_factory):
    """Run chain-test, evaluate, backtest, chain-test and signal --offline, in that order, on synthetic data."""
    work = tmp_path_factory.mktemp("niftypred")
    market = random_market(N_SESSIONS, seed=21)
    X, _ = F.prepare_dataset(market, horizon=1)
    traded = X.index[MIN_TRAIN:]  # options are only needed for the sessions that will be scored
    rng = np.random.default_rng(5)

    def open_interest(d, expiry, strikes, kind):
        return rng.uniform(500, 1500, len(strikes)) * (1.4 if kind == "PE" else 1.0) * rng.uniform(0.7, 1.3)

    expiries = list(pd.date_range(traded[0] - pd.Timedelta(days=3), market.index[-1] + pd.Timedelta(days=21), freq="7D"))
    opts = option_frame(
        dict(zip(traded, market.loc[traded, "close"])), expiries, vol=0.16, skew=0.05, oi_fn=open_interest, max_days=15
    )
    opts["volume"] = rng.uniform(5, 50, len(opts))  # a constant column has no rank correlation to test

    out: dict[str, str] = {}

    def run(label: str, *argv: str) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            cli.main(list(argv))
        out[label] = buf.getvalue()

    with pytest.MonkeyPatch.context() as patch:
        redirect_data(patch, work)
        # the production warm-ups assume years of history; the same code on a short synthetic market needs less
        patch.setattr(M, "walk_forward_vol", partial(M.walk_forward_vol, min_train=150))
        patch.setattr(CS, "incremental_value", partial(CS.incremental_value, min_train=60, n_boot=200))

        market.to_csv(work / "market.csv")
        opts.to_csv(work / "nifty_options.csv.gz", index=False, compression="gzip")
        run("chain_before", "chain-test", "--permutations", "200")
        run("evaluate", "evaluate", "--min-train", str(MIN_TRAIN))
        run("backtest", "backtest", "--permutations", "200")
        run("chain_after", "chain-test", "--permutations", "200")
        run("signal", "signal", "--offline")
    return types.SimpleNamespace(work=work, market=market, X=X, options=opts, out=out)


@pytest.fixture(scope="module")
def oos(pipeline):
    return pd.read_csv(pipeline.work / "oos_predictions.csv", index_col="date", parse_dates=True)


@pytest.fixture(scope="module")
def priced(pipeline):
    """Per-lot net P&L by structure, rebuilt from the saved trades, for sessions on which every leg had a price."""
    trades = pd.read_csv(pipeline.work / "backtest_trades.csv.gz", parse_dates=["date"])
    wide = B.pivot_pnl(trades)
    return types.SimpleNamespace(trades=trades, wide=wide, complete=wide.dropna())


def test_every_artifact_lands_in_the_scratch_directory_and_nothing_else_does(pipeline):
    assert sorted(p.name for p in pipeline.work.iterdir()) == EXPECTED_FILES


def test_the_synthetic_run_is_large_enough_to_exercise_both_branches_of_the_rule(pipeline, oos, priced):
    p = oos["p_ensemble"].reindex(priced.complete.index)
    edge = oos["edge_pct"].reindex(priced.complete.index)
    assert len(priced.complete) > 150
    assert ((p >= 0.55) | (p <= 0.45)).sum() > 20  # directional debit spreads
    assert ((p > 0.45) & (p < 0.55) & (edge >= 0.60)).sum() > 3  # iron condors


# ---- chain-test, before any predictions exist


def test_chain_test_describes_the_sessions_it_studied(pipeline):
    days = pd.DatetimeIndex(sorted(pipeline.options["date"].unique()))
    assert pipeline.out["chain_before"].splitlines()[0] == (
        f"{len(days)} sessions {days[0].date()} -> {days[-1].date()}; "
        "features known at the close of day t, target = close(t+1)/close(t) - 1"
    )


def test_chain_test_before_evaluate_stops_after_the_study(pipeline):
    out = pipeline.out["chain_before"]
    assert_in_order(out, "== 1. Univariate", "== 2. Incremental", "== 3. Stability", "(run `evaluate` first to add section 4")
    assert "== 4." not in out


def test_chain_test_correlates_every_chain_feature_with_a_valid_p_value(pipeline):
    out = pipeline.out["chain_before"]
    table = section(out, "== 1.", "family-wise")
    assert "NaN" not in table
    for name in CS.CHAIN_FEATURES:
        n, rho, p = cells(table, name)
        assert int(n) > 150 and abs(float(rho)) <= 1 and 1 / 201 - 1e-3 <= float(p) <= 1, name
    family = re.search(
        rf"family-wise p-value \(largest \|rho\| of {len(CS.CHAIN_FEATURES)} features vs shifted targets\): ([\d.]+)", out
    )
    assert family and 1 / 201 - 1e-3 <= float(family.group(1)) <= 1  # 200 permutations cannot resolve less


def test_chain_test_compares_the_models_with_and_without_chain_features(pipeline):
    out = pipeline.out["chain_before"]
    base, full = cells(out, "price + VIX only"), cells(out, "price + VIX + chain")
    assert base[0] == full[0] and int(base[0]) > 100  # the same out-of-sample sessions
    gain = re.search(
        r"AUC gain from chain features: ([+-][\d.]+) \(95% block-bootstrap CI ([+-][\d.]+) to ([+-][\d.]+)\)", out
    )
    point, low, high = map(float, gain.groups())
    assert low <= high
    assert point == pytest.approx(float(full[3]) - float(base[3]), abs=2e-4)  # the table prints AUC to 4 places


def test_chain_test_reports_stability_by_period(pipeline):
    table = section(pipeline.out["chain_before"], "== 3.", "\n(run `evaluate`")
    assert "all" in table.splitlines()[1] and "without 2020" in table.splitlines()[1]
    for name in CS.CHAIN_FEATURES:
        assert len(cells(table, name)) == 5, name  # whole sample, three chunks, and without 2020


# ---- evaluate


def test_evaluate_prints_its_sections_in_order(pipeline):
    assert_in_order(
        pipeline.out["evaluate"], "dataset:", "out-of-sample:", "== Direction", "Probability buckets",
        "Stability by calendar year", "Gross index long/short on model sign", "== Volatility",
        f"saved oos_predictions.csv and model_skill.json in {pipeline.work}",
    )


def test_evaluate_reports_the_dataset_and_the_out_of_sample_window(pipeline):
    X, out = pipeline.X, pipeline.out["evaluate"]
    assert f"dataset: {len(X)} sessions {X.index[0].date()} -> {X.index[-1].date()}, {X.shape[1]} features\n" in out
    assert f"out-of-sample: {len(X) - MIN_TRAIN} sessions {X.index[MIN_TRAIN].date()} -> {X.index[-1].date()}\n" in out


def test_evaluate_saves_aligned_out_of_sample_predictions(pipeline, oos):
    market, X = pipeline.market, pipeline.X
    assert list(oos.columns) == [
        "p_logit", "p_gbm", "p_ensemble", "fwd_ret", "up", "var_har", "var_vix_only", "realized_var",
        "implied_over_forecast", "edge_pct",
    ]
    days = X.index[MIN_TRAIN:]
    assert oos.index.strftime("%Y-%m-%d").tolist() == days.strftime("%Y-%m-%d").tolist()

    fwd = np.log(market["close"].shift(-1) / market["close"]).loc[days]
    np.testing.assert_allclose(oos["fwd_ret"].to_numpy(), fwd.to_numpy(), equal_nan=True)
    known = oos["up"].notna()
    assert known.sum() == len(oos) - 1 and not known.iloc[-1]  # the newest session has no realised next day yet
    assert ((oos.loc[known, "fwd_ret"] > 0).astype(float) == oos.loc[known, "up"]).all()

    np.testing.assert_allclose(oos["p_ensemble"], oos[["p_logit", "p_gbm"]].mean(axis=1))
    assert oos[["p_logit", "p_gbm", "p_ensemble"]].stack().between(0, 1).all()
    assert oos["var_har"].notna().all() and (oos["var_har"] > 0).all()
    assert oos["edge_pct"].notna().mean() > 0.9 and oos["edge_pct"].dropna().between(0, 1).all()


def test_the_skill_file_matches_the_saved_predictions(pipeline, oos):
    skill = json.loads((pipeline.work / "model_skill.json").read_text())
    known = oos.dropna(subset=["up"])
    assert (skill["oos_start"], skill["oos_end"], skill["horizon"]) == (
        str(oos.index[0].date()), str(oos.index[-1].date()), 1,
    )
    ens = skill["ensemble"]
    assert ens["n"] == len(known)
    assert ens["up_rate"] == pytest.approx(known["up"].mean())
    assert ens["accuracy"] == pytest.approx(((known["p_ensemble"] > 0.5) == (known["up"] == 1)).mean())
    assert skill["last_3y"]["n"] == ens["n"]  # the synthetic out-of-sample window is shorter than three years
    assert len(skill["buckets"]) == 5 and sum(b["n"] for b in skill["buckets"]) == len(known)


# ---- backtest


def test_backtest_prints_its_sections_in_order(pipeline):
    assert_in_order(
        pipeline.out["backtest"], "window ", "== A.", "== B.", "family-wise p-value (best of 9 configs", "== C.",
        "iron-condor selection vs random days", "rule by calendar year", "cost sensitivity of the combined rule",
        "== D.", "high-bucket selection vs random days",
        "saved trades to data\\backtest_trades.csv.gz and equity curves to equity_curves.png",
    )


def test_backtest_window_line_counts_the_fully_priced_sessions(pipeline, priced):
    days = priced.complete.index
    years = (days[-1] - days[0]).days / 365.25
    dropped = len(priced.wide) - len(days)
    assert pipeline.out["backtest"].splitlines()[0] == (
        f"window {days[0].date()} -> {days[-1].date()} ({years:.1f}y): {len(days)} sessions with every leg priced "
        f"({dropped} dropped for missing legs). 1 lot = {config.LOT_SIZE} units, brokerage Rs 20.0/order, "
        "slippage Rs 0.5/unit/order, plus STT/GST/stamp/SEBI/exchange charges. Hold = 1 session(s)."
    )


def test_backtest_reference_rows_trade_every_priced_session(pipeline, priced):
    table = section(pipeline.out["backtest"], "== A.", "== B.")
    keys = [f"{s}_{side}" for s in DIRECTIONAL for side in ("up", "dn")] + ["iron_condor"]
    assert sorted(priced.complete.columns) == sorted(keys)
    for key in keys:
        assert int(cells(table, key)[0]) == len(priced.complete), key


def test_backtest_follows_the_probability_thresholds_it_prints(pipeline, oos, priced):
    table = section(pipeline.out["backtest"], "== B.", "== C.")
    p = oos["p_ensemble"].reindex(priced.complete.index)
    previous = len(p) + 1
    for hi, lo in ((0.52, 0.48), (0.55, 0.45), (0.58, 0.42)):
        expected = int(((p >= hi) | (p <= lo)).sum())
        for structure in DIRECTIONAL:
            row = cells(table, f"{hi:.2f}/{lo:.2f} {structure}")
            assert int(row[0]) == expected, (hi, structure)
            assert 1 / 201 - 1e-3 <= float(row[-1]) <= 1  # permutation p-value from 200 shuffles
        assert expected < previous  # a wider no-trade band trades less
        previous = expected
    family = re.search(r"family-wise p-value \(best of 9 configs vs shuffled best\): ([\d.]+)", table)
    assert family and 1 / 201 - 1e-3 <= float(family.group(1)) <= 1


def test_backtest_pre_registered_rule_is_a_debit_spread_or_an_iron_condor(pipeline, oos, priced):
    table = section(pipeline.out["backtest"], "== C.", "rule by calendar year")
    p = oos["p_ensemble"].reindex(priced.complete.index)
    edge = oos["edge_pct"].reindex(priced.complete.index)
    debit = int(cells(table, "directional debit spread")[0])
    condor = int(cells(table, "iron condor (neutral, rich vol)")[0])
    assert debit == int(((p >= 0.55) | (p <= 0.45)).sum())
    assert condor == int(((p > 0.45) & (p < 0.55) & (edge >= 0.60)).sum())
    assert int(cells(table, "combined rule")[0]) == debit + condor  # never both on the same day


def test_backtest_cost_scenarios_differ_by_exactly_the_charges_they_add(pipeline, priced):
    out = pipeline.out["backtest"]
    rule = cells(section(out, "== C.", "iron-condor selection"), "combined rule")
    trades, avg_gross, avg_net, total_net = int(rule[0]), num(rule[2]), num(rule[3]), num(rule[6])
    block = section(out, "cost sensitivity of the combined rule", "== D.")
    rows = re.findall(r"^  (\S.*?)\s+trades (\d+), avg Rs\s+(-?[\d,]+), total Rs\s+(-?[\d,]+)$", block, re.M)
    assert [r[0] for r in rows] == [
        "no costs at all (gross)",
        "statutory charges only",
        "zero-brokerage broker, slippage 0.5",
        "BASE: Rs 20/order, slippage 0.5",
        "pessimistic: Rs 20/order, slippage 1.5",
    ]
    assert {int(r[1]) for r in rows} == {trades}  # the same trades under every cost assumption
    gross, statutory, no_brokerage, base, pessimistic = (num(r[3]) for r in rows)
    assert gross > statutory > no_brokerage > base > pessimistic
    assert num(rows[0][2]) == avg_gross and num(rows[3][2]) == avg_net and base == total_net

    tr = priced.trades
    assert set(tr.loc[tr["structure"] == "debit_spread", "n_orders"]) == {4}  # two legs, in and out
    assert set(tr.loc[tr["structure"] == "iron_condor", "n_orders"]) == {8}  # four legs, in and out
    p = pipeline.out["backtest"]
    debit = int(cells(section(p, "== C.", "rule by calendar year"), "directional debit spread")[0])
    orders = 4 * debit + 8 * (trades - debit)
    assert no_brokerage - base == pytest.approx(20 * 1.18 * orders, abs=1)  # Rs 20 + 18% GST per order
    assert base - pessimistic == pytest.approx(1.0 * config.LOT_SIZE * orders, abs=1)  # Rs 1 more slippage per unit


def test_backtest_condor_buckets_cover_every_session_with_a_defined_edge(pipeline, oos, priced):
    table = section(pipeline.out["backtest"], "== D.", "high-bucket selection")
    rows = [int(cells(table, label)[0]) for label in ("low", "mid", "high")]
    assert sum(rows) == int(oos["edge_pct"].reindex(priced.complete.index).notna().sum())


def test_backtest_summary_file_agrees_with_what_was_printed(pipeline, priced):
    out = pipeline.out["backtest"]
    summary = json.loads((pipeline.work / "backtest_summary.json").read_text())
    days = priced.complete.index
    assert summary["window"] == [str(days[0].date()), str(days[-1].date())]
    assert (summary["brokerage_per_order"], summary["slippage_per_unit"]) == (20.0, 0.5)
    assert summary["combined_rule"]["trades"] == int(cells(section(out, "== C."), "combined rule")[0])
    assert 1 / 201 <= summary["family_p_value"] <= 1
    assert f"(best of 9 configs vs shuffled best): {summary['family_p_value']:.3f}" in out


def test_backtest_saves_the_trades_and_a_png_of_the_equity_curves(pipeline, priced):
    assert {"date", "structure", "bias", "expiry", "legs", "gross", "cost_statutory", "n_orders"} <= set(priced.trades.columns)
    assert (pipeline.work / "equity_curves.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


# ---- chain-test again, now that predictions exist


def test_chain_test_leaves_the_study_unchanged_and_adds_the_options_backtest(pipeline):
    before, after = pipeline.out["chain_before"], pipeline.out["chain_after"]
    assert after.startswith(before.split("\n(run `evaluate` first")[0])
    assert "(run `evaluate` first" not in after
    assert "== 4. Does it pay?" in after


def test_chain_test_section_four_scores_both_models_on_the_same_sessions(pipeline, priced):
    sec = section(pipeline.out["chain_after"], "== 4.")
    header = re.search(r"^(\d+) sessions (\S+) -> (\S+); Rs 20/order, slippage Rs 0.5/unit/order, per lot$", sec, re.M)
    n_days, first, last = int(header.group(1)), header.group(2), header.group(3)
    assert 100 < n_days <= len(priced.complete)
    assert priced.complete.index[0].strftime("%Y-%m-%d") <= first <= last <= priced.complete.index[-1].strftime("%Y-%m-%d")

    base, full = cells(sec, "price + VIX only"), cells(sec, "price + VIX + chain")
    assert int(base[0]) <= n_days and int(full[0]) <= n_days
    diff = re.search(r"net Rs per session: ([+-]\d+) \(95% block-bootstrap CI ([+-]\d+) to ([+-]\d+)\)", sec)
    mean, low, high = map(float, diff.groups())
    assert low <= mean <= high
    assert (num(full[6]) - num(base[6])) / n_days == pytest.approx(mean, abs=1.0)  # difference of the two total_net


# ---- signal, offline


def test_signal_offline_reports_the_track_record_the_other_commands_saved(pipeline):
    out = pipeline.out["signal"]
    skill = json.loads((pipeline.work / "model_skill.json").read_text())
    summary = json.loads((pipeline.work / "backtest_summary.json").read_text())
    e, r, c = skill["ensemble"], skill["last_3y"], summary["combined_rule"]
    assert (
        f"Track record, walk-forward {skill['oos_start']} -> {skill['oos_end']}: accuracy {e['accuracy']:.1%} "
        f"(always-up {e['baseline_accuracy']:.1%}), AUC {e['auc']:.3f}; last 3y accuracy {r['accuracy']:.1%}, AUC {r['auc']:.3f}"
    ) in out
    assert f"{c['trades']:.0f} trades, avg Rs {c['avg_net']:,.0f}/lot, total Rs {c['total_net']:,.0f}" in out
    assert f"family-wise p-value for model skill {summary['family_p_value']:.2f}" in out
    assert f"Data as of {pipeline.market.index[-1].date()} (final daily bar)" in out
    assert ("DECISION: TRADE" in out) != ("DECISION: NO TRADE" in out)
    assert out.rstrip().splitlines()[-1].startswith("Research prototype for education only")


# --------------------------------------------------------------------------- evaluate over several years


@pytest.fixture(scope="module")
def long_evaluate(tmp_path_factory):
    """`evaluate --horizon 2` over about four and a half years, with a cheap stand-in for the direction models.

    The synthetic pipeline above spans under three years, so it cannot tell a three-year window from the whole record.
    """
    work = tmp_path_factory.mktemp("niftypred_long")
    market = random_market(1100, seed=33)
    calls = []

    def direction(X, y, horizon=1, min_train=750, **_):
        calls.append((horizon, min_train))
        probs = pd.DataFrame(
            np.random.default_rng(9).uniform(0.3, 0.7, (len(X), 2)), index=X.index, columns=["logit", "gbm"]
        )
        probs.iloc[:min_train] = np.nan
        probs["ensemble"] = probs.mean(axis=1, skipna=False)
        return probs

    with pytest.MonkeyPatch.context() as patch:
        redirect_data(patch, work)
        patch.setattr(D, "load_market", lambda *args, **kwargs: market)
        patch.setattr(M, "walk_forward_direction", direction)
        patch.setattr(M, "walk_forward_vol", partial(M.walk_forward_vol, min_train=150))
        with contextlib.redirect_stdout(io.StringIO()):
            cli.main(["evaluate", "--horizon", "2", "--min-train", "100"])
    return types.SimpleNamespace(
        work=work,
        market=market,
        calls=calls,
        oos=pd.read_csv(work / "oos_predictions.csv", index_col="date", parse_dates=True),
        skill=json.loads((work / "model_skill.json").read_text()),
    )


def test_evaluate_scores_the_horizon_it_was_asked_for(long_evaluate):
    market, oos = long_evaluate.market, long_evaluate.oos
    assert long_evaluate.calls == [(2, 100)]
    assert long_evaluate.skill["horizon"] == 2
    ahead = np.log(market["close"].shift(-2) / market["close"]).reindex(oos.index)
    np.testing.assert_allclose(oos["fwd_ret"].to_numpy(), ahead.to_numpy(), equal_nan=True)
    assert oos["up"].isna().tolist() == [False] * (len(oos) - 2) + [True, True]  # the two newest sessions are unresolved
    known = oos.dropna(subset=["up"])
    assert ((known["fwd_ret"] > 0).astype(float) == known["up"]).all()


def test_evaluate_reports_the_last_three_calendar_years_separately(long_evaluate):
    oos, skill = long_evaluate.oos, long_evaluate.skill
    known, end = oos.dropna(subset=["up"]), oos.index[-1]

    def since(years):
        return known[known.index >= end.replace(year=end.year - years)]

    three, two = since(3), since(2)
    assert 0 < len(two) < len(three) < len(known)  # longer than two years, but not the whole record
    window = skill["last_3y"]
    assert window["n"] == len(three)
    assert window["up_rate"] == pytest.approx(three["up"].mean())
    assert window["accuracy"] == pytest.approx(((three["p_ensemble"] > 0.5) == (three["up"] == 1)).mean())


# --------------------------------------------------------------------------- backtest and chain-test on awkward data

# (P(up), implied-vol-rich percentile) pairs on either side of every threshold the commands apply, dealt in turn to
# the fully priced sessions
PLACED = [
    (0.50, 0.60), (0.50, 0.605), (0.50, 0.595),  # the rich-vol cut at 0.60
    (0.50, 0.30), (0.50, 0.33), (0.50, 0.34), (0.50, 0.50), (0.50, 0.66), (0.50, 0.67), (0.50, 0.95),  # the thirds
    (0.549, 0.90), (0.451, 0.90),  # just inside the no-trade band
    (0.55, 0.20), (0.45, 0.20), (0.56, 0.90), (0.44, 0.10),  # decisive, so the vol percentile is irrelevant
]


@pytest.fixture(scope="module")
def crafted(pipeline, priced, tmp_path_factory):
    """backtest and chain-test on a trade table with holes in it and predictions sitting on every threshold.

    The simulation is replaced by a table cut from the pipeline's own trades: some sessions lose their iron condor, as
    when one of its four legs has no exit price. The probabilities chain-test gets from its two models are fixed,
    decisive and opposite, so that each model's row can be recognised from its trades.
    """
    work = tmp_path_factory.mktemp("niftypred_crafted")
    holes = priced.complete.index[5::12]
    cut = (priced.trades["structure"] == "iron_condor") & priced.trades["date"].isin(holes)
    trades = priced.trades[~cut].reset_index(drop=True)
    wide = B.pivot_pnl(trades)
    complete = wide.dropna()

    preds = pd.read_csv(pipeline.work / "oos_predictions.csv", index_col="date", parse_dates=True)
    placed = np.resize(np.array(PLACED), (len(complete), 2))
    preds.loc[complete.index, "p_ensemble"] = placed[:, 0]
    preds.loc[complete.index, "edge_pct"] = placed[:, 1]
    preds.to_csv(work / "oos_predictions.csv")
    for name in ("market.csv", "model_skill.json", "nifty_options.csv.gz"):
        shutil.copy(pipeline.work / name, work / name)
    preds = pd.read_csv(work / "oos_predictions.csv", index_col="date", parse_dates=True)  # as the commands read it

    def incremental_value(price_X, y, chain_X, **_):
        table = pd.DataFrame(
            {"n": 100, "accuracy": 0.5, "baseline_accuracy": 0.5, "auc": 0.5, "brier_skill_vs_prior": 0.0},
            index=["price + VIX only", "price + VIX + chain"],
        )
        gain = {"auc_gain": 0.0, "ci_low": -0.01, "ci_high": 0.01}
        return table, gain, pd.DataFrame({"p_base": 0.9, "p_full": 0.1}, index=preds.index)

    out: dict[str, str] = {}
    windows: dict[str, list[float]] = {}
    seen: list[float] = []
    real_summarize = B.summarize

    def summarize(pnl, window_years, *args, **kwargs):
        seen.append(window_years)
        return real_summarize(pnl, window_years, *args, **kwargs)

    def run(label: str, *argv: str) -> None:
        seen.clear()
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            cli.main(list(argv))
        out[label], windows[label] = buf.getvalue(), list(seen)

    with pytest.MonkeyPatch.context() as patch:
        redirect_data(patch, work)
        patch.setattr(B, "simulate", lambda *args, **kwargs: (trades, pd.DataFrame()))
        patch.setattr(B, "summarize", summarize)
        patch.setattr(CS, "incremental_value", incremental_value)
        run("backtest", "backtest", "--permutations", "50")
        run("chain_test", "chain-test", "--permutations", "20")
    return types.SimpleNamespace(
        work=work, out=out, windows=windows, holes=holes, wide=wide, complete=complete, preds=preds
    )


def test_backtest_drops_sessions_with_a_missing_leg_and_says_so(crafted):
    days = crafted.complete.index
    years = (days[-1] - days[0]).days / 365.25
    dropped = len(crafted.wide) - len(days)
    assert dropped == len(crafted.holes) and dropped > 5
    assert crafted.out["backtest"].splitlines()[0] == (
        f"window {days[0].date()} -> {days[-1].date()} ({years:.1f}y): {len(days)} sessions with every leg priced "
        f"({dropped} dropped for missing legs). 1 lot = {config.LOT_SIZE} units, brokerage Rs 20.0/order, "
        "slippage Rs 0.5/unit/order, plus STT/GST/stamp/SEBI/exchange charges. Hold = 1 session(s)."
    )
    table = section(crafted.out["backtest"], "== A.", "== B.")
    for key in crafted.complete.columns:
        assert int(cells(table, key)[0]) == len(days), key


def test_the_rule_trades_on_both_sides_of_each_threshold(crafted):
    days = crafted.complete.index
    p, edge = crafted.preds["p_ensemble"].reindex(days), crafted.preds["edge_pct"].reindex(days)
    neutral = (p > 0.45) & (p < 0.55)
    assert (neutral & (edge == 0.60)).any() and (neutral & (edge > 0.60) & (edge < 0.61)).any()  # on the cut, past it
    assert (neutral & (edge < 0.60)).any() and ((p == 0.55) | (p == 0.45)).any()
    table = section(crafted.out["backtest"], "== C.", "rule by calendar year")
    debit = int(cells(table, "directional debit spread")[0])
    condor = int(cells(table, "iron condor (neutral, rich vol)")[0])
    assert debit == int(((p >= 0.55) | (p <= 0.45)).sum())
    assert condor == int((neutral & (edge >= 0.60)).sum())
    assert int(cells(table, "combined rule")[0]) == debit + condor


def test_condor_buckets_cut_the_edge_at_a_third_and_two_thirds(crafted):
    edge = crafted.preds["edge_pct"].reindex(crafted.complete.index)
    expected = {"low": (edge > 0) & (edge <= 1 / 3), "mid": (edge > 1 / 3) & (edge <= 2 / 3), "high": edge > 2 / 3}
    for near_cut in ((0.25, 1 / 3), (1 / 3, 0.35), (0.65, 2 / 3), (2 / 3, 0.68)):
        assert ((edge > near_cut[0]) & (edge < near_cut[1])).any()  # sessions just either side of each cut
    table = section(crafted.out["backtest"], "== D.", "high-bucket selection")
    assert {k: int(cells(table, k)[0]) for k in expected} == {k: int(v.sum()) for k, v in expected.items()}


def test_backtest_annualises_by_the_length_of_the_window(crafted):
    days = crafted.complete.index
    assert crafted.windows["backtest"]
    assert set(crafted.windows["backtest"]) == {(days[-1] - days[0]).days / 365.25}


def section_four(crafted) -> tuple[str, re.Match]:
    text = section(crafted.out["chain_test"], "== 4.")
    header = re.search(r"^(\d+) sessions (\S+) -> (\S+); Rs 20/order, slippage Rs 0.5/unit/order, per lot$", text, re.M)
    assert header, text
    return text, header


def test_chain_test_scores_only_sessions_with_every_leg_priced(crafted):
    text, header = section_four(crafted)
    days = crafted.complete.index
    assert len(crafted.wide) > len(days)
    assert header.groups() == (str(len(days)), str(days[0].date()), str(days[-1].date()))
    for model in ("price + VIX only", "price + VIX + chain"):
        assert int(cells(text, model)[0]) == len(days)


def test_chain_test_trades_each_model_on_its_own_probabilities(crafted):
    text, _ = section_four(crafted)
    bullish, bearish = crafted.complete["debit_spread_up"].sum(), crafted.complete["debit_spread_dn"].sum()
    assert abs(bullish - bearish) > 100
    base, full = cells(text, "price + VIX only"), cells(text, "price + VIX + chain")
    assert num(base[6]) == pytest.approx(bullish, abs=0.5)  # P(up) = 0.9 on every session: the bullish debit spread
    assert num(full[6]) == pytest.approx(bearish, abs=0.5)  # P(up) = 0.1 on every session: the bearish one
    diff = re.search(r"net Rs per session: ([+-]\d+) ", text)
    assert float(diff.group(1)) == pytest.approx((bearish - bullish) / len(crafted.complete), abs=1.0)


def test_chain_test_annualises_by_the_length_of_its_window(crafted):
    _, header = section_four(crafted)
    years = (pd.Timestamp(header.group(3)) - pd.Timestamp(header.group(2))).days / 365.25
    assert crafted.windows["chain_test"] == [years, years]  # one summary per model

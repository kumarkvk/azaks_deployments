"""Command line interface: python -m niftypred <command>."""
from __future__ import annotations

import argparse
import json
from datetime import date

import numpy as np
import pandas as pd

from . import config
from . import data as D
from . import features as F
from . import models as M


def _show(df: pd.DataFrame, fmt: str = "{:.3f}", **col_fmt: str) -> str:
    formatters = {c: (lambda v, f=col_fmt.get(c, fmt): f.format(v)) for c in df.columns}
    return df.to_string(formatters=formatters)


def cmd_update_data(args: argparse.Namespace) -> None:
    m = D.load_market(refresh=True)
    print(
        f"market: {len(m)} rows {m.index[0].date()} -> {m.index[-1].date()} | "
        f"last close {m['close'].iloc[-1]:.2f}, India VIX {m['vix'].iloc[-1]:.2f}"
    )
    if args.skip_options:
        return
    since = date.fromisoformat(args.since)
    dates = [d.date() for d in m.index if d.date() >= since]
    print(f"fetching NSE F&O bhavcopy for up to {len(dates)} sessions since {since} (cached days are skipped)")
    done, missing = D.download_bhavcopies(dates, workers=args.workers)
    if missing:
        print(f"no file published for {len(missing)} sessions (holidays / not yet published): {missing[-5:]}")
    opts = D.consolidate_options()
    print(
        f"options history: {len(opts):,} rows, {opts['date'].nunique()} sessions, "
        f"{opts['date'].min().date()} -> {opts['date'].max().date()} (+{done} new files)"
    )


def cmd_evaluate(args: argparse.Namespace) -> None:
    """Walk-forward out-of-sample evaluation of the direction and volatility models."""
    m = D.load_market(refresh=args.refresh)
    X, T = F.prepare_dataset(m, horizon=args.horizon)
    print(f"dataset: {len(X)} sessions {X.index[0].date()} -> {X.index[-1].date()}, {X.shape[1]} features")

    preds = M.walk_forward_direction(X, T["up"], horizon=args.horizon, min_train=args.min_train)
    oos = preds.dropna()
    y, ret = T["up"].reindex(oos.index), T["fwd_ret"].reindex(oos.index)
    prior = M.prior_forecast(T["up"], args.horizon).reindex(oos.index)
    print(f"out-of-sample: {len(oos)} sessions {oos.index[0].date()} -> {oos.index[-1].date()}\n")

    rows = {name: M.direction_metrics(oos[name], y, prior) for name in oos.columns}
    cols = ["n", "up_rate", "accuracy", "baseline_accuracy", "accuracy_p_value", "auc", "auc_p_value",
            "brier_skill_vs_prior", "log_loss"]
    table = pd.DataFrame(rows).T.reindex(columns=cols)
    print("== Direction (next-session close vs today's close) ==")
    print(_show(table, n="{:.0f}"))
    ens = oos["ensemble"]
    print("\nProbability buckets (quintiles of ensemble P(up)); a useful model needs a monotone rise:")
    print(_show(M.bucket_table(ens, ret, y), n="{:.0f}", avg_next_ret_bps="{:.1f}"))
    print("\nStability by calendar year (ensemble):")
    print(_show(M.yearly_table(ens, ret, y), n="{:.0f}", long_short_bps="{:.1f}", buy_hold_bps="{:.1f}"))
    idx = M.index_strategy_stats(ens, ret, args.horizon)
    print(
        "\nGross index long/short on model sign (no costs, no options): "
        f"{idx['long_short_mean_bps']:.1f} bps/day, Sharpe {idx['long_short_sharpe']:.2f} "
        f"vs buy&hold {idx['buy_hold_mean_bps']:.1f} bps/day, Sharpe {idx['buy_hold_sharpe']:.2f}"
    )

    print("\n== Volatility (next-session variance, lower QLIKE / log_rmse is better) ==")
    vol = M.walk_forward_vol(m)
    print(_show(M.vol_metrics(vol), n="{:.0f}"))

    out = pd.DataFrame({"p_" + c: oos[c] for c in oos.columns})
    out["fwd_ret"], out["up"] = ret, y
    out = out.join(vol[["var_har", "var_vix_only", "realized_var"]], how="left")
    edge = M.vol_edge(m["vix"], vol["var_har"])
    out = out.join(edge, how="left")
    out.index.name = "date"
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    out.to_csv(config.OOS_CSV)

    skill = {
        "oos_start": str(oos.index[0].date()),
        "oos_end": str(oos.index[-1].date()),
        "horizon": args.horizon,
        "ensemble": rows["ensemble"],
        "last_3y": M.direction_metrics(ens[ens.index >= ens.index[-1] - pd.DateOffset(years=3)],
                                       y.reindex(ens.index), prior),
        "buckets": M.bucket_table(ens, ret, y).round(4).reset_index().to_dict(orient="records"),
    }
    config.SKILL_JSON.write_text(json.dumps(skill, indent=2, default=float))
    print(f"\nsaved {config.OOS_CSV.name} and {config.SKILL_JSON.name} in {config.DATA_DIR}")


def _summary_table(rows: dict[str, dict]) -> pd.DataFrame:
    cols = ["trades", "win_rate", "avg_gross", "avg_net", "ci_low", "ci_high", "total_net", "profit_factor",
            "max_drawdown", "sharpe"]
    return pd.DataFrame(rows).T.reindex(columns=cols)


def _money(**extra: str) -> dict[str, str]:
    base = {c: "{:,.0f}" for c in ("avg_gross", "avg_net", "ci_low", "ci_high", "total_net", "max_drawdown")}
    base.update(trades="{:.0f}", win_rate="{:.1%}", profit_factor="{:.2f}", sharpe="{:.2f}")
    base.update(extra)
    return base


def cmd_backtest(args: argparse.Namespace) -> None:
    """Replay the structures on real NSE option closes, net of costs, with permutation tests."""
    from . import backtest as B
    from .strategy import DIRECTIONAL

    if not config.OOS_CSV.exists():
        raise SystemExit("run `evaluate` first (it writes the out-of-sample predictions)")
    skill = json.loads(config.SKILL_JSON.read_text())
    if skill["horizon"] != args.horizon:
        raise SystemExit(f"saved predictions use horizon={skill['horizon']}; re-run evaluate --horizon {args.horizon}")

    m = D.load_market()
    opts = D.load_options_history()
    oos = pd.read_csv(config.OOS_CSV, index_col="date", parse_dates=True)
    trades, info = B.simulate(opts, m, oos, args.horizon)
    trades.to_csv(config.DATA_DIR / "backtest_trades.csv.gz", index=False)

    wide = B.pivot_pnl(trades, args.slippage, args.brokerage)
    gross = B.pivot_pnl(trades, gross=True)
    complete = wide.dropna()
    dates = complete.index
    gross = gross.reindex(dates)
    p = oos["p_ensemble"].reindex(dates).to_numpy()
    edge = oos["edge_pct"].reindex(dates).to_numpy()
    years = (dates[-1] - dates[0]).days / 365.25
    up = {s: complete[f"{s}_up"].to_numpy() for s in DIRECTIONAL}
    dn = {s: complete[f"{s}_dn"].to_numpy() for s in DIRECTIONAL}
    ic = complete["iron_condor"].to_numpy()
    ic_gross = gross["iron_condor"].to_numpy()

    print(
        f"window {dates[0].date()} -> {dates[-1].date()} ({years:.1f}y): {len(dates)} sessions with every leg priced "
        f"({len(wide) - len(dates)} dropped for missing legs). 1 lot = {config.LOT_SIZE} units, "
        f"brokerage Rs {args.brokerage}/order, slippage Rs {args.slippage}/unit/order, plus STT/GST/stamp/SEBI/exchange "
        f"charges. Hold = {args.horizon} session(s)."
    )

    print("\n== A. Reference: the same trade taken EVERY day, no model (per-lot net Rs) ==")
    rows = {}
    for col in complete.columns:
        rows[col] = B.summarize(complete[col], years) | {"avg_gross": float(gross[col].mean())}
    print(_show(_summary_table(rows), **_money()))

    print("\n== B. Model-driven: follow P(up) thresholds; permutation tests shuffle P(up) across days ==")
    configs = [(hi, lo, s) for hi, lo in ((0.52, 0.48), (0.55, 0.45), (0.58, 0.42)) for s in DIRECTIONAL]
    perm = B.family_permutation_test(up, dn, p, configs, n_perm=args.permutations)
    rows = {}
    for hi, lo, s in configs:
        pnl = B.directional_pnl(up[s], dn[s], B.bias_from_p(p, hi, lo))
        gp = B.directional_pnl(gross[f"{s}_up"].to_numpy(), gross[f"{s}_dn"].to_numpy(), B.bias_from_p(p, hi, lo))
        rows[f"{hi:.2f}/{lo:.2f} {s}"] = B.summarize(pnl, years) | {"avg_gross": float(np.nanmean(gp))}
    table = _summary_table(rows)
    table["perm_p"] = perm["p_value"].to_numpy()
    print(_show(table, **_money(perm_p="{:.3f}")))
    print(f"family-wise p-value (best of {len(configs)} configs vs shuffled best): "
          f"{perm['p_value_familywise'].iloc[0]:.3f}")

    print("\n== C. Pre-registered rule (set before looking at results) ==")
    hi, lo, edge_hi = 0.55, 0.45, 0.60
    bias = B.bias_from_p(p, hi, lo)
    neutral_rich = (bias == 0) & np.isfinite(edge) & (edge >= edge_hi)
    parts = {
        "directional debit spread": B.directional_pnl(up["debit_spread"], dn["debit_spread"], bias),
        "iron condor (neutral, rich vol)": np.where(neutral_rich, ic, np.nan),
    }
    parts["combined rule"] = B.combined_rule(complete, p, edge, hi, lo, edge_hi)
    gparts = {
        "directional debit spread": B.directional_pnl(gross["debit_spread_up"].to_numpy(),
                                                       gross["debit_spread_dn"].to_numpy(), bias),
        "iron condor (neutral, rich vol)": np.where(neutral_rich, ic_gross, np.nan),
    }
    gparts["combined rule"] = B.combined_rule(gross, p, edge, hi, lo, edge_hi)
    rows = {k: B.summarize(v, years) | {"avg_gross": float(np.nanmean(gparts[k]))} for k, v in parts.items()}
    rule_stats = rows["combined rule"]
    print(_show(_summary_table(rows), **_money()))
    print(f"iron-condor selection vs random days of the same count: p = "
          f"{B.mask_permutation_pvalue(ic, neutral_rich, args.permutations):.3f}")
    rule = pd.Series(parts["combined rule"], index=dates)
    yearly = rule.dropna().groupby(rule.dropna().index.year).agg(trades="count", total_net="sum", avg_net="mean")
    print("\nrule by calendar year (net Rs per lot):")
    print(_show(yearly, trades="{:.0f}", total_net="{:,.0f}", avg_net="{:,.0f}"))

    print("\ncost sensitivity of the combined rule (avg / total net Rs per lot):")
    scenarios = [
        ("no costs at all (gross)", None, None),
        ("statutory charges only", 0.0, 0.0),
        ("zero-brokerage broker, slippage 0.5", 0.5, 0.0),
        ("BASE: Rs 20/order, slippage 0.5", 0.5, 20.0),
        ("pessimistic: Rs 20/order, slippage 1.5", 1.5, 20.0),
    ]
    for label, slip, brok in scenarios:
        w = B.pivot_pnl(trades, gross=True) if slip is None else B.pivot_pnl(trades, slip, brok)
        s = B.summarize(B.combined_rule(w.reindex(dates), p, edge, hi, lo, edge_hi), years)
        print(f"  {label:<42} trades {s['trades']:.0f}, avg Rs {s['avg_net']:>7,.0f}, total Rs {s['total_net']:>10,.0f}")

    print("\n== D. Iron condor by 'implied vol rich vs forecast' bucket (trailing percentile of VIX / HAR forecast) ==")
    bucket = pd.cut(pd.Series(edge, index=dates), [0, 1 / 3, 2 / 3, 1.0001], labels=["low", "mid", "high"])
    d_rows = {}
    for label in ("low", "mid", "high"):
        mask = (bucket == label).to_numpy()
        d_rows[label] = B.summarize(ic[mask], years) | {"avg_gross": float(np.nanmean(ic_gross[mask]))}
    print(_show(_summary_table(d_rows), **_money()))
    high = (bucket == "high").to_numpy()
    print(f"high-bucket selection vs random days: p = {B.mask_permutation_pvalue(ic, high, args.permutations):.3f}")

    out_png = config.DATA_DIR / "equity_curves.png"
    _plot_curves(
        {
            "combined rule": rule,
            "iron condor every day": complete["iron_condor"],
            "bullish debit spread every day": complete["debit_spread_up"],
            "bearish debit spread every day": complete["debit_spread_dn"],
        },
        out_png,
    )
    print(f"\nsaved trades to data\\backtest_trades.csv.gz and equity curves to {out_png.name}")
    config.BACKTEST_JSON.write_text(
        json.dumps(
            {
                "window": [str(dates[0].date()), str(dates[-1].date())],
                "brokerage_per_order": args.brokerage,
                "slippage_per_unit": args.slippage,
                "combined_rule": rule_stats,
                "family_p_value": float(perm["p_value_familywise"].iloc[0]),
            },
            indent=2,
            default=float,
        )
    )


def cmd_chain_test(args: argparse.Namespace) -> None:
    """Test whether option-chain indicators (PCR, max pain, OI walls, OI build-up, skew) predict next-session moves."""
    from . import chainstudy as CS

    m = D.load_market()
    opts = D.load_options_history()
    feats = CS.chain_features(opts, m)
    X, T = F.prepare_dataset(m, horizon=1)
    ret = T["fwd_ret"].reindex(feats.index)
    print(
        f"{len(feats)} sessions {feats.index[0].date()} -> {feats.index[-1].date()}; "
        f"features known at the close of day t, target = close(t+1)/close(t) - 1\n"
    )
    table, p_family = CS.circular_shift_test(feats, ret, n_perm=args.permutations)
    print("== 1. Univariate: Spearman rank correlation with the next-session return ==")
    print(_show(table, n="{:.0f}", spearman_rho="{:+.3f}", p_value="{:.3f}"))
    print(f"family-wise p-value (largest |rho| of {len(feats.columns)} features vs shifted targets): {p_family:.3f}")

    print("\n== 2. Incremental: walk-forward ensemble with and without the chain features ==")
    result, gain, probs = CS.incremental_value(X, T["up"], feats)
    print(_show(result, n="{:.0f}", accuracy="{:.3%}", baseline_accuracy="{:.3%}", auc="{:.4f}", brier_skill_vs_prior="{:+.4f}"))
    print(f"AUC gain from chain features: {gain['auc_gain']:+.4f} (95% block-bootstrap CI {gain['ci_low']:+.4f} to {gain['ci_high']:+.4f})")

    print("\n== 3. Stability: Spearman rho by period (each chunk's standard error is about 1/sqrt(n), i.e. 0.04) ==")
    print(_show(CS.period_stability(feats, ret), fmt="{:+.3f}"))

    if not config.OOS_CSV.exists():
        print("\n(run `evaluate` first to add section 4, the options backtest of both models)")
        return
    from . import backtest as B

    print("\n== 4. Does it pay? The pre-registered options rule driven by each model, same sessions, net of costs ==")
    oos = pd.read_csv(config.OOS_CSV, index_col="date", parse_dates=True)
    trades, _ = B.simulate(opts, m, oos, 1)
    wide, gross = B.pivot_pnl(trades, args.slippage, args.brokerage).dropna(), B.pivot_pnl(trades, gross=True)
    days = wide.index.intersection(probs.index)
    years, edge = (days[-1] - days[0]).days / 365.25, oos["edge_pct"].reindex(days).to_numpy()
    net, gr = {}, {}
    for label, col in (("price + VIX only", "p_base"), ("price + VIX + chain", "p_full")):
        p = probs.loc[days, col].to_numpy()
        net[label], gr[label] = B.combined_rule(wide.loc[days], p, edge), B.combined_rule(gross.loc[days], p, edge)
    rows = {k: B.summarize(v, years) | {"avg_gross": float(np.nanmean(gr[k]))} for k, v in net.items()}
    print(f"{len(days)} sessions {days[0].date()} -> {days[-1].date()}; Rs {args.brokerage:g}/order, slippage Rs {args.slippage:g}/unit/order, per lot")
    print(_show(_summary_table(rows), **_money()))
    diff = CS.paired_gain(np.nan_to_num(net["price + VIX + chain"]), np.nan_to_num(net["price + VIX only"]))
    print(f"chain minus price-only, net Rs per session: {diff['mean']:+.0f} (95% block-bootstrap CI {diff['ci_low']:+.0f} to {diff['ci_high']:+.0f})")


def cmd_signal(args: argparse.Namespace) -> None:
    from .report import run_signal

    run_signal(args)


def _plot_curves(series: dict[str, pd.Series], path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 5))
    for label, s in series.items():
        s = s.dropna()
        ax.plot(s.index, s.cumsum() / 1000.0, label=label, lw=1.2)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_ylabel("cumulative net P&L, Rs thousand per lot")
    ax.set_title("Nifty option structures on real NSE prices, net of costs")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="niftypred", description="Nifty options research toolkit")
    sub = p.add_subparsers(dest="command", required=True)

    b = sub.add_parser("backtest", help="replay structures on real option prices (run `evaluate` first)")
    b.add_argument("--horizon", type=int, default=1)
    b.add_argument("--slippage", type=float, default=0.5, help="Rs per unit per order")
    b.add_argument("--brokerage", type=float, default=20.0, help="flat Rs per executed order")
    b.add_argument("--permutations", type=int, default=2000)
    b.set_defaults(func=cmd_backtest)

    e = sub.add_parser("evaluate", help="walk-forward out-of-sample evaluation of the models")
    e.add_argument("--horizon", type=int, default=1, help="holding period in sessions")
    e.add_argument("--min-train", type=int, default=750)
    e.add_argument("--refresh", action="store_true", help="re-download index/VIX history first")
    e.set_defaults(func=cmd_evaluate)

    u = sub.add_parser("update-data", help="refresh Nifty/VIX history and cache NSE F&O bhavcopies")
    u.add_argument("--since", default=config.BHAV_START.isoformat(), help="first session to fetch option prices for")
    u.add_argument("--workers", type=int, default=4)
    u.add_argument("--skip-options", action="store_true", help="only refresh index + VIX history")
    u.set_defaults(func=cmd_update_data)

    s = sub.add_parser("signal", help="next-session model view and, if the rule says trade, a priced structure")
    s.add_argument("--live-bar", action="store_true", help="use NSE's provisional bar for today (best ~15:20 IST)")
    s.add_argument("--offline", action="store_true", help="no NSE calls: model view only")
    s.add_argument("--refresh", action="store_true", help="re-download index/VIX history first")
    s.add_argument("--slippage", type=float, default=0.5, help="Rs per unit per order, for the cost estimate")
    s.add_argument("--brokerage", type=float, default=20.0, help="flat Rs per executed order")
    s.set_defaults(func=cmd_signal)

    c = sub.add_parser("chain-test", help="do PCR / max pain / OI walls / OI build-up / skew predict the next session?")
    c.add_argument("--permutations", type=int, default=5000)
    c.add_argument("--slippage", type=float, default=0.5, help="Rs per unit per order (section 4)")
    c.add_argument("--brokerage", type=float, default=20.0, help="flat Rs per executed order (section 4)")
    c.set_defaults(func=cmd_chain_test)
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()

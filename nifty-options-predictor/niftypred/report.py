"""The `signal` command: model view for the next session and, only when the rule says trade, a priced structure."""
from __future__ import annotations

import argparse
import json
from datetime import date, timedelta

import numpy as np
import pandas as pd

from . import chain as C
from . import config
from . import data as D
from . import features as F
from . import models as M
from .costs import CostModel
from .strategy import Decision, decide, payoff_profile, target_strikes

LABELS = {
    ("long_atm", 1): "long ATM call",
    ("long_atm", -1): "long ATM put",
    ("debit_spread", 1): "bull call spread (debit)",
    ("debit_spread", -1): "bear put spread (debit)",
    ("credit_spread", 1): "bull put spread (credit)",
    ("credit_spread", -1): "bear call spread (credit)",
    ("iron_condor", 0): "iron condor (credit)",
}
DISCLAIMER = (
    "Research prototype for education only - not investment advice. Options can lose their whole premium, and "
    "SEBI found about 91% of individual F&O traders lost money in FY25."
)


def _rs(value: float) -> str:
    return "unlimited" if not np.isfinite(value) else f"Rs {value:,.0f}"


def _next_weekday(d: date) -> date:
    d += timedelta(days=1)
    while d.weekday() >= 5:
        d += timedelta(days=1)
    return d


def _with_live_bar(m: pd.DataFrame, session: D.NSESession | None, wanted: bool) -> tuple[pd.DataFrame, dict | None]:
    if not wanted:
        return m, None
    if session is None:
        print("[warn] --live-bar needs network access; ignored with --offline")
        return m, None
    try:
        bar = C.live_bar(session)
    except Exception as exc:
        print(f"[warn] live bar unavailable ({exc}); using the last completed bar")
        return m, None
    if bar is None or bar["date"] <= m.index[-1]:
        return m, None
    row = pd.DataFrame([{k: bar[k] for k in ("open", "high", "low", "close", "vix")}], index=[bar["date"]])
    return pd.concat([m, row]), bar


def _print_track_record() -> None:
    if config.SKILL_JSON.exists():
        s = json.loads(config.SKILL_JSON.read_text())
        e, r = s["ensemble"], s["last_3y"]
        print(
            f"Track record, walk-forward {s['oos_start']} -> {s['oos_end']}: accuracy {e['accuracy']:.1%} "
            f"(always-up {e['baseline_accuracy']:.1%}), AUC {e['auc']:.3f}; last 3y accuracy {r['accuracy']:.1%}, "
            f"AUC {r['auc']:.3f}"
        )
    else:
        print("Track record: run `evaluate` to measure how well the model has actually done.")
    if config.BACKTEST_JSON.exists():
        b = json.loads(config.BACKTEST_JSON.read_text())
        c = b["combined_rule"]
        print(
            f"Backtest of this exact rule on real NSE prices {b['window'][0]} -> {b['window'][1]}, net of costs "
            f"(Rs {b['brokerage_per_order']:.0f}/order, slippage {b['slippage_per_unit']}/unit): {c['trades']:.0f} trades, "
            f"avg Rs {c['avg_net']:,.0f}/lot, total Rs {c['total_net']:,.0f}, profit factor {c['profit_factor']:.2f}; "
            f"family-wise p-value for model skill {b['family_p_value']:.2f}"
        )
    else:
        print("Backtest: run `backtest` to see how this rule fared on real option prices.")


def _print_context(a: dict) -> None:
    walls = lambda ws: ", ".join(f"{k:,.0f}" for k, _ in ws) or "n/a"
    print(
        f"\nOption-chain context for the {a['expiry']:%d-%b-%Y} expiry ({a['days_to_expiry']:.1f} days at the "
        f"{a['asof']:%d-%b %H:%M} snapshot):\n"
        f"  forward {a['forward']:,.1f} | ATM {a['atm_strike']:,.0f} IV {a['atm_iv']:.1%} | ATM straddle "
        f"Rs {a['straddle']:,.1f} ({a['straddle_pct']:.2%}) | 3% skew (put IV - call IV) {a['skew_3pct']:+.1%}\n"
        f"  PCR(OI) {a['pcr_oi']:.2f} | PCR(volume) {a['pcr_volume']:.2f} | max pain {a['max_pain']:,.0f} | "
        f"call OI walls {walls(a['call_walls'])} | put OI walls {walls(a['put_walls'])}\n"
        "  Descriptive only: `chain-test` found these indicators carry a weak signal (|rho| <= 0.08) that does not pay after costs."
    )


def _print_structure(decision: Decision, chain: C.Chain, analysis: dict, daily_sigma: float,
                     args: argparse.Namespace, asof: date, exit_day: date) -> None:
    fwd = analysis["forward"]
    legs = C.build_legs(chain, decision.structure, decision.bias, fwd, fwd * daily_sigma)
    if legs is None:
        print("The live chain does not offer a clean version of this structure; stand aside.")
        return
    lot = config.LOT_SIZE
    profile = payoff_profile(legs)
    quotes = chain.quotes.set_index(["type", "strike"])
    print(f"\nStructure: {LABELS[(decision.structure, decision.bias)]}, expiry {chain.expiry:%d-%b-%Y}, 1 lot = {lot} units")
    for leg in legs:
        q = quotes.loc[(leg.opt_type, leg.strike)]
        print(f"  {'BUY ' if leg.side > 0 else 'SELL'} {leg.strike:>7,.0f} {leg.opt_type}   bid {q['bid']:>8.2f}   "
              f"ask {q['ask']:>8.2f}   mid {leg.entry:>8.2f}")
    premium = profile["net_premium"] * lot
    print(
        f"  net {'credit' if premium >= 0 else 'debit'} Rs {abs(premium):,.0f} per lot | max loss "
        f"{_rs(profile['max_loss'] * lot)} | max profit {_rs(profile['max_profit'] * lot)} | "
        f"breakevens at expiry {', '.join(f'{b:,.0f}' for b in profile['breakevens'])}"
    )
    cost = CostModel(brokerage_per_order=args.brokerage, slippage_per_unit=args.slippage).round_trip(
        legs, lot, asof, exit_day
    )
    fees = cost["brokerage"] + cost["gst"]
    other = cost["total"] - fees - cost["slippage"]
    drag = cost["total"] / profile["max_loss"] / lot if np.isfinite(profile["max_loss"]) and profile["max_loss"] > 0 else np.nan
    print(
        f"  round-trip cost even if prices do not move: Rs {cost['total']:,.0f} (brokerage+GST Rs {fees:,.0f}, "
        f"STT/exchange/other Rs {other:,.0f}, slippage Rs {cost['slippage']:,.0f})"
        + (f" = {drag:.0%} of max loss" if np.isfinite(drag) else "")
    )


def run_signal(args: argparse.Namespace) -> None:
    session = None if args.offline else D.NSESession()
    m = D.drop_incomplete_bar(D.load_market(refresh=args.refresh))
    m, provisional = _with_live_bar(m, session, args.live_bar)
    asof = m.index[-1].date()
    exit_day = _next_weekday(asof)
    spot, vix = float(m["close"].iloc[-1]), float(m["vix"].iloc[-1])

    X, T = F.prepare_dataset(m, horizon=1)
    if X.empty or X.index[-1] != m.index[-1]:
        raise SystemExit("the newest bar has too little history for the features; run `update-data` first")
    probs = M.fit_latest(X, T["up"])
    vol = M.fit_vol_latest(m)
    history = M.vol_edge(m["vix"], M.walk_forward_vol(m)["var_har"])["implied_over_forecast"].iloc[:-1]
    ratio = vix / 100.0 / vol["annualised_vol"]
    edge_pct = M.live_edge_pct(ratio, history)
    decision = decide(probs["ensemble"], edge_pct)

    print("=" * 79)
    print("NIFTY OPTIONS SIGNAL")
    print(DISCLAIMER)
    print("=" * 79)
    note = f"PROVISIONAL bar from NSE at {provisional['stamp']:%H:%M}" if provisional else "final daily bar"
    print(f"Data as of {asof} ({note}): Nifty {spot:,.2f}, India VIX {vix:.2f}")
    print(f"Question answered: will the close of about {exit_day} be above {spot:,.2f}? (one-session hold, as in the backtest)")
    now = D.now_ist()
    if not provisional and not args.offline and now.weekday() < 5 and (9, 15) <= (now.hour, now.minute) < (15, 45):
        print("[hint] the market is open: add --live-bar (best around 15:20 IST) to use today's provisional bar")

    print(
        f"\nDirection  P(up) = {probs['ensemble']:.3f} (logit {probs['logit']:.3f}, gbm {probs['gbm']:.3f}); "
        f"long-run up-rate {T['up'].dropna().mean():.1%}"
    )
    pct = f", percentile rank {edge_pct:.0%} over the past year" if np.isfinite(edge_pct) else ""
    print(
        f"Volatility forecast one-session sigma {vol['daily_sigma']:.2%} (annualised {vol['annualised_vol']:.1%}) "
        f"vs India VIX {vix:.2f} -> implied/forecast {ratio:.2f}{pct}"
    )
    _print_track_record()
    print(f"\nDECISION: {decision.action} - {decision.reason}")

    chain = analysis = None
    if session is not None:
        try:
            expiry = next((e for e in C.fetch_expiries(session) if e > exit_day), None)
            if expiry is None:
                raise RuntimeError("no listed expiry after the exit session")
            chain = C.fetch_chain(session, expiry)
            analysis = C.analyse(chain)
        except Exception as exc:
            print(f"[warn] live option chain unavailable ({type(exc).__name__}: {exc})")
    if chain is not None and chain.asof.date() > asof:
        print(f"[warn] the chain snapshot ({chain.asof:%d-%b %H:%M}) is newer than the model's bar ({asof}); "
              "the model view is stale - use --live-bar")

    if decision.action == "TRADE":
        if chain is not None:
            _print_structure(decision, chain, analysis, vol["daily_sigma"], args, asof, exit_day)
        else:
            legs = target_strikes(decision.structure, decision.bias, spot, spot * vol["daily_sigma"])
            text = ", ".join(f"{'BUY' if s > 0 else 'SELL'} {k:,.0f} {t}" for t, s, k in legs)
            print(f"Ideal legs (unpriced, not snapped to listed strikes): {text}")
    if analysis is not None:
        _print_context(analysis)
    print("\n" + DISCLAIMER)

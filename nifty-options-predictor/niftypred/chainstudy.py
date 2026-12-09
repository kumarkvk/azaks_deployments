"""Do the option-chain indicators popular with Indian retail tools predict the next Nifty session?

Features (PCR, max pain, OI walls, OI build-up, skew) come from the same end-of-day NSE bhavcopy as the
backtest and are known at the close of day t; the target is close(t+1)/close(t). Two questions:

1. Univariate: does any feature rank-correlate with the next return? A circular-shift permutation test keeps the
   serial dependence of both series, and a max-statistic version corrects for testing many features.
2. Incremental: does adding them to the price/VIX features improve a walk-forward direction model?
3. Stability: is the sign of each relationship consistent across sub-periods and without the 2020 crash?
4. Economics: does the pre-registered options rule earn more, net of costs, when driven by the chain-aware model?
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from . import config
from . import models as M
from .options import forward_from_parity, implied_vol, max_pain, nearest_available

CHAIN_FEATURES = [
    "pcr_oi_near", "pcr_vol_near", "pcr_oi_all", "d_pcr_oi_all",
    "maxpain_dist", "call_wall_dist", "put_wall_dist", "skew3", "d_oi_pct", "buildup",
]


def _pcr(df: pd.DataFrame, col: str) -> float:
    calls, puts = df.loc[df["type"] == "CE", col].sum(), df.loc[df["type"] == "PE", col].sum()
    return float(puts / calls) if calls > 0 else float("nan")


def _skew(day: pd.DataFrame, d: pd.Timestamp) -> float:
    """3% put IV minus 3% call IV on the first expiry at least a week away."""
    far = day[(day["expiry"] - d).dt.days >= 7]
    if far.empty:
        return float("nan")
    chain = far[far["expiry"] == far["expiry"].min()]
    t = float((chain["expiry"].iloc[0] - d).days) / 365.0
    calls = chain[chain["type"] == "CE"].drop_duplicates("strike").set_index("strike")["close"]
    puts = chain[chain["type"] == "PE"].drop_duplicates("strike").set_index("strike")["close"]
    both = calls.index.intersection(puts.index)
    if len(both) < 5:
        return float("nan")
    fwd = forward_from_parity(both.to_numpy(), calls.loc[both].to_numpy(), puts.loc[both].to_numpy(), t, config.RISK_FREE_RATE)
    if not np.isfinite(fwd):
        return float("nan")
    kp, kc = nearest_available(0.97 * fwd, puts.index.to_numpy()), nearest_available(1.03 * fwd, calls.index.to_numpy())
    iv_put = implied_vol(float(puts[kp]), fwd, kp, t, config.RISK_FREE_RATE, False)
    iv_call = implied_vol(float(calls[kc]), fwd, kc, t, config.RISK_FREE_RATE, True)
    return iv_put - iv_call


def chain_features(opts: pd.DataFrame, market: pd.DataFrame) -> pd.DataFrame:
    """One row per session, from that session's closing option data only."""
    spot_of = market["close"]
    rows = []
    for d, day in opts.groupby("date", sort=True):
        if d not in spot_of.index:
            continue
        spot = float(spot_of[d])
        day = day[day["expiry"] > d]
        if day.empty:
            continue
        near = day[day["expiry"] == day["expiry"].min()]
        by_k = near.pivot_table(index="strike", columns="type", values="oi", aggfunc="sum").reindex(columns=["CE", "PE"]).fillna(0.0)
        above, below = by_k.loc[by_k.index > spot, "CE"], by_k.loc[by_k.index < spot, "PE"]
        rows.append(
            {
                "date": d,
                "pcr_oi_near": _pcr(near, "oi"),
                "pcr_vol_near": _pcr(near, "volume"),
                "pcr_oi_all": _pcr(day, "oi"),
                "maxpain_dist": max_pain(by_k.index.to_numpy(), by_k["CE"].to_numpy(), by_k["PE"].to_numpy()) / spot - 1,
                "call_wall_dist": above.idxmax() / spot - 1 if len(above) and above.max() > 0 else np.nan,
                "put_wall_dist": 1 - below.idxmax() / spot if len(below) and below.max() > 0 else np.nan,
                "skew3": _skew(day, d),
                "total_oi": float(day["oi"].sum()),
            }
        )
    f = pd.DataFrame(rows).set_index("date")
    r1 = np.log(spot_of / spot_of.shift(1)).reindex(f.index)
    f["d_pcr_oi_all"] = f["pcr_oi_all"].diff()
    f["d_oi_pct"] = f["total_oi"].pct_change()
    f["buildup"] = f["d_oi_pct"] * np.sign(r1)  # >0: OI grows with an up day (long build-up) or shrinks on a down day
    return f[CHAIN_FEATURES].replace([np.inf, -np.inf], np.nan)


def circular_shift_test(X: pd.DataFrame, y: pd.Series, n_perm: int = 5000, min_shift: int = 21, seed: int = 7) -> tuple[pd.DataFrame, float]:
    """Spearman rho of each column with y; p-values from circularly shifting y (keeps autocorrelation)."""
    df = X.join(y.rename("__y__")).dropna()
    ranks = df.rank().to_numpy(dtype=float)
    spread = ranks.std(axis=0)
    # A constant column has no rank correlation: leave it undefined (NaN) rather than let NaN comparisons score it as significant.
    z = (ranks - ranks.mean(axis=0)) / np.where(spread > 0, spread, np.nan)
    n = len(z)
    xs, ys = z[:, :-1], z[:, -1]
    observed = xs.T @ ys / n
    rng = np.random.default_rng(seed)
    perm = np.empty((n_perm, xs.shape[1]))
    for i, shift in enumerate(rng.integers(min_shift, n - min_shift, size=n_perm)):
        perm[i] = xs.T @ np.roll(ys, int(shift)) / n
    defined = np.isfinite(observed)
    p_each = np.where(defined, (1 + (np.abs(perm) >= np.abs(observed)).sum(axis=0)) / (1 + n_perm), np.nan)
    p_family = (
        float((1 + (np.abs(perm[:, defined]).max(axis=1) >= np.abs(observed[defined]).max()).sum()) / (1 + n_perm))
        if defined.any()
        else float("nan")
    )
    table = pd.DataFrame({"n": n, "spearman_rho": observed, "p_value": p_each}, index=X.columns)
    return table, p_family


def _block_idx(rng: np.random.Generator, n: int, block: int = 21) -> np.ndarray:
    """Indices of a moving-block bootstrap resample of length n (keeps short-range serial dependence)."""
    starts = rng.integers(0, n - block + 1, size=int(np.ceil(n / block)))
    return (starts[:, None] + np.arange(block)).ravel()[:n]


def period_stability(X: pd.DataFrame, y: pd.Series, n_chunks: int = 3) -> pd.DataFrame:
    """Spearman rho of each feature with y over the whole sample, consecutive equal chunks, and without 2020."""
    df = X.join(y.rename("__y__")).dropna()

    def rho(part: pd.DataFrame) -> pd.Series:
        return part.corr(method="spearman")["__y__"].drop("__y__")

    out = {"all": rho(df)}
    bounds = np.linspace(0, len(df), n_chunks + 1).astype(int)
    for lo, hi in zip(bounds[:-1], bounds[1:]):
        part = df.iloc[lo:hi]
        out[f"{part.index[0]:%Y-%m}..{part.index[-1]:%Y-%m} (n={len(part)})"] = rho(part)
    out["without 2020"] = rho(df[df.index.year != 2020])
    return pd.DataFrame(out)


def paired_gain(a: np.ndarray, b: np.ndarray, block: int = 21, n_boot: int = 2000, seed: int = 5) -> dict[str, float]:
    """Mean of a - b with a block-bootstrap 95% interval (a, b: per-session P&L of two strategies, 0 = no trade)."""
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    rng = np.random.default_rng(seed)
    means = np.array([d[_block_idx(rng, len(d), block)].mean() for _ in range(n_boot)])
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"mean": float(d.mean()), "ci_low": float(lo), "ci_high": float(hi)}


def incremental_value(
    price_X: pd.DataFrame, y: pd.Series, chain_X: pd.DataFrame, min_train: int = 500, n_boot: int = 1000, seed: int = 3
) -> tuple[pd.DataFrame, dict[str, float], pd.DataFrame]:
    """Walk-forward AUC / accuracy of price+VIX features alone versus price+VIX+chain features.

    Returns (metrics table, AUC-gain summary, the two out-of-sample probability series).
    """
    common = price_X.index.intersection(chain_X.dropna().index)
    base_X = price_X.loc[common]
    full_X = base_X.join(chain_X.loc[common])
    yy = y.reindex(common)
    p_base = M.walk_forward_direction(base_X, yy, min_train=min_train)["ensemble"]
    p_full = M.walk_forward_direction(full_X, yy, min_train=min_train)["ensemble"]
    prior = M.prior_forecast(yy)
    ok = p_base.notna() & p_full.notna() & yy.notna()
    table = pd.DataFrame(
        {
            "price + VIX only": M.direction_metrics(p_base[ok], yy[ok], prior[ok]),
            "price + VIX + chain": M.direction_metrics(p_full[ok], yy[ok], prior[ok]),
        }
    ).T[["n", "accuracy", "baseline_accuracy", "auc", "brier_skill_vs_prior"]]

    yv, a, b = yy[ok].to_numpy().astype(int), p_base[ok].to_numpy(), p_full[ok].to_numpy()
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        idx = _block_idx(rng, len(yv))
        if yv[idx].min() == yv[idx].max():
            continue
        diffs.append(roc_auc_score(yv[idx], b[idx]) - roc_auc_score(yv[idx], a[idx]))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    gain = {"auc_gain": float(roc_auc_score(yv, b) - roc_auc_score(yv, a)), "ci_low": float(lo), "ci_high": float(hi)}
    return table, gain, pd.DataFrame({"p_base": p_base[ok], "p_full": p_full[ok]})

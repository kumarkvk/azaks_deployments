"""Walk-forward models and honest evaluation helpers.

* Direction: logistic regression + shallow gradient boosting, averaged.
* Volatility: HAR-style regression on log variance with Duan smearing.

Every prediction for session i is produced by a model fitted only on rows whose
targets were already realised at the close of session i (purged by `horizon`).
"""
from __future__ import annotations

from typing import Callable, Mapping

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import TRADING_DAYS, day_variance

ModelFactory = Callable[[], object]


def make_logit() -> object:
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=1000))


def make_gbm() -> object:
    return HistGradientBoostingClassifier(
        max_depth=3,
        learning_rate=0.03,
        max_iter=120,
        min_samples_leaf=80,
        l2_regularization=5.0,
        random_state=0,
    )


DEFAULT_FACTORIES: dict[str, ModelFactory] = {"logit": make_logit, "gbm": make_gbm}


# --------------------------------------------------------------------------- direction


def walk_forward_direction(
    X: pd.DataFrame,
    y: pd.Series,
    horizon: int = 1,
    min_train: int = 750,
    retrain_every: int = 21,
    factories: Mapping[str, ModelFactory] | None = None,
) -> pd.DataFrame:
    """Out-of-sample P(up) for each row from `min_train` on, one column per model plus 'ensemble'.

    The model scoring row i is fitted on rows 0..i-horizon, whose targets are known at the close of i.
    """
    factories = dict(factories or DEFAULT_FACTORIES)
    names = list(factories)
    Xv = X.to_numpy(dtype=float)
    yv = y.to_numpy(dtype=float)
    n = len(Xv)
    out = np.full((n, len(names)), np.nan)

    for start in range(min_train, n, retrain_every):
        stop = min(start + retrain_every, n)
        end = start - horizon + 1
        y_train = yv[:end]
        if end < 50 or len(np.unique(y_train)) < 2:
            continue
        for k, name in enumerate(names):
            model = factories[name]()
            model.fit(Xv[:end], y_train.astype(int))
            out[start:stop, k] = model.predict_proba(Xv[start:stop])[:, 1]

    res = pd.DataFrame(out, index=X.index, columns=names)
    res["ensemble"] = res[names].mean(axis=1, skipna=False)
    return res


def fit_latest(
    X: pd.DataFrame, y: pd.Series, factories: Mapping[str, ModelFactory] | None = None
) -> dict[str, float]:
    """Fit on every row with a realised target and score the newest feature row."""
    factories = dict(factories or DEFAULT_FACTORIES)
    known = y.notna().to_numpy()
    Xk = X.to_numpy(dtype=float)[known]
    yk = y.to_numpy(dtype=float)[known].astype(int)
    newest = X.to_numpy(dtype=float)[-1:]
    probs = {}
    for name, factory in factories.items():
        model = factory()
        model.fit(Xk, yk)
        probs[name] = float(model.predict_proba(newest)[0, 1])
    probs["ensemble"] = float(np.mean(list(probs.values())))
    return probs


def prior_forecast(y: pd.Series, horizon: int = 1) -> pd.Series:
    """Expanding base rate using only targets already realised at each row."""
    return y.expanding().mean().shift(horizon)


def direction_metrics(p: pd.Series, y: pd.Series, prior: pd.Series | None = None) -> dict[str, float]:
    ok = p.notna() & y.notna()
    pv = p[ok].to_numpy(dtype=float)
    yv = y[ok].to_numpy(dtype=float).astype(int)
    n = len(pv)
    n1 = int(yv.sum())
    n0 = n - n1
    hits = int(((pv > 0.5) == (yv == 1)).sum())
    baseline = max(n1, n0) / n
    out: dict[str, float] = {
        "n": n,
        "up_rate": n1 / n,
        "accuracy": hits / n,
        "baseline_accuracy": baseline,
        "accuracy_p_value": float(stats.binomtest(hits, n, baseline, alternative="greater").pvalue),
    }
    if n1 and n0:
        auc = float(roc_auc_score(yv, pv))
        se = np.sqrt((n + 1) / (12.0 * n1 * n0))
        out["auc"] = auc
        out["auc_p_value"] = float(1 - stats.norm.cdf((auc - 0.5) / se))
    out["brier"] = float(brier_score_loss(yv, pv))
    out["log_loss"] = float(log_loss(yv, np.clip(pv, 1e-6, 1 - 1e-6), labels=[0, 1]))
    if prior is not None:
        pr = prior[ok].to_numpy(dtype=float)
        good = np.isfinite(pr)
        if good.any():
            b_prior = float(np.mean((pr[good] - yv[good]) ** 2))
            out["brier_skill_vs_prior"] = 1 - float(np.mean((pv[good] - yv[good]) ** 2)) / b_prior
    return out


def bucket_table(p: pd.Series, fwd_ret: pd.Series, y: pd.Series, q: int = 5) -> pd.DataFrame:
    df = pd.DataFrame({"p": p, "ret": fwd_ret, "up": y}).dropna()
    df["bucket"] = pd.qcut(df["p"], q, labels=False, duplicates="drop") + 1
    g = df.groupby("bucket")
    return pd.DataFrame(
        {
            "n": g.size(),
            "avg_p": g["p"].mean(),
            "actual_up_rate": g["up"].mean(),
            "avg_next_ret_bps": g["ret"].mean() * 1e4,
        }
    )


def yearly_table(p: pd.Series, fwd_ret: pd.Series, y: pd.Series) -> pd.DataFrame:
    df = pd.DataFrame({"p": p, "ret": fwd_ret, "up": y}).dropna()
    rows = []
    for year, g in df.groupby(df.index.year):
        pos = np.sign(g["p"] - 0.5)
        rows.append(
            {
                "year": int(year),
                "n": len(g),
                "up_rate": g["up"].mean(),
                "accuracy": float(((g["p"] > 0.5) == (g["up"] == 1)).mean()),
                "auc": float(roc_auc_score(g["up"], g["p"])) if g["up"].nunique() == 2 else np.nan,
                "long_short_bps": float((pos * g["ret"]).mean() * 1e4),
                "buy_hold_bps": float(g["ret"].mean() * 1e4),
            }
        )
    return pd.DataFrame(rows).set_index("year")


def index_strategy_stats(p: pd.Series, fwd_ret: pd.Series, horizon: int = 1) -> dict[str, float]:
    """Gross (pre-cost, pre-option) result of going long/short the index on the model's sign."""
    df = pd.DataFrame({"p": p, "ret": fwd_ret}).dropna()
    pos = np.sign(df["p"] - 0.5)
    strat = pos * df["ret"]
    ann = np.sqrt(TRADING_DAYS / horizon)
    return {
        "n": len(df),
        "long_short_mean_bps": float(strat.mean() * 1e4),
        "long_short_sharpe": float(strat.mean() / strat.std() * ann),
        "buy_hold_mean_bps": float(df["ret"].mean() * 1e4),
        "buy_hold_sharpe": float(df["ret"].mean() / df["ret"].std() * ann),
        "pct_long": float((pos > 0).mean()),
    }


# --------------------------------------------------------------------------- volatility

HAR_COLUMNS = ["lv1", "lv5", "lv21", "lvix"]


def har_design(m: pd.DataFrame) -> pd.DataFrame:
    dv = day_variance(m)
    return pd.DataFrame(
        {
            "lv1": np.log(dv),
            "lv5": np.log(dv.rolling(5).mean()),
            "lv21": np.log(dv.rolling(21).mean()),
            "lvix": np.log((m["vix"] / 100.0) ** 2 / TRADING_DAYS),
        },
        index=m.index,
    )


def _ols_smear(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, float]:
    A = np.column_stack([np.ones(len(X)), X])
    beta, *_ = np.linalg.lstsq(A, y, rcond=None)
    return beta, float(np.mean(np.exp(y - A @ beta)))


def _ols_predict(beta: np.ndarray, smear: float, X: np.ndarray) -> np.ndarray:
    return np.exp(np.column_stack([np.ones(len(X)), X]) @ beta) * smear


def walk_forward_vol(m: pd.DataFrame, min_train: int = 500, retrain_every: int = 21) -> pd.DataFrame:
    """Out-of-sample forecasts of next-session variance from HAR and VIX-only regressions."""
    design = har_design(m)
    target = np.log(day_variance(m).shift(-1))
    valid = design.notna().all(axis=1)
    idx = design.index[valid]
    Xa = design.loc[valid, HAR_COLUMNS].to_numpy()
    ya = target[valid].to_numpy()
    n = len(idx)
    har = np.full(n, np.nan)
    vix_only = np.full(n, np.nan)
    last_col = [HAR_COLUMNS.index("lvix")]

    for start in range(min_train, n, retrain_every):
        stop = min(start + retrain_every, n)
        b, s = _ols_smear(Xa[:start], ya[:start])
        har[start:stop] = _ols_predict(b, s, Xa[start:stop])
        b, s = _ols_smear(Xa[:start][:, last_col], ya[:start])
        vix_only[start:stop] = _ols_predict(b, s, Xa[start:stop][:, last_col])

    out = pd.DataFrame(
        {
            "var_har": har,
            "var_vix_only": vix_only,
            "var_vix_raw": np.exp(Xa[:, HAR_COLUMNS.index("lvix")]),
            "realized_var": np.exp(ya),
        },
        index=idx,
    )
    return out


def fit_vol_latest(m: pd.DataFrame) -> dict[str, float]:
    """Fit HAR on every realised target and forecast variance for the session after the last bar."""
    design = har_design(m)
    target = np.log(day_variance(m).shift(-1))
    valid = design.notna().all(axis=1)
    known = valid & target.notna()
    b, s = _ols_smear(design.loc[known, HAR_COLUMNS].to_numpy(), target[known].to_numpy())
    newest = design[HAR_COLUMNS].iloc[[-1]].to_numpy()
    var = float(_ols_predict(b, s, newest)[0])
    return {
        "var": var,
        "daily_sigma": float(np.sqrt(var)),
        "annualised_vol": float(np.sqrt(var * TRADING_DAYS)),
        "smear": s,
        "coef": dict(zip(["const", *HAR_COLUMNS], map(float, b))),
    }


def vol_metrics(fc: pd.DataFrame) -> pd.DataFrame:
    """QLIKE / log-error comparison of the variance forecasts (lower is better)."""
    df = fc.dropna()
    rows = {}
    for col in ("var_har", "var_vix_only", "var_vix_raw"):
        ratio = df["realized_var"] / df[col]
        err = np.log(df["realized_var"]) - np.log(df[col])
        rows[col] = {
            "n": len(df),
            "qlike": float((ratio - np.log(ratio) - 1).mean()),
            "log_rmse": float(np.sqrt((err**2).mean())),
            "mean_realized_over_pred": float(ratio.mean()),
            "corr_log": float(np.corrcoef(np.log(df["realized_var"]), np.log(df[col]))[0, 1]),
        }
    return pd.DataFrame(rows).T


def vol_edge(vix: pd.Series, var_pred: pd.Series, window: int = TRADING_DAYS) -> pd.DataFrame:
    """Implied (VIX) over forecast vol, plus its trailing percentile rank (past + current only)."""
    ratio = (vix / 100.0) / np.sqrt(var_pred * TRADING_DAYS)
    pct = ratio.rolling(window, min_periods=window // 2).rank(pct=True)
    return pd.DataFrame({"implied_over_forecast": ratio, "edge_pct": pct})


def live_edge_pct(ratio_now: float, past_ratios: pd.Series, window: int = TRADING_DAYS) -> float:
    """Percentile of today's implied/forecast ratio among the previous window-1 sessions (as vol_edge)."""
    past = past_ratios.dropna().to_numpy()[-(window - 1):]
    if len(past) + 1 < window // 2 or not np.isfinite(ratio_now):
        return float("nan")
    return float((np.sum(past <= ratio_now) + 1) / (len(past) + 1))

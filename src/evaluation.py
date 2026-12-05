"""Statistical and economic evaluation."""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm


def r2_oos(y: pd.Series, f: pd.Series, bench: pd.Series) -> float:
    """Campbell-Thompson out-of-sample R2 against the historical-mean (EH) forecast."""
    idx = y.dropna().index.intersection(f.dropna().index).intersection(bench.dropna().index)
    if len(idx) == 0:
        return float("nan")
    e_m, e_b = y[idx] - f[idx], y[idx] - bench[idx]
    return float(1 - (e_m ** 2).sum() / (e_b ** 2).sum())


def clark_west(y: pd.Series, f: pd.Series, bench: pd.Series, lags: int = 12) -> float:
    """One-sided p-value of the Clark-West (2007) MSPE-adjusted test, Newey-West(12) errors.

    Overlapping 12-month returns make forecast errors autocorrelated, hence the HAC lags.
    """
    idx = y.dropna().index.intersection(f.dropna().index).intersection(bench.dropna().index)
    if len(idx) < 24:
        return float("nan")
    adj = (y[idx] - bench[idx]) ** 2 - ((y[idx] - f[idx]) ** 2 - (bench[idx] - f[idx]) ** 2)
    res = sm.OLS(adj.values, np.ones(len(adj))).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    from scipy.stats import norm
    return float(1 - norm.cdf(res.tvalues[0]))


def stars(p: float) -> str:
    if p != p:
        return ""
    return "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.10 else ""


# ------------------------------------------------------------------ trading
def strategy(fc_annual: pd.Series, r_month: pd.Series, gamma: float = 5.0, decay: float = 0.05,
             w_min: float = -1.0, w_max: float = 2.0, cost_bp: float = 0.0, warmup: int = 60) -> pd.DataFrame:
    """Monthly mean-variance timing of one constant-maturity bond against T-bills.

    At origin t the investor holds w_t = E_t[r_{t+1}] / (gamma * var_t), winsorised to [-1, 2]
    (Bianchi et al. 2021). E_t[r_{t+1}] = annual forecast / 12. var_t is an exponentially
    weighted variance of past monthly excess returns (decay 0.05) using only returns realised
    by t. Holding one month avoids the overlapping-return problem of 12-month holding periods.
    Trading cost: cost_bp basis points per unit of notional traded.
    """
    r = r_month.copy()
    var = pd.Series(np.nan, index=r.index)
    hist = r.shift(1)  # return of month t-1 -> t is known at t
    v = hist.iloc[:warmup].var()
    for i, t in enumerate(r.index):
        x = hist.iloc[i]
        if i >= warmup and pd.notna(x):
            v = (1 - decay) * v + decay * x ** 2
        var.iloc[i] = v
    idx = fc_annual.dropna().index.intersection(r.dropna().index)
    w = (fc_annual[idx] / 12.0 / (gamma * var[idx])).clip(w_min, w_max)
    dw = w.diff().abs().fillna(w.abs())
    gross = w * r[idx]
    net = gross - cost_bp / 1e4 * dw
    return pd.DataFrame({"w": w, "gross": gross, "net": net, "turnover": dw})


def perf(ret: pd.Series, gamma: float = 5.0, turnover: pd.Series | None = None) -> dict:
    """Annualised performance of a monthly excess-return series."""
    mu, sd = ret.mean() * 12, ret.std() * np.sqrt(12)
    wealth = np.exp(ret.cumsum())
    mdd = float((wealth / wealth.cummax() - 1).min())
    out = {"Mean (%)": 100 * mu, "Vol (%)": 100 * sd, "Sharpe": mu / sd if sd > 0 else np.nan,
           "Max DD (%)": 100 * mdd, "CER (%)": 100 * (mu - gamma / 2 * sd ** 2)}
    if turnover is not None:
        out["Turnover (x/yr)"] = float(turnover.mean() * 12)
    return out


def sharpe_diff_test(a: pd.Series, b: pd.Series, block: int = 12, reps: int = 5000, seed: int = 0):
    """Difference in annualised Sharpe ratios (a minus b) with a circular block bootstrap.

    Resamples blocks of `block` months jointly from both return series, which keeps their
    correlation and the autocorrelation within each block. Returns the point estimate, a 95%
    percentile interval and the two-sided p-value of H0: equal Sharpe ratios.
    """
    x = pd.concat([a, b], axis=1).dropna().values
    T = len(x)

    def sr_diff(m):
        mu, sd = m.mean(0), m.std(0, ddof=1)
        return float(np.sqrt(12) * (mu[0] / sd[0] - mu[1] / sd[1]))

    est = sr_diff(x)
    rng = np.random.default_rng(seed)
    nb = int(np.ceil(T / block))
    draws = np.empty(reps)
    for k in range(reps):
        starts = rng.integers(0, T, nb)
        idx = (starts[:, None] + np.arange(block)[None, :]).ravel()[:T] % T
        draws[k] = sr_diff(x[idx])
    lo, hi = np.percentile(draws, [2.5, 97.5])
    centred = draws - draws.mean()
    pval = float(np.mean(np.abs(centred) >= abs(est)))
    return est, float(lo), float(hi), pval

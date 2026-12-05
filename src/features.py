"""Targets and predictors.

Notation (all logs, decimal):
  p(n)_t   = -n * y(n)_t                     log price of an n-year zero-coupon bond
  f(n)_t   = p(n-1)_t - p(n)_t                one-year forward rate for year n (f(1) = y(1))
  rx(n)_t  = p(n-1)_{t+12} - p(n)_t - y(1)_t  one-year excess return, KNOWN ONLY AT t+12

The target row for forecast origin t therefore holds a value that is only realised 12 months
later. backtest.py never trains on a row whose target is not yet realised.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import svensson_yield

MATURITIES = [2, 3, 4, 5, 7, 10]


def forwards_and_targets(gsw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    y = gsw[[f"y{n}" for n in range(1, 11)]]
    p = pd.DataFrame({n: -n * y[f"y{n}"] for n in range(1, 11)})
    fwd = pd.DataFrame({"f1": y["y1"]})
    for n in range(2, 11):
        fwd[f"f{n}"] = p[n - 1] - p[n]
    rx = pd.DataFrame({f"rx{n}": p[n - 1].shift(-12) - p[n] - y["y1"] for n in MATURITIES})
    return fwd, rx


def monthly_bond_excess_returns(gsw: pd.DataFrame, rf_annual_pct: pd.Series) -> pd.DataFrame:
    """One-month log excess return of a constant-maturity n-year zero, realised at t+1.

    r(n)_{t+1} = p(n - 1/12)_{t+1} - p(n)_t - rf_t, with rf_t the 3-month T-bill rate
    (FRED-MD TB3MS, % p.a.) converted to a monthly log rate. Row t holds the return earned
    over month t -> t+1, so it is realised at t+1.
    """
    rf = np.log1p(rf_annual_pct.reindex(gsw.index).ffill() / 100.0) / 12.0
    out = {}
    for n in MATURITIES:
        p_now = -n * gsw[f"y{n}"]
        p_next = -(n - 1 / 12) * svensson_yield(gsw, n - 1 / 12)
        out[f"r{n}"] = p_next.shift(-1) - p_now - rf
    return pd.DataFrame(out)


def macro_panel(trans: pd.DataFrame, index: pd.PeriodIndex) -> pd.DataFrame:
    """Macro predictors available at forecast origin t: FRED-MD values for month t-1.

    FRED-MD released in month t covers data through t-1, so the one-month shift imposes the
    publication lag. (The real-time experiment replaces this with the actual vintage.)
    """
    return trans.shift(1).reindex(index)

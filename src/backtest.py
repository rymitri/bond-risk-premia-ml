"""Expanding-window, pseudo out-of-sample forecasting loop.

Rules that keep the exercise free of look-ahead bias and leakage:
  1. At a refit date R, a training row s is used only if its 12-month target is realised by R,
     i.e. s <= R - 12 months. (Using rows up to R would train on returns not yet observed.)
  2. Hyperparameters are chosen on the LAST 15% of those rows (time-ordered, never shuffled),
     with a 12-month purge between the fitting block and the validation block so that no
     fitting target overlaps a validation target.
  3. Imputation, scaling, PCA and every model are fitted on training rows only.
  4. Macro predictors at origin t are the data released by t (one-month publication lag);
     in the real-time run they come from the FRED-MD vintage published in month t.
Models are re-estimated every January and used for the following 12 forecast origins.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from .models import FWD, Spec

VAL_FRAC = 0.15
GAP = 12
MAX_MISSING = 0.10


def _score(y_true, y_pred, scale):
    return float(np.mean(((y_true - y_pred) / scale) ** 2))


def _build(spec: Spec, params: dict, n_cols: int, validating: bool):
    est = spec.build(params, n_cols)
    if validating:
        try:
            est.set_params(model__n_seeds=3)   # cheaper seed-ensemble while tuning
        except ValueError:
            pass
    return est


def _one_window(spec: Spec, R: pd.Period, origins: list[pd.Period], feats_at: Callable,
                Y: pd.DataFrame, keep_model: bool, gap: int = GAP):
    """Fit on everything known at R; forecast the origins in this window."""
    Xk = feats_at(R)                                        # predictors as known at R
    tr = [s for s in Xk.index if s <= R - gap and s in Y.index and Y.loc[s].notna().all()]
    Xtr, Ytr = Xk.loc[tr], Y.loc[tr]
    Xtr = Xtr[Xtr[FWD].notna().all(axis=1)]
    Ytr = Ytr.loc[Xtr.index]
    if spec.inputs == "macro":                              # drop sparse macro series (training window only)
        macro = [c for c in Xtr.columns if c not in FWD]
        good = [c for c in macro if Xtr[c].isna().mean() <= MAX_MISSING]
        use = FWD + good
    else:
        use = FWD
    Xtr = Xtr[use]
    scale = Ytr.std().values

    grid = spec.grid_points()
    best = grid[0]
    if len(grid) > 1:
        n = len(Xtr)
        v0 = int(np.floor(n * (1 - VAL_FRAC)))
        fit_idx = Xtr.index[: max(v0 - gap, 24)]
        val_idx = Xtr.index[v0:]
        scores = []
        for p in grid:
            m = _build(spec, p, len(use), True).fit(Xtr.loc[fit_idx], Ytr.loc[fit_idx].values)
            scores.append(_score(Ytr.loc[val_idx].values, m.predict(Xtr.loc[val_idx]), scale))
        best = grid[int(np.argmin(scores))]
    model = _build(spec, best, len(use), False).fit(Xtr, Ytr.values)

    preds = {}
    for t in origins:
        xt = feats_at(t)
        row = xt.reindex(columns=use).loc[[t]]
        preds[t] = np.ravel(model.predict(row))
    out = pd.DataFrame(preds, index=Y.columns).T
    return out, {"refit": str(R), **{k: str(v) for k, v in best.items()}}, ((model, use, Xtr) if keep_model else None)


def run(spec: Spec, feats_at: Callable, Y: pd.DataFrame, first: pd.Period, last: pd.Period,
        n_jobs: int = 2, gap: int = GAP):
    """gap=12 is the correct design. gap=1 deliberately reproduces a common look-ahead error:
    training on origins whose 12-month return is not yet observed (used only in the leakage test)."""
    """Forecasts for every origin first..last. Returns (forecasts, chosen hyperparameters, last model)."""
    origins = pd.period_range(first, last, freq="M")
    windows, cur = [], []
    for t in origins:
        if cur and t.month == 1:
            windows.append(cur)
            cur = []
        cur.append(t)
    windows.append(cur)
    res = Parallel(n_jobs=n_jobs)(delayed(_one_window)(spec, w[0], w, feats_at, Y, i == len(windows) - 1, gap)
                               for i, w in enumerate(windows))
    fc = pd.concat([r[0] for r in res]).sort_index()
    hp = pd.DataFrame([r[1] for r in res])
    last_model = res[-1][2]
    return fc, hp, last_model

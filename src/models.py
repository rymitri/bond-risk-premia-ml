"""Model zoo, from naive to deep.

Every model is a `Spec`: a name, the predictor set it uses, a factory that builds an sklearn
estimator for a given hyperparameter dict, and a grid. Hyperparameters are chosen on a
sequential (time-ordered) validation block inside each training window; see backtest.py.
All models predict the six maturities jointly (multi-output).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import product
from typing import Callable

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin, clone
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, LinearRegression
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import FunctionTransformer, Pipeline
from sklearn.preprocessing import StandardScaler

FWD = [f"f{n}" for n in range(1, 11)]
CP_FWD = [f"f{n}" for n in range(1, 6)]


class Winsorizer(BaseEstimator, TransformerMixin):
    """Clip each input at its 1st/99th percentile in the TRAINING window.

    Keeps extreme prints (e.g. the April 2020 payrolls collapse) from pushing a model far
    outside the range it was trained on. Quantiles are learned in fit(), so no test data leak in.
    """

    def __init__(self, q: float = 0.01):
        self.q = q

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.lo_ = np.nanquantile(X, self.q, axis=0)
        self.hi_ = np.nanquantile(X, 1 - self.q, axis=0)
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.lo_, self.hi_)


def prep() -> Pipeline:
    """Winsorising, imputation and scaling, always fitted on the training window only."""
    return Pipeline([("winsor", Winsorizer()),
                     ("impute", SimpleImputer(strategy="median")),
                     ("scale", StandardScaler())])


class ColumnSelector(BaseEstimator, TransformerMixin):
    """Keep a fixed list of columns (used by the Cochrane-Piazzesi model)."""

    def __init__(self, cols=None):
        self.cols = cols

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return X[self.cols]


class HistMean(BaseEstimator, RegressorMixin):
    """Expectations-hypothesis benchmark: constant risk premium = training-sample mean."""

    def fit(self, X, y):
        self.mu_ = np.asarray(y).mean(axis=0)
        return self

    def predict(self, X):
        return np.tile(self.mu_, (len(X), 1))


class SeedEnsemble(BaseEstimator, RegressorMixin):
    """Average of identical networks trained from different random initialisations."""

    def __init__(self, base=None, n_seeds: int = 10):
        self.base = base
        self.n_seeds = n_seeds

    def fit(self, X, y):
        self.models_ = []
        for s in range(self.n_seeds):
            m = clone(self.base)
            m.set_params(regressor__random_state=s)
            self.models_.append(m.fit(X, y))
        return self

    def predict(self, X):
        return np.mean([m.predict(X) for m in self.models_], axis=0)


def _mlp(hidden, alpha):
    net = MLPRegressor(hidden_layer_sizes=hidden, alpha=alpha, activation="relu", solver="adam",
                       learning_rate_init=1e-3, max_iter=400, tol=1e-5, n_iter_no_change=20,
                       early_stopping=False)  # no shuffled early-stopping split: it would leak
    return TransformedTargetRegressor(regressor=net, transformer=StandardScaler())


@dataclass
class Spec:
    name: str
    inputs: str                      # "yields" or "macro"
    build: Callable[..., object]     # build(params, macro_cols) -> estimator
    grid: dict = field(default_factory=dict)
    family: str = ""

    def grid_points(self):
        if not self.grid:
            return [{}]
        keys = list(self.grid)
        return [dict(zip(keys, v)) for v in product(*(self.grid[k] for k in keys))]


def _pipe(est):
    return Pipeline([("prep", prep()), ("model", est)])


def specs(n_seeds: int = 10) -> list[Spec]:
    s = [
        Spec("EH (historical mean)", "yields", lambda p, m: HistMean(), family="Benchmark"),
        Spec("CP (OLS, 5 forwards)", "yields",
             lambda p, m: Pipeline([("sel", ColumnSelector(CP_FWD)), ("prep", prep()), ("ols", LinearRegression())]),
             family="Linear"),
        Spec("PCR (3 PCs of forwards)", "yields",
             lambda p, m: _pipe(Pipeline([("pca", PCA(3)), ("ols", LinearRegression())])), family="Linear"),
        Spec("PLS (forwards)", "yields", lambda p, m: _pipe(PLSRegression(p["k"], scale=False)),
             {"k": [1, 2, 3, 4, 5]}, family="Linear"),
        Spec("Elastic net (forwards)", "yields",
             lambda p, m: _pipe(ElasticNet(alpha=p["a"], l1_ratio=p["l1"], max_iter=20000)),
             {"a": [1e-4, 1e-3, 1e-2], "l1": [0.1, 0.5, 0.9]}, family="Penalised linear"),
        Spec("Extreme trees (forwards)", "yields",
             lambda p, m: _pipe(ExtraTreesRegressor(300, min_samples_leaf=p["leaf"], max_features=p["mf"],
                                                    random_state=0, n_jobs=1)),
             {"leaf": [5, 20], "mf": [0.3, 1.0]}, family="Trees"),
        Spec("Neural net (forwards)", "yields",
             lambda p, m: _pipe(SeedEnsemble(_mlp(p["h"], p["a"]), n_seeds)),
             {"h": [(3,), (8,), (32, 16, 8)], "a": [1e-3, 1e-2, 1e-1]}, family="Neural net"),
        # ---- forwards + macro
        Spec("PCR (3 yield PCs + 8 macro PCs)", "macro",
             lambda p, m: Pipeline([("prep", prep()), ("ct", _fwd_plus_pcs(m)), ("ols", LinearRegression())]),
             family="Linear"),
        Spec("Elastic net (forwards + macro)", "macro",
             lambda p, m: _pipe(ElasticNet(alpha=p["a"], l1_ratio=p["l1"], max_iter=20000)),
             {"a": [1e-3, 1e-2, 1e-1], "l1": [0.1, 0.5, 0.9]}, family="Penalised linear"),
        Spec("Extreme trees (forwards + macro)", "macro",
             lambda p, m: _pipe(ExtraTreesRegressor(300, min_samples_leaf=p["leaf"], max_features=p["mf"],
                                                    random_state=0, n_jobs=1)),
             {"leaf": [5, 20], "mf": [0.1, 0.3]}, family="Trees"),
        Spec("Neural net (forwards + macro)", "macro",
             lambda p, m: _pipe(SeedEnsemble(_mlp(p["h"], p["a"]), n_seeds)),
             {"h": [(32,), (32, 16, 8)], "a": [1e-2, 1e-1, 1.0]}, family="Neural net"),
    ]
    return s


def _fwd_plus_pcs(n_cols: int):
    """After prep (numpy array, forwards first): 3 PCs of the forwards (level, slope, curvature)
    plus 8 PCs of the macro block (Ludvigson-Ng style). Using the 10 raw forwards in OLS is
    ill-conditioned (they are almost collinear) and explodes when rates leave the training range."""
    return ColumnTransformer([("fwd", PCA(3), list(range(10))),
                              ("pcs", PCA(8), list(range(10, n_cols)))])

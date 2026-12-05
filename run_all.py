"""Reproduce every number, table and figure in the manuscript.

    python run_all.py            # full run (downloads data on first use)
    python run_all.py --quick    # smoke test: 3-seed ensembles, 2015+ only

Forecasts are cached in results/forecasts/; delete that folder to recompute from scratch.
"""
from __future__ import annotations

import argparse
import pickle
import re
import time
from pathlib import Path

import pandas as pd

from src import backtest, data, features, models, report

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
FC = OUT / "forecasts"
PROC = ROOT / "data" / "processed"
for d in (OUT, FC, PROC, OUT / "tables", OUT / "figures"):
    d.mkdir(parents=True, exist_ok=True)

OOS_START = pd.Period("1990-01", "M")      # first forecast origin (revised data)
RT_START = pd.Period("2000-01", "M")       # first origin with a FRED-MD real-time vintage
LEAK_TEST = ["EH (historical mean)", "CP (OLS, 5 forwards)", "Elastic net (forwards + macro)",
             "Extreme trees (forwards + macro)", "Neural net (forwards + macro)"]


def slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def macro_block(trans: pd.DataFrame, index) -> pd.DataFrame:
    """Macro predictors at origin t = values for month t-1 (publication lag).
    Short gaps at the end of a vintage (ragged edge) are carried forward up to two months."""
    return features.macro_panel(trans.ffill(limit=2), index)


# ---------------------------------------------------------------- feature providers
# Module-level so joblib workers can import them.
_REV: pd.DataFrame | None = None
_RT: dict | None = None
_FWD: pd.DataFrame | None = None


def feats_revised(t):
    return _REV


def feats_realtime(t):
    global _RT, _FWD
    if _RT is None:
        with open(PROC / "realtime_macro.pkl", "rb") as f:
            _RT, _FWD = pickle.load(f)
    v = max(k for k in _RT if k <= t)          # newest vintage published by month t
    m = _RT[v]
    idx = _FWD.index[_FWD.index <= t]
    return pd.concat([_FWD.loc[idx], m.reindex(idx)], axis=1)


def main(quick: bool = False):
    global _REV
    t0 = time.time()
    gsw = data.load_gsw_monthly()
    fwd, rx = features.forwards_and_targets(gsw)
    raw, trans = data.load_fredmd_current()
    rx = rx.dropna()
    last = rx.index[-1]
    rmon = features.monthly_bond_excess_returns(gsw, raw["TB3MS"])
    macro = macro_block(trans, fwd.index)
    _REV = pd.concat([fwd, macro], axis=1)
    pd.to_pickle({"gsw": gsw, "fwd": fwd, "rx": rx, "rmon": rmon, "macro": macro,
                  "fredmd_vintage": data.FREDMD_ASOF}, PROC / "panel.pkl")

    # real-time macro panels, one per FRED-MD vintage
    if not (PROC / "realtime_macro.pkl").exists():
        rt = {}
        for v, b in data.fredmd_vintages().items():
            _, tr = data.read_fredmd(b)
            tr = tr[tr.index < v]                       # a vintage only contains data before its month
            rt[v] = macro_block(tr, fwd.index[fwd.index <= v])
        with open(PROC / "realtime_macro.pkl", "wb") as f:
            pickle.dump((rt, fwd), f)

    first = pd.Period("2015-01", "M") if quick else OOS_START
    specs = models.specs(n_seeds=3 if quick else 10)
    tag = "quick_" if quick else ""
    for spec in specs:
        path = FC / f"{tag}rev_{slug(spec.name)}.csv"
        model_pkl = FC / f"{tag}model_rev_{slug(spec.name)}.pkl"
        if path.exists() and (spec.inputs != "macro" or model_pkl.exists()):
            continue                                    # cached (macro models also need their fitted object)
        s = time.time()
        fc, hp, last_model = backtest.run(spec, feats_revised, rx, first, last)
        fc.to_csv(path)
        hp.to_csv(FC / f"{tag}hp_rev_{slug(spec.name)}.csv", index=False)
        if spec.inputs == "macro":
            pd.to_pickle(last_model, model_pkl)
        print(f"{spec.name:<38s} revised   {time.time() - s:6.0f}s", flush=True)

    rt_first = pd.Period("2015-01", "M") if quick else RT_START
    for spec in specs:
        if spec.inputs != "macro" and spec.name != "EH (historical mean)":
            continue
        path = FC / f"{tag}rt_{slug(spec.name)}.csv"
        if path.exists():
            continue
        s = time.time()
        fc, hp, _ = backtest.run(spec, feats_realtime, rx, rt_first, last)
        fc.to_csv(path)
        hp.to_csv(FC / f"{tag}hp_rt_{slug(spec.name)}.csv", index=False)
        print(f"{spec.name:<38s} real-time {time.time() - s:6.0f}s", flush=True)

    # leakage experiment: train on origins whose 12-month return is not yet observed (gap = 1)
    if not quick:
        for spec in specs:
            if spec.name not in LEAK_TEST:
                continue
            path = FC / f"leak_{slug(spec.name)}.csv"
            if path.exists():
                continue
            s = time.time()
            fc, _, _ = backtest.run(spec, feats_revised, rx, first, last, gap=1)
            fc.to_csv(path)
            print(f"{spec.name:<38s} leak test {time.time() - s:6.0f}s", flush=True)

    report.build(quick=quick)
    print(f"done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    main(ap.parse_args().quick)

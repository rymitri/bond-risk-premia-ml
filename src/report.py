"""Tables and figures for the manuscript (reads cached forecasts; no re-estimation)."""
from __future__ import annotations

import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd

from . import data
from .evaluation import clark_west, perf, r2_oos, sharpe_diff_test, stars, strategy
from .features import MATURITIES
from .models import FWD, specs

ROOT = Path(__file__).resolve().parents[1]
FC = ROOT / "results" / "forecasts"
TAB = ROOT / "results" / "tables"
FIG = ROOT / "results" / "figures"
PROC = ROOT / "data" / "processed"

SHORT = {
    "EH (historical mean)": "EH", "CP (OLS, 5 forwards)": "CP", "PCR (3 PCs of forwards)": "PCR-3",
    "PLS (forwards)": "PLS", "Elastic net (forwards)": "ENet-Y", "Extreme trees (forwards)": "ET-Y",
    "Neural net (forwards)": "NN-Y", "PCR (3 yield PCs + 8 macro PCs)": "PCR-M",
    "Elastic net (forwards + macro)": "ENet-M", "Extreme trees (forwards + macro)": "ET-M",
    "Neural net (forwards + macro)": "NN-M",
}
COLORS = {"CP": "#8C8C8C", "PCR-3": "#B5B5B5", "PLS": "#D0D0D0", "ENet-Y": "#9EC5E8", "ET-Y": "#4A90C9",
          "NN-Y": "#1F4E79", "PCR-M": "#F4C08A", "ENet-M": "#F0A05A", "ET-M": "#D9711F", "NN-M": "#8A3B00",
          "Combo": "#2E7D32", "EH": "#4D4D4D"}
COMBO = ["ENet-Y", "ET-Y", "NN-Y", "ENet-M", "ET-M", "NN-M"]
SUBPERIODS = [("1990-2007", "1990-01", "2007-12"), ("2008-2019", "2008-01", "2019-12"),
              ("2020-2025", "2020-01", "2030-12")]


def slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def _load(prefix: str) -> dict[str, pd.DataFrame]:
    out = {}
    for s in specs():
        p = FC / f"{prefix}{slug(s.name)}.csv"
        if p.exists():
            df = pd.read_csv(p, index_col=0)
            df.index = pd.PeriodIndex(df.index, freq="M")
            out[SHORT[s.name]] = df
    if all(m in out for m in COMBO):           # equal-weight combination of the six ML forecasts
        out["Combo"] = sum(out[m] for m in COMBO) / len(COMBO)
    return out


def _r2_table(fc: dict, rx: pd.DataFrame, lo=None, hi=None, with_stars=True) -> pd.DataFrame:
    bench = fc["EH"]
    rows = {}
    for m, f in fc.items():
        if m == "EH":
            continue
        idx = f.index
        if lo:
            idx = idx[(idx >= pd.Period(lo, "M")) & (idx <= pd.Period(hi, "M"))]
        row = {}
        for n in MATURITIES:
            c = f"rx{n}"
            y, ff, b = rx[c].reindex(idx), f[c].reindex(idx), bench[c].reindex(idx)
            r = 100 * r2_oos(y, ff, b)
            row[f"{n}y"] = f"{r:.1f}{stars(clark_west(y, ff, b))}" if with_stars else r
        rows[m] = row
    return pd.DataFrame(rows).T


def _numeric(t: pd.DataFrame) -> pd.DataFrame:
    return t.apply(lambda col: col.astype(str).str.replace("*", "", regex=False).astype(float))


plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "font.family": "DejaVu Sans"})


def build(quick: bool = False):
    tag = "quick_" if quick else ""
    panel = pd.read_pickle(PROC / "panel.pkl")
    rx, rmon = panel["rx"], panel["rmon"]
    fc = _load(f"{tag}rev_")
    if "EH" not in fc:
        return
    start, end = fc["EH"].index[0], fc["EH"].index[-1]

    # ---- Table 1: data summary
    d = rx.loc[start:end]
    t1 = pd.DataFrame({"Mean (% p.a.)": 100 * d.mean(), "Std (%)": 100 * d.std(),
                       "AR(12)": [d[c].autocorr(12) for c in d]}).round(2)
    t1.index = [f"{c[2:]}y" for c in d.columns]
    t1.to_csv(TAB / f"{tag}table1_excess_returns.csv")

    # ---- Table 2: full-sample R2oos with Clark-West stars
    t2 = _r2_table(fc, rx)
    t2.to_csv(TAB / f"{tag}table2_r2oos.csv")
    t2n = _numeric(t2)

    # ---- Table 3: subperiods (average R2oos across maturities)
    t3 = pd.DataFrame({lab: _numeric(_r2_table(fc, rx, lo, hi)).mean(axis=1) for lab, lo, hi in SUBPERIODS}).round(1)
    t3["Full sample"] = t2n.mean(axis=1).round(1)
    t3.to_csv(TAB / f"{tag}table3_subperiods.csv")

    # ---- Table 4: economic value
    rows = []
    for n in (2, 5, 10):
        r = rmon[f"r{n}"].loc[:end]
        eh = {c: strategy(fc["EH"][f"rx{n}"], r, cost_bp=c) for c in (2, 10)}
        ce_eh = {c: perf(eh[c]["net"])["CER (%)"] for c in (2, 10)}
        bh = r.loc[start:end]
        p = perf(bh)
        rows.append({"Maturity": f"{n}y", "Model": "Buy & hold", "Sharpe": p["Sharpe"], "Max DD (%)": p["Max DD (%)"],
                     "Turnover (x/yr)": 0.0, "CER gain vs EH, 2bp (%)": p["CER (%)"] - ce_eh[2],
                     "CER gain vs EH, 10bp (%)": p["CER (%)"] - ce_eh[10]})
        for m in ["EH", "CP", "ENet-Y", "ET-Y", "NN-Y", "ENet-M", "ET-M", "NN-M", "Combo"]:
            if m not in fc:
                continue
            s2 = strategy(fc[m][f"rx{n}"], r, cost_bp=2)
            s10 = strategy(fc[m][f"rx{n}"], r, cost_bp=10)
            p2, p10 = perf(s2["net"], turnover=s2["turnover"]), perf(s10["net"])
            rows.append({"Maturity": f"{n}y", "Model": m, "Sharpe": p2["Sharpe"], "Max DD (%)": p2["Max DD (%)"],
                         "Turnover (x/yr)": p2["Turnover (x/yr)"],
                         "CER gain vs EH, 2bp (%)": p2["CER (%)"] - ce_eh[2],
                         "CER gain vs EH, 10bp (%)": p10["CER (%)"] - ce_eh[10]})
    t4 = pd.DataFrame(rows).round(2)
    t4.to_csv(TAB / f"{tag}table4_economic_value.csv", index=False)


    # ---- Table 8: sensitivity of the economic results (10-year bond) + Sharpe-difference tests
    r10 = rmon["r10"].loc[:end]
    rows = []
    for g in (3, 5, 10):
        for c in (0, 2, 10):
            ce_eh = perf(strategy(fc["EH"]["rx10"], r10, gamma=g, cost_bp=c)["net"], gamma=g)["CER (%)"]
            row = {"Risk aversion": g, "Cost (bp)": c,
                   "Buy & hold": perf(r10.loc[start:end], gamma=g)["CER (%)"] - ce_eh}
            for m in ["CP", "ENet-M", "ET-M", "NN-M", "Combo"]:
                if m in fc:
                    row[m] = perf(strategy(fc[m]["rx10"], r10, gamma=g, cost_bp=c)["net"], gamma=g)["CER (%)"] - ce_eh
            rows.append(row)
    pd.DataFrame(rows).round(2).to_csv(TAB / f"{tag}table8_sensitivity.csv", index=False)

    base = strategy(fc["EH"]["rx10"], r10, cost_bp=2)["net"]
    bh = r10.loc[base.index]
    rows = []
    for m in ["CP", "ENet-M", "ET-M", "NN-M", "Combo"]:
        if m not in fc:
            continue
        s = strategy(fc[m]["rx10"], r10, cost_bp=2)["net"].reindex(base.index)
        for lab, ref in [("vs EH", base), ("vs Buy & hold", bh)]:
            d, lo, hi, pv = sharpe_diff_test(s, ref)
            rows.append({"Model": m, "Comparison": lab, "Sharpe difference": d, "95% CI low": lo,
                         "95% CI high": hi, "p-value": pv})
    pd.DataFrame(rows).round(3).to_csv(TAB / f"{tag}table9_sharpe_tests.csv", index=False)

    # ---- Table 5: real-time vs revised macro data (same origins)
    rt = _load(f"{tag}rt_")
    if "EH" in rt:
        lo, hi = str(rt["EH"].index[0]), str(rt["EH"].index[-1])
        rows = {}
        for m in ["PCR-M", "ENet-M", "ET-M", "NN-M"]:
            if m in rt:
                rev = _numeric(_r2_table({"EH": fc["EH"], m: fc[m]}, rx, lo, hi)).loc[m]
                real = _numeric(_r2_table({"EH": rt["EH"], m: rt[m]}, rx, lo, hi)).loc[m]
                rows[(m, "Revised data")] = rev
                rows[(m, "Real-time vintages")] = real
                rows[(m, "Look-ahead gain")] = rev - real
        t5 = pd.DataFrame(rows).T.round(1)
        t5["Avg"] = t5.mean(axis=1).round(1)
        t5.to_csv(TAB / f"{tag}table5_realtime.csv")

    # ---- Table 7: leakage test (training on origins whose return is not yet realised)
    lk = {}
    for s_ in specs():
        p = FC / f"leak_{slug(s_.name)}.csv"
        if p.exists():
            df = pd.read_csv(p, index_col=0)
            df.index = pd.PeriodIndex(df.index, freq="M")
            lk[SHORT[s_.name]] = df
    if "EH" in lk:
        proper = _numeric(_r2_table(fc, rx)).mean(axis=1)
        leaky = _numeric(_r2_table(lk, rx)).mean(axis=1)
        t7 = pd.DataFrame({"Correct (train on realised returns only)": proper.reindex(leaky.index),
                           "Leaky (train on returns not yet realised)": leaky}).round(1)
        t7["Spurious gain"] = (t7.iloc[:, 1] - t7.iloc[:, 0]).round(1)
        t7.to_csv(TAB / f"{tag}table7_leakage.csv")
        fig, ax = plt.subplots(figsize=(8, 3.8))
        yy = np.arange(len(t7))
        ax.barh(yy + 0.2, t7.iloc[:, 0], 0.4, color="#1F4E79", label="Correct: train only on realised returns")
        ax.barh(yy - 0.2, t7.iloc[:, 1], 0.4, color="#C0392B", label="Leaky: train on returns not yet realised")
        for i, (a, b) in enumerate(zip(t7.iloc[:, 0], t7.iloc[:, 1])):
            ax.text(max(a, b, 0) + 1, i, f"+{b - a:.0f} pp", va="center", fontsize=9)
        ax.axvline(0, color="black", lw=0.8)
        ax.set_yticks(yy, t7.index)
        ax.set_xlabel("Average out-of-sample R² across maturities (%)")
        ax.set_title("A one-line look-ahead error manufactures predictability", fontsize=10)
        ax.set_xlim(right=max(t7.iloc[:, 1].max(), 0) + 10)
        ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2)
        fig.tight_layout(); fig.savefig(FIG / f"{tag}fig3_leakage.png", dpi=200); plt.close(fig)

    # ---- Appendix: chosen hyperparameters
    hp = []
    for s in specs():
        p = FC / f"{tag}hp_rev_{slug(s.name)}.csv"
        if p.exists() and s.grid:
            h = pd.read_csv(p).drop(columns="refit")
            hp.append({"Model": SHORT[s.name],
                       "Most chosen": ", ".join(f"{k}={v}" for k, v in h.mode().iloc[0].items()),
                       "Share of windows": round((h == h.mode().iloc[0]).all(axis=1).mean(), 2)})
    pd.DataFrame(hp).to_csv(TAB / f"{tag}tableA1_hyperparameters.csv", index=False)

    _figures(fc, rx, rmon, t2n, t4, tag, start, end)


def _figures(fc, rx, rmon, t2n, t4, tag, start, end):
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "font.family": "DejaVu Sans"})
    # Fig 1: R2oos by maturity
    fig, ax = plt.subplots(figsize=(9, 4))
    models = [m for m in ["CP", "PCR-3", "ENet-Y", "ET-Y", "NN-Y", "PCR-M", "ENet-M", "ET-M", "NN-M", "Combo"] if m in t2n.index]
    w = 0.8 / len(models)
    x = np.arange(len(MATURITIES))
    for i, m in enumerate(models):
        ax.bar(x + i * w - 0.4 + w / 2, t2n.loc[m], w, label=m, color=COLORS[m])
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(x, [f"{n}-year bond" for n in MATURITIES])
    ax.set_ylabel("Out-of-sample R² vs EH (%)")
    ax.set_ylim(t2n.loc[models].values.min() - 5, max(t2n.loc[models].values.max(), 0) + 5)
    ax.legend(ncol=6, fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    ax.set_title(f"Out-of-sample R² vs historical mean, forecasts {start} to {end}\n"
                 "-Y: forward rates only; -M: forward rates + 120 macro series; below 0 = worse than the mean",
                 fontsize=10)
    fig.tight_layout(); fig.savefig(FIG / f"{tag}fig1_r2oos.png", dpi=200); plt.close(fig)

    # Fig 2: cumulative difference in squared errors (EH minus model), scaled by return variance
    fig, ax = plt.subplots(figsize=(9, 4))
    bench = fc["EH"]
    for m in [m for m in ["CP", "ET-Y", "NN-Y", "ET-M", "NN-M", "Combo"] if m in fc]:
        tot = 0
        for n in MATURITIES:
            c = f"rx{n}"
            idx = fc[m].index
            v = rx[c].loc[idx].var()
            tot = tot + ((rx[c].loc[idx] - bench[c].loc[idx]) ** 2 - (rx[c].loc[idx] - fc[m][c].loc[idx]) ** 2) / v
        cs = (tot / len(MATURITIES)).cumsum()
        ax.plot(cs.index.to_timestamp(), cs.values, label=m, color=COLORS[m], lw=1.6)
    ax.axhline(0, color="black", lw=0.8)
    ax.axvspan(pd.Timestamp("2021-01-01"), pd.Timestamp("2022-12-31"), color="#E5E5E5", zorder=0)
    ax.text(pd.Timestamp("2020-09-01"), ax.get_ylim()[1] * 0.97, "shaded: forecasts\nmade in 2021-22",
            fontsize=8, ha="right", va="top")
    ax.set_ylabel("Cumulative ΔSSE vs EH (scaled)")
    ax.set_title("Cumulative forecast advantage over the historical mean (all maturities)\n"
                 "rising = model beating the mean; falling = losing to it", fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(FIG / f"{tag}fig2_cumulative_sse.png", dpi=200); plt.close(fig)

    # Fig 3: strategy wealth, 10-year bond, net of 2bp costs
    fig, ax = plt.subplots(figsize=(9, 4))
    r = rmon["r10"].loc[start:end]
    bh = np.exp(r.cumsum())
    ax.plot(bh.index.to_timestamp(), bh.values, label="Buy & hold 10y", color="black", lw=1.2, ls="--")
    for m in [m for m in ["EH", "CP", "ET-M", "NN-M", "Combo"] if m in fc]:
        s = strategy(fc[m]["rx10"], rmon["r10"].loc[:end], cost_bp=2)
        wlth = np.exp(s["net"].cumsum())
        ax.plot(wlth.index.to_timestamp(), wlth.values, label=m, color=COLORS.get(m, "#4D4D4D"), lw=1.5)
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_yticks([0.75, 1, 1.5, 2, 3, 4])
    ax.set_ylabel("Growth of $1 in excess of T-bills (log scale)")
    ax.set_title("Mean-variance timing of the 10-year bond, net of 2bp trading costs")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(FIG / f"{tag}fig4_strategy_10y.png", dpi=200); plt.close(fig)

    # Fig 4: grouped permutation importance of the final macro models
    groups = data.fredmd_groups()
    imp = {}
    for m, nm in [("ET-M", "extreme_trees_forwards_macro"), ("NN-M", "neural_net_forwards_macro")]:
        p = FC / f"{tag}model_rev_{nm}.pkl"
        if not p.exists():
            continue
        model, use, Xtr = pd.read_pickle(p)
        X = Xtr.iloc[-120:]
        Y = rx.loc[X.index]
        sd = Y.std().values
        base = np.mean(((Y.values - model.predict(X)) / sd) ** 2)
        g = {"Forward rates": FWD}
        for c in use:
            if c not in FWD:
                g.setdefault(groups.get(c, "Other"), []).append(c)
        rng = np.random.default_rng(0)
        res = {}
        for name, cols in g.items():
            vals = []
            for _ in range(5):
                Xp = X.copy()
                perm = rng.permutation(len(Xp))
                Xp[cols] = Xp[cols].values[perm]
                vals.append(np.mean(((Y.values - model.predict(Xp)) / sd) ** 2) - base)
            res[name] = np.mean(vals)
        s = pd.Series(res).clip(lower=0)
        imp[m] = s / s.sum()
    if imp:
        df = pd.DataFrame(imp).fillna(0).sort_values(list(imp)[-1])
        df.to_csv(TAB / f"{tag}table6_importance.csv")
        fig, ax = plt.subplots(figsize=(8, 4.2))
        yy = np.arange(len(df))
        for i, m in enumerate(df.columns):
            ax.barh(yy + (i - 0.5) * 0.38, df[m] * 100, 0.38, label=m, color=COLORS[m])
        ax.set_yticks(yy, df.index)
        ax.set_xlabel("Share of total permutation importance (%)")
        ax.set_title("Which inputs drive the macro models\n(grouped permutation importance, final model, last 10 training years)",
                     fontsize=10)
        ax.legend(frameon=False)
        fig.tight_layout(); fig.savefig(FIG / f"{tag}fig5_importance.png", dpi=200); plt.close(fig)

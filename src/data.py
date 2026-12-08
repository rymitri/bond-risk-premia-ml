"""Data download and construction.

All data come from public, official sources and are downloaded on first run:
  * Gurkaynak-Sack-Wright (GSW) nominal zero-coupon Treasury curve, Federal Reserve Board.
  * FRED-MD monthly macro database (McCracken and Ng, 2016), Federal Reserve Bank of St. Louis,
    in its latest vintage and in historical real-time vintages (1999-08 onwards).

Nothing here looks into the future: every function returns data indexed by the month in which
the information was available, and the forecasting loop (backtest.py) enforces the time ordering.
"""
from __future__ import annotations

import io
import re
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
SNAP = ROOT / "data" / "snapshot"          # small frozen copies committed to the repository
RAW.mkdir(parents=True, exist_ok=True)
SNAP.mkdir(parents=True, exist_ok=True)

# Data versions used in the manuscript. Re-running with refresh=True pulls the newest data instead.
FREDMD_ASOF = "2026-11"
GSW_END = "2026-11"

URLS = {
    "gsw": "https://www.federalreserve.gov/data/yield-curve-tables/feds200628.csv",
    "fredmd_vint_1999_2014": "https://www.stlouisfed.org/-/media/project/frbstl/stlouisfed/research/fred-md/historical_fred-md.zip",
    "fredmd_vint_2015_2025": "https://www.stlouisfed.org/-/media/project/frbstl/stlouisfed/research/fred-md/historical-vintages-of-fred-md-2015-01-to-2025-12.zip",
    "fredmd_appendix": "https://www.stlouisfed.org/-/media/project/frbstl/stlouisfed/research/fred-md/fred-md_appendix0324.zip",
}
HEADERS: dict = {}


def download(key: str, fname: str | None = None) -> Path:
    """Download a source file once and cache it under data/raw/."""
    url = URLS[key]
    path = RAW / (fname or url.split("/")[-1].split("?")[0])
    if not path.exists() or path.stat().st_size == 0:
        for attempt in range(5):
            try:
                r = requests.get(url, headers=HEADERS, timeout=300)
                r.raise_for_status()
                break
            except requests.RequestException:
                if attempt == 4:
                    raise
                time.sleep(5 * (attempt + 1))
        path.write_bytes(r.content)
    return path


# ---------------------------------------------------------------- yields (GSW)
def load_gsw_monthly(refresh: bool = False) -> pd.DataFrame:
    """Month-end GSW Svensson parameters and zero yields (decimal, continuously compounded).

    Index: month-end date. Columns: BETA0..BETA3, TAU1, TAU2 and y1..y10 (annual maturities).
    Uses the frozen snapshot (data/snapshot/gsw_monthly.csv) unless refresh=True.
    """
    snap = SNAP / "gsw_monthly.csv"
    if snap.exists() and not refresh:
        m = pd.read_csv(snap, index_col=0)
        m.index = pd.PeriodIndex(m.index, freq="M")
        return m
    path = download("gsw")
    text = path.read_text(errors="ignore").splitlines()
    start = next(i for i, l in enumerate(text) if l.startswith("Date"))
    df = pd.read_csv(io.StringIO("\n".join(text[start:])), parse_dates=["Date"], index_col="Date")
    df = df.apply(pd.to_numeric, errors="coerce")
    params = ["BETA0", "BETA1", "BETA2", "BETA3", "TAU1", "TAU2"]
    df = df[params].dropna(subset=["BETA0", "BETA1", "BETA2", "TAU1"])
    # last available trading day of each month = month-end observation
    m = df.groupby(df.index.to_period("M")).tail(1).copy()
    m.index = m.index.to_period("M")
    m = m[m.index >= pd.Period("1971-08", "M")]  # first month with a 10-year zero yield (as in the paper)
    m["BETA3"] = m["BETA3"].fillna(0.0)
    m["TAU2"] = m["TAU2"].fillna(1.0)
    if not refresh:
        m = m[m.index <= pd.Period(GSW_END, "M")]
    for n in range(1, 11):
        m[f"y{n}"] = svensson_yield(m, n)
    m.to_csv(snap)
    return m


def svensson_yield(p: pd.DataFrame, mat: float) -> pd.Series:
    """Zero yield (decimal, cont. comp.) of maturity `mat` years from Svensson parameters."""
    b0, b1, b2, b3 = (p[c].astype(float) for c in ["BETA0", "BETA1", "BETA2", "BETA3"])
    t1, t2 = p["TAU1"].astype(float), p["TAU2"].astype(float)
    x1, x2 = mat / t1, mat / t2
    f1 = (1 - np.exp(-x1)) / x1
    f2 = f1 - np.exp(-x1)
    f3 = (1 - np.exp(-x2)) / x2 - np.exp(-x2)
    return (b0 + b1 * f1 + b2 * f2 + b3 * f3) / 100.0


# ---------------------------------------------------------------- FRED-MD
def _transform(x: pd.Series, code: int) -> pd.Series:
    """McCracken-Ng stationarity transformations (tcodes 1-7)."""
    x = x.astype(float)
    if code in (4, 5, 6):
        x = np.log(x.where(x > 0))
    if code == 1:
        return x
    if code == 2:
        return x.diff()
    if code == 3:
        return x.diff().diff()
    if code == 4:
        return x
    if code == 5:
        return x.diff()
    if code == 6:
        return x.diff().diff()
    if code == 7:
        return (x / x.shift(1) - 1.0).diff()
    raise ValueError(code)


def read_fredmd(source) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read one FRED-MD csv (path or bytes). Returns (raw levels, transformed), monthly PeriodIndex."""
    raw = pd.read_csv(source if not isinstance(source, bytes) else io.BytesIO(source))
    raw = raw.rename(columns={raw.columns[0]: "sasdate"})
    tc_row = raw[raw["sasdate"].astype(str).str.contains("Transform", case=False, na=False)]
    tcodes = tc_row.iloc[0, 1:].astype(float).astype(int)
    data = raw.drop(tc_row.index)
    data = data[data["sasdate"].notna()]
    data.index = pd.to_datetime(data["sasdate"], format="mixed").dt.to_period("M")
    data = data.drop(columns="sasdate").apply(pd.to_numeric, errors="coerce")
    data = data[~data.index.duplicated()]
    trans = pd.DataFrame({c: _transform(data[c], int(tcodes[c])) for c in data.columns})
    return data, trans


MONTHLY = "https://www.stlouisfed.org/-/media/project/frbstl/stlouisfed/research/fred-md/monthly/{}-md.csv"


def load_fredmd_current(refresh: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The 'revised' macro data: FRED-MD vintage FREDMD_ASOF (frozen copy in data/snapshot/).
    With refresh=True, the newest monthly file on the St. Louis Fed site is used instead."""
    snap = SNAP / f"fredmd_{FREDMD_ASOF}.csv"
    if snap.exists() and not refresh:
        return read_fredmd(snap)
    months = (list(pd.period_range(end=pd.Timestamp.today().to_period("M"), periods=6, freq="M"))[::-1]
              if refresh else [pd.Period(FREDMD_ASOF, "M")])
    for m in months:
        r = requests.get(MONTHLY.format(m), headers=HEADERS, timeout=300)
        if r.ok and r.content[:7] == b"sasdate":     # the site returns an HTML page for missing months
            path = (RAW / f"fredmd_{m}.csv") if refresh else snap
            path.write_bytes(r.content)
            return read_fredmd(path)
    raise RuntimeError("No FRED-MD monthly file found")


def _vintages_from_snapshot() -> dict[pd.Period, bytes]:
    """Rebuild every vintage from the frozen change-only snapshot in data/snapshot/.

    fredmd_vintage_changes.csv.gz holds, for each vintage, only the (date, series) values that differ
    from the previous vintage; fredmd_vintage_layout.csv.gz holds each vintage's columns, transformation
    codes and date range. The rebuilt files parse to exactly the same numbers as the originals.
    """
    # values are kept as the exact text of the original files, so the rebuild is byte-for-byte faithful
    ch = pd.read_csv(SNAP / "fredmd_vintage_changes.csv.gz", dtype=str, keep_default_na=False)
    lay = pd.read_csv(SNAP / "fredmd_vintage_layout.csv.gz", dtype=str, keep_default_na=False)
    cur: dict[tuple[str, str], str] = {}
    out: dict[pd.Period, bytes] = {}
    groups = dict(tuple(ch.groupby("vintage", sort=True)))
    for v, L in lay.groupby("vintage", sort=True):
        if v in groups:
            g = groups[v]
            cur.update(zip(zip(g["date"], g["series"]), g["value"]))
        pos = L.astype({"pos": int})
        cols = pos[pos["pos"] >= 0].sort_values("pos")
        first = pos.loc[pos["pos"] == -1, "code"].iloc[0]
        last = pos.loc[pos["pos"] == -2, "code"].iloc[0]
        dates = pd.period_range(first, last, freq="M")
        names = list(cols["series"])
        q = lambda x: f'"{x}"' if "," in x else x
        lines = ["sasdate," + ",".join(q(n) for n in names), "Transform:," + ",".join(q(x) for x in cols["code"])]
        for d in dates:
            ds = str(d)
            vals = []
            for c in names:
                vals.append(cur.get((ds, c), ""))
            lines.append(f"{d.month}/1/{d.year}," + ",".join(f'"{x}"' if "," in x else x for x in vals))
        out[pd.Period(v, "M")] = ("\n".join(lines) + "\n").encode()
    return out


def fredmd_vintages() -> dict[pd.Period, bytes]:
    """All historical FRED-MD vintages as raw csv bytes, keyed by vintage month (1999-08 onwards).

    Uses the frozen snapshot in data/snapshot/ when present (the default in this repository), so the
    real-time experiment needs no download; otherwise downloads the two archives from the St. Louis Fed.
    """
    if (SNAP / "fredmd_vintage_changes.csv.gz").exists():
        return _vintages_from_snapshot()
    out: dict[pd.Period, bytes] = {}
    for key in ("fredmd_vint_1999_2014", "fredmd_vint_2015_2025"):
        z = zipfile.ZipFile(download(key))
        for name in z.namelist():
            m = re.search(r"(\d{4})[-m](\d{2})\.csv$", name)
            if m and not name.startswith("__MACOSX"):
                out[pd.Period(f"{m.group(1)}-{m.group(2)}", "M")] = z.read(name)
    return dict(sorted(out.items()))


def fredmd_groups() -> pd.Series:
    """Map FRED-MD mnemonic -> McCracken-Ng group name (8 groups)."""
    names = {1: "Output & income", 2: "Labor market", 3: "Housing", 4: "Orders & inventories",
             5: "Money & credit", 6: "Rates & FX", 7: "Prices", 8: "Stock market"}
    snap = SNAP / "fred-md_appendix.zip"
    z = zipfile.ZipFile(snap if snap.exists() else download("fredmd_appendix", "fred-md_appendix.zip"))
    csv = next(n for n in z.namelist() if n.endswith("updated_appendix.csv"))
    app = pd.read_csv(io.BytesIO(z.read(csv)), encoding="latin-1")
    app.columns = [c.lower() for c in app.columns]
    s = app.set_index("fred")["group"].map(names)
    # a few mnemonics differ between appendix and data files
    s.index = s.index.str.strip()
    manual = {"IPB51222S": "Output & income", "S&P 500": "Stock market", "S&P div yield": "Stock market",
              "S&P PE ratio": "Stock market", "S&P: indust": "Stock market"}
    for k, v in manual.items():
        s[k] = v
    return s

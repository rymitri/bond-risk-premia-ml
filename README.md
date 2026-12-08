# Bond Risk Premia with Machine Learning: a leak-free replication and extension to 2025

AI for Finance capstone (Type B, replication), IE Business School, Prof. Josep Gisbert.
Author: Ryan Mitri.

Replicates **Bianchi, Büchner and Tamoni (2021), "Bond Risk Premiums with Machine Learning", *Review of
Financial Studies* 34(2)**, and extends it in three ways:

1. **New period:** forecasts run from January 1990 to November 2025, adding the 2019-2025 years
   (zero rates, the 2022 inflation shock and the fastest Fed hiking cycle in four decades).
2. **Look-ahead bias, tested directly:** every model is also run (a) on real-time FRED-MD vintages, the
   macro data as published at the time, and (b) with a deliberate leak, training on months whose
   12-month return was not yet observed. This shows how much each error inflates measured predictability.
3. **Economic value after costs:** a monthly mean-variance bond-timing strategy with Sharpe ratio,
   maximum drawdown, turnover and certainty-equivalent gains net of 2bp and 10bp trading costs.

## Headline results

| | Avg. out-of-sample R² vs historical mean, 1990-2025 | 2020-2025 only |
|---|---|---|
| Cochrane-Piazzesi (OLS on 5 forwards) | -64.7% | +17.7% |
| Neural net, forwards only | -17.7% | +20.0% |
| Extreme trees, forwards + macro | **-2.2%** | +10.5% |
| Neural net, forwards + macro | -31.0% | +4.1% |
| Equal-weight combination of 6 ML models | -7.0% | +18.7% |

* With a strict, leak-free design, no model reliably beats the historical-mean forecast over 1990-2025.
  The paper's headline result does not survive. Predictability is concentrated in the 2020-2025 rate shock.
* Training on not-yet-realised returns, a single-line error, adds **8 to 22 percentage points** of
  spurious R² and turns the macro elastic net from -8.5% into +11.1%.
* No ML timing strategy beats the expectations-hypothesis benchmark after costs. Buy-and-hold has the
  highest Sharpe ratio at 5 and 10 years.

Full tables: `results/tables/`. Figures: `results/figures/`.

## Reproduce everything

**Google Colab (recommended):** open
[notebooks/reproduce.ipynb in Colab](https://colab.research.google.com/github/rymitri/bond-risk-premia-ml/blob/main/notebooks/reproduce.ipynb)
and choose *Runtime → Restart session and run all*. The notebook installs the pinned package versions,
deletes every stored result, re-runs the whole pipeline from scratch (about 15-30 minutes on the free CPU)
and then runs `check_results.py`, which compares every new table with the manuscript's.

**Locally:**

```bash
git clone https://github.com/rymitri/bond-risk-premia-ml.git
cd bond-risk-premia-ml
pip install -r requirements.txt          # exact versions used for the manuscript
rm -rf results/forecasts results/tables results/figures data/processed   # start from zero
python run_all.py                        # ~15 min on 2 CPU cores; rebuilds every table and figure
python check_results.py                  # MATCH/DIFF for each table vs results/expected/
```

`python run_all.py --quick` runs a 2-minute smoke test (2015 onward, small ensembles).

**Verified:** a fresh clone with no stored results and **no internet access** re-ran everything (12.6 min, 2 CPU cores) and
`check_results.py` reported every table as matching the manuscript. Numbers may differ in the last digit
on other machines (floating-point arithmetic); the checker allows 0.3 percentage points for that. On Google
Colab, every table matched except one PCR-M cell in the real-time table (24.9 instead of 24.7), which
changes no number reported in the manuscript.

## Data: all included, no download needed

Every input is frozen in `data/snapshot/`, so the code runs offline and always gives the manuscript's
numbers. The original public sources, for checking or refreshing:

| File in `data/snapshot/` | Content | Original source |
|---|---|---|
| `gsw_monthly.csv` | Month-end nominal zero-coupon curve parameters (Gürkaynak, Sack and Wright, 2007), 1961-2026:11 | Federal Reserve Board, https://www.federalreserve.gov/data/yield-curve-tables/feds200628.csv |
| `fredmd_2026-11.csv` | FRED-MD vintage 2026-11 (McCracken and Ng, 2016): 126 macro series, "revised" data | https://www.stlouisfed.org/research/economists/mccracken/fred-databases |
| `fredmd_vintage_changes.csv.gz`, `fredmd_vintage_layout.csv.gz` | All 317 historical FRED-MD vintages, 1999-08 to 2025-12, stored compactly (only values that changed from one vintage to the next, kept as the original text, so each vintage is rebuilt exactly) | Same page: "historical_fred-md.zip" and "historical-vintages-of-fred-md-2015-01-to-2025-12.zip" |
| `fred-md_appendix.zip` | Series-to-group mapping (8 groups) | Same page: "FRED-MD appendix" |

If the snapshot files are removed, `src/data.py` downloads the originals from these URLs automatically.
To use the newest data instead of the frozen copies, call `data.load_gsw_monthly(refresh=True)` and
`data.load_fredmd_current(refresh=True)`; numbers will then differ slightly from the manuscript.

## Design choices that prevent leakage (see `src/backtest.py`)

* **Realised targets only:** at a refit date R, a training month s is used only if s <= R - 12 months,
  because its 12-month return is unknown before then.
* **Time-ordered validation:** hyperparameters are tuned on the last 15% of each training window, with a
  12-month purge between the fitting and validation blocks. Nothing is shuffled.
* **Training-window preprocessing:** winsorising (1st/99th percentile), median imputation, scaling and PCA
  are fitted on the training window only.
* **Publication lag:** macro data enter with a one-month lag. In the real-time run they come from the
  vintage actually published in each month.
* **Annual re-estimation:** models are re-estimated every January on an expanding window (the paper
  re-estimates monthly; see the manuscript for this deviation).

## Repository map

```
run_all.py            end-to-end pipeline: data, models, forecasts, tables, figures
src/data.py           downloads and parses GSW and FRED-MD (current and vintages)
src/features.py       forward rates, 12-month excess returns, monthly bond returns, macro lag
src/models.py         11 models from historical mean to neural-net ensembles (scikit-learn)
src/backtest.py       expanding-window out-of-sample loop with leakage controls
src/evaluation.py     R²oos, Clark-West test, mean-variance strategy, performance metrics
src/report.py         builds results/tables/*.csv and results/figures/*.png
data/snapshot/        frozen copies of the revisable inputs
results/              forecasts, tables and figures used in the manuscript
notebooks/            Colab launcher
```

## Models

| Short name | Model | Inputs |
|---|---|---|
| EH | Historical mean (expectations-hypothesis benchmark) | none |
| CP | OLS on 5 forward rates (Cochrane and Piazzesi, 2005) | forwards |
| PCR-3 | OLS on 3 principal components of the 10 forwards | forwards |
| PLS | Partial least squares | forwards |
| ENet-Y / ENet-M | Elastic net | forwards / + macro |
| ET-Y / ET-M | Extremely randomised trees (300 trees) | forwards / + macro |
| NN-Y / NN-M | Feed-forward network, 10-seed ensemble | forwards / + macro |
| PCR-M | OLS on 3 yield PCs + 8 macro PCs (Ludvigson-Ng style) | forwards + macro |
| Combo | Equal-weight average of the six ML forecasts | — |

## Use of generative AI

Claude (Anthropic) was used to help write and debug code, draft documentation and edit the manuscript.
All design choices, results and interpretations were checked by the author, who is responsible for them.

## References

Bianchi, D., Büchner, M., and Tamoni, A. (2021). Bond risk premiums with machine learning. *RFS* 34(2), 1046-1089; and Corrigendum, *RFS* 34(2), 1090-1103.
Cochrane, J., and Piazzesi, M. (2005). Bond risk premia. *AER* 95(1), 138-160.
Gürkaynak, R., Sack, B., and Wright, J. (2007). The U.S. Treasury yield curve: 1961 to the present. *JME* 54(8), 2291-2304.
McCracken, M., and Ng, S. (2016). FRED-MD: A monthly database for macroeconomic research. *JBES* 34(4), 574-589.
Clark, T., and West, K. (2007). Approximately normal tests for equal predictive accuracy in nested models. *J. Econometrics* 138(1), 291-311.

MIT License.

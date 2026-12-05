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

```bash
git clone https://github.com/<your-username>/bond-risk-premia-ml.git
cd bond-risk-premia-ml
pip install -r requirements.txt
python run_all.py            # ~15 min on 2 CPU cores; rebuilds every table and figure
```

Google Colab: open a new notebook and run `notebooks/reproduce.ipynb`, or paste the three commands above
with a leading `!`.

Forecasts are cached in `results/forecasts/`. Delete that folder to re-estimate all models from scratch.
`python run_all.py --quick` runs a 2-minute smoke test (2015 onward, small ensembles).

**Verified:** a fresh clone run from scratch (14.7 min, 2 cores) reproduced every table exactly, except
for three PCR-M cells that moved by 0.1 percentage points (floating-point noise in the PCA step).

## Data (all public, downloaded automatically)

| Data | Source | Use |
|---|---|---|
| Nominal zero-coupon Treasury curve (Gürkaynak, Sack and Wright, 2007) | Federal Reserve Board, `feds200628.csv` | yields, forward rates, excess returns |
| FRED-MD, vintage 2026-11 (McCracken and Ng, 2016) | Federal Reserve Bank of St. Louis | 126 macro series ("revised" data) |
| FRED-MD historical vintages 1999-08 to 2025-12 | Federal Reserve Bank of St. Louis | real-time experiment |
| FRED-MD appendix | Federal Reserve Bank of St. Louis | series-to-group mapping (8 groups) |

For exact reproducibility, the two small inputs that the Fed revises or extends over time are frozen in
`data/snapshot/` (month-end GSW curve through 2026-11 and FRED-MD vintage 2026-11). The historical
vintage archives are fixed and are downloaded on first run. To use the newest data instead, call
`data.load_gsw_monthly(refresh=True)` and `data.load_fredmd_current(refresh=True)`. Numbers will then
differ slightly from the manuscript.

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

# Deep Learning-Based Portfolio Risk Forecasting and Dynamic Asset Allocation

CS495 Deep Learning final project by Hedi Triki, Youssef Bouattour, Hamza Lakoud and Mohamed Amine Zribi
(defended on 22 December 2026).

The project forecasts next month's risk table, the 20 × 20 covariance matrix of daily returns for 20 US-listed
exchange-traded funds (ETFs), and uses the forecast to build a minimum-variance portfolio, rebalanced every
month. The forecast comes from a small Transformer trained from scratch, compared with four traditional
forecasting methods.

**Status:** finished. The presented model is the round 1 final Transformer (below). The final course report is
submitted separately; Reports 1 and 2 in `reports/` are the working reports written during the project.

| Asset class | Funds |
|---|---|
| US stocks | SPY (S&P 500), IWM (small caps), QQQ (Nasdaq-100) |
| US sectors | XLK (technology), XLF (financials), XLE (energy), XLV (health care), XLU (utilities), XLP (consumer staples) |
| US Treasuries | TLT (20+ years), IEF (7–10 years) |
| Corporate bonds | LQD (investment grade), HYG (high yield) |
| Commodities | GLD (gold), SLV (silver), USO (oil), DBA (agriculture) |
| Real estate | VNQ (US REITs) |
| International stocks | EFA (developed markets), EEM (emerging markets) |

- **Data:** daily prices from Yahoo Finance, 2007-04-11 to 2026-10-30, plus the VIX (expected stock-market
  volatility) and the 13-week T-bill rate (risk-free rate).
- **Each example:** for day t, the last 63 trading days × 20 funds × 11 features as input, and the next
  21 daily returns (one month) as target.
- **Splits by date:** training 2007–2015, validation 2016–2019, test 2020 onward.

All settings live in `config.yaml`.

## Where the project stands

**Done:** data pipeline, data checks, four traditional baselines, the Transformer, one test-period run with
frozen weights (Reports 1 and 2 in `reports/`), and the interface (below).

- **The test period (2020 onward) has been used once** (`reports/test_protocol.json`). Any further model change
  needs a new, unseen period.
- **Open points** in the DCC-GARCH baseline, left as they were: the HYG volatility fit at its stability limit, and
  Student-t or GJR variants.

## The model (round 1 final)

A small Transformer that does not predict the risk table from scratch: it learns a **correction to EWMA's
per-fund volatilities** and a **gate** that mixes EWMA's correlations with its own. It has 26,987 learned
numbers. Three seeds (42, 43, 44) are trained; reported scores are the average over the three, with no seed
picking. Settings are in `config.yaml`; the class is `EwmaCorrected` in `src/pipeline/modeling/model.py`.

| Step (validation NLL, 3-seed mean; DCC-GARCH 13.87) | NLL |
|---|---|
| Base Transformer (predicts the whole table) | 14.32 |
| Regularized | 14.13 |
| EWMA-correction | 13.37 |
| EWMA-correction, gate starting at 0.5 (**final**) | 13.32 |

**Test period:** NLL 22.22 against 21.13 for DCC-GARCH (p = 0.29, the whole gap is in 2020); minimum-variance
portfolio volatility 5.40% against 5.39%.

To rerun, after steps 1 to 7a of the run order:

```powershell
python -m pipeline.training.train
```

To score the saved round 1 weights on validation without training:

```powershell
python -m pipeline.training.train --from-checkpoints experiments/runs/gate50
```

The same for the starting design, the full-table Transformer (regularized setting):

```powershell
python -m pipeline.training.train --kind full_table --from-checkpoints experiments/runs/combo
```

Forecasts and scores go to `data/forecasts/` (git-ignored). `experiments/` holds the exact scripts and runs;
`reports/` holds Reports 1 and 2 and the test protocol.

A second design (version 2, branch `design-v2`) was tried afterwards and did not improve on this model; see
Reports 3 and 4 on that branch.

## Pre-modeling outcomes

**Data:** 4,922 trading days for all 20 funds, with no missing fund-day, no impossible prices and no
split problems. 4,776 examples: 2,053 training, 985 validation, 1,696 test, 42 unused at split boundaries.

**What the exploratory analysis shows (2007–2019):**
- Volatility comes in clusters: SPY's squared returns stay autocorrelated for more than 60 days.
- Correlations jump in crises: the average stock–stock correlation is 0.38 in calm 2017 and 0.84 in
  Sep 2008–Mar 2009, while stocks vs Treasuries go from −0.15 to −0.40.
- The VIX on day t correlates 0.76 with SPY's realized volatility over the next 21 days.

**Baseline forecasts on validation** (985 examples; lower is better):

| Method | Gaussian NLL | Frobenius gap |
|---|---|---|
| DCC-GARCH | **13.87** | 9.50 |
| EWMA (λ = 0.97, chosen on training) | 15.16 | **8.73** |
| Ledoit–Wolf (63 days) | 16.82 | 9.07 |
| Historical (63 days) | 16.95 | 9.51 |

- **Gaussian NLL** (negative log-likelihood): how unlikely the next month's actual returns are under the
  forecast. It is the main score.
- **Frobenius gap:** distance between the forecast matrix and the matrix of actual next-month return products.
- **Diebold–Mariano test:** whether one method's average loss is significantly lower than another's.

DCC-GARCH has the best NLL, and its lead is significant against every other method (Diebold–Mariano,
p < 0.001). This is the score the Transformer must beat.

**Monthly minimum-variance backtest on validation** (2016-01 to 2019-12, long-only, no trading cost):

| Portfolio | Annual volatility | Annual return | Sharpe | Max drawdown |
|---|---|---|---|---|
| DCC-GARCH | **3.00 %** | 4.53 % | 1.08 | −3.79 % |
| EWMA | 3.04 % | 5.21 % | 1.29 | −3.67 % |
| Historical | 3.14 % | 5.39 % | 1.30 | −3.77 % |
| Ledoit–Wolf | 3.68 % | 6.43 % | 1.40 | −5.04 % |
| Equal weight | 8.32 % | 9.33 % | 0.97 | −12.70 % |

Minimum variance targets the lowest volatility, so volatility is the main measure here. Every
forecast-based portfolio has less than half the volatility of equal weight. With no maximum weight,
they hold mostly intermediate Treasuries (IEF, about 60 %) and high-yield bonds (HYG, 20–25 %).

## How inconsistent data was fixed

The raw download in `data/raw/` is frozen and never edited; every fix happens in the cleaning step and is
recorded in `results/flags.csv`.

| Issue found | Fix |
|---|---|
| **IWM volume errors:** 7 days (6 in 2008, 2019-07-30) with volume hundreds to thousands of times too low, e.g. 1,200 shares vs about 20 million. Stooq, a second source, shows normal volume on all 7. | Replaced with Stooq's volume. Stooq scales volume for dividends, so its scaling is undone: round(stooq_volume × stooq_close / yahoo_raw_close), which matches Yahoo on every other day (median ratio 1.000). The relative-volume outlier drops from 21 to 6.8 standard deviations; only IWM's relative-volume input changes. |
| **Volume spikes** on IEF (2014), USO (2026-03) and HYG (2007-09) | Checked; real trading, kept. |
| **Missing days:** none for the funds; 2 bond-market holidays for the T-bill rate | Previous day's rate carried forward (rule `ffill2` in `config.yaml`: fill gaps of up to 2 days with the last value). The VIX and T-bill series are aligned to the fund calendar the same way. |
| **Daily moves above 25 %:** 3 (USO twice in 2020, SLV in 2026), all in the test period | Real market events; kept and flagged. |
| **USO 1-for-8 reverse split** (2020-04-28) | Checked: prices and volume are both split-adjusted. No fix needed. |
| **HYG GARCH fit at persistence 1** (shocks never fade), where the usual long-run variance formula breaks | Same forecast written in an equivalent form that stays finite; tested against the original formula. |

Corrections happen **only** through `results/volume_corrections.csv`, edited by hand by the project team: each row
gives fund, date, field, old value, new value, source, method and reason, and must match the raw value it
replaces, or cleaning stops. `python -m pipeline.data.diagnostics` only reports and proposes corrections
(in `results/volume_corrections_proposed.csv`); it never changes data.

## Method notes

Choices that affect how the results should be read:

- **No look-ahead:** every input for day t uses data dated t or earlier; only the target and the
  evaluation use later data. A test changes all data after a day and checks that earlier features don't move.
- **Scaling:** volatility-type features are logged, then standardized with one mean and standard deviation
  per feature, pooled across funds and computed on training days only.
- **Validation examples:** day t from 2016-01-01, with the whole 21-day target ending by 2019-12-31. Examples
  whose target crosses a split boundary are not used.
- **DCC-GARCH:** one GARCH(1,1) per fund plus a DCC correlation model, all fitted on training days only, so
  its training-period forecasts are in-sample and its validation forecasts are out-of-sample. The monthly
  variance is the average of the GARCH forecasts over the next 21 days; the correlation forecast for the
  next day is used for the whole month (a simplification).
- **EWMA:** λ = 0.94 and 0.97 are both run; 0.97 is kept because it scores better on training data.
- **Backtest:** rebalanced every 21 trading days, long-only, fully invested, no maximum weight; weights drift
  with prices between rebalances. No trading cost is charged (the setting exists and would apply on the first
  day after each rebalance); the first purchase from cash is left out of average turnover. A maximum weight per
  fund is left as future work. The risk-free rate for the Sharpe
  ratio is the daily T-bill rate.

## Install

Python 3.11+. The pinned versions are the ones of the WSL training environment (torch there was newer, 2.16.0).

`data/` is not tracked by git, so every branch opened in one folder shares it. Keep one folder per model
version (`git worktree add`): running the pipeline of this branch over version 2's `data/` overwrites its files.

```powershell
pip install -r requirements.txt
pip install -e .
```

`pip install -e .` makes the `pipeline` package importable so `python -m pipeline.<step>` works
from the project root. `pytest` works without it (it adds `src/` to the path itself).

**Data is not in the repository** (`data/` is git-ignored). Step 1 downloads it from Yahoo Finance and
saves a frozen snapshot with checksums. Yahoo revises adjusted prices over time, so a new download can
differ slightly from the one behind the results here; `data/raw/manifest.json` records the snapshot.

## Run order

Run from the project root, one step at a time:

| Step | Command | Notes |
|---|---|---|
| 0 | `python -m pipeline.environment` | library versions → `results/environment.json` |
| 1 | `python -m pipeline.data.download` | needs internet; refuses to run if `data/raw/funds.parquet` exists (frozen snapshot) |
| 2 | `python -m pipeline.data.clean` | missing-days report, then cleaning: applies `results/volume_corrections.csv` and the `missing_days_rule` (`ffill2`) |
| 3 | `python -m pipeline.data.features` | |
| 4 | `python -m pipeline.data.examples` | |
| 5 | `python -m pipeline.data.splits` | |
| 6 | `python -m pipeline.data.eda` | dates ≤ `val_end` only |
| 7a | `python -m pipeline.modeling.baselines` | train + validation forecasts (DCC-GARCH takes ~20 s) |
| 7b | `python -m pipeline.evaluation.metrics` | validation scores and Diebold–Mariano tests |
| 8 | `python -m pipeline.evaluation.backtest` | validation period only |
| — | `python -m pipeline.data.diagnostics` | report-only data checks; never changes data or `results/volume_corrections.csv`. The IWM cross-check needs the Stooq file (below) |

Tests (no internet needed):

```powershell
pytest
```

No pipeline step reads the test period (2020 onward); it was scored once by `experiments/scripts/test_eval.py`.

**After editing `results/volume_corrections.csv`,** rerun steps 2 to 8 in order; each step reads the files
of the step before it.

**Stooq file for the diagnostics:** Stooq blocks scripted downloads, so get it by hand from
<https://stooq.com/q/d/l/?s=iwm.us&i=d> and save it as `data/external/stooq_2026-11-22/iwm_us_d.csv`.
Without it, the diagnostics skip the IWM cross-check; the rest of the pipeline does not need it.

## Interface

A local portfolio risk simulator around the presented model (test period only, from 2 January 2020).
It needs the round 1 data: with the frozen snapshot in `data/raw/`, run steps 0 and 2 to 7b of the run order
(step 1 is skipped because the snapshot already exists), pre-compute once, then start the app:

```powershell
python -m pipeline.interface.precompute
streamlit run src/pipeline/interface/app.py
```

A guided tool in three steps. A preset takes four clicks to a simulation result.

| Page | Shows |
|---|---|
| 1 Build | preset portfolios, an editor for the funds held, weights by asset class, capital and as-of date |
| 2 Check risk | the forecast in one sentence, three key figures, what drives the risk, what then happened (on request), the lowest-risk mix; details for analysts: five risk models, volatility by fund, correlations, the EWMA correction, diversification |
| 3 Simulate | the portfolio and a benchmark run month by month or to the end, with the predicted range; details: drawdown, full summary, rebalance log |
| About | architecture figure, parameter count, scores against DCC-GARCH |

"Advanced settings" in the sidebar holds the risk model, rebalancing, the weight cap, the target-risk option and
a second benchmark. Suggested mixes are illustrations, not investment advice.

**Data read:** `data/app/` (written by `precompute` from `data/raw/`, the baselines and the seed 42 to 44 weights),
`experiments/runs_overview.csv`, `results/scores.csv`, `reports/test_results/forecast_scores.csv`,
`config.yaml`, `reports/interface/architecture.jpg`.
Computations are in `src/pipeline/interface/engine.py`; screenshots are in `reports/interface/`.

## Folders

- `data/` — raw snapshot (`data/raw/`, frozen), cleaned data, arrays, forecasts (git-ignored).
- `data/external/` — second-source files downloaded by hand, one dated folder each (git-ignored).
- `results/` — small tables and figures (tracked); exploratory analysis in `results/eda/`.
- `src/pipeline/` — one module per step, grouped by phase and run with `python -m pipeline.<phase>.<module>`: `data/` (download, clean, features, examples, splits, eda, diagnostics), `modeling/` (baselines, model), `training/` (train), `evaluation/` (metrics, backtest), `interface/` (precompute, engine, app). `config.py`, `plotstyle.py` and `environment.py` are shared.
- `experiments/` — the exact scripts, logs and saved runs (weights, settings, training logs) behind every model in the reports; `runs_overview.csv` lists them.
- `reports/` — Reports 1 and 2, the test protocol, the test-period results (`test_results/`) and the interface screenshots (`interface/`).
- `.streamlit/` — the interface theme.
- `tests/` — pytest tests on small synthetic data; no internet needed.
- `notebooks/` — one-off exploration only, never pipeline code.

## Result files

All in `results/` (tracked), made by the step shown.

| File | Step | Shows |
|---|---|---|
| `results/environment.json` | 0 | Reproducibility: library versions |
| `data/raw/manifest.json` (git-ignored), `results/download_checks.json` | 1 | Data: source, period, snapshot checksums |
| `results/eda/spy_adj_close.png` | 1 | Data: visual sanity check |
| `results/missing_days_per_fund.csv`, `results/missing_gaps.csv` | 2 | Data quality: missing days and the fill rule |
| `results/quality_report.json`, `results/flags.csv` | 2 | Data quality: what was filled or dropped |
| `results/extreme_moves.csv`, `results/split_suspects.csv`, `results/sanity_violations.csv` | 2 | Data quality: moves > 25 %, split checks, impossible prices |
| `results/volume_corrections.csv` | 2 (input) | Data quality: hand-edited corrections applied by the cleaning step (7 IWM volumes) |
| `results/volume_check*.csv`, `stooq_volume_basis.json`, `volume_corrections_proposed.csv`, `uso_split_check.json`, `garch_variants_train.csv` | diagnostics | Data quality: volume errors, Stooq cross-check, USO split, GARCH variants |
| `results/feature_checks.json` | 3 | Features: definitions, warm-up, zero-volume days |
| `results/example_checks.json` | 4 | Method: examples, window and label shapes |
| `results/split_checks.json`, `results/scaler.json` | 5 | Method: splits and scaling |
| `results/eda/summary_stats.csv` | 6 | EDA: summary table per fund |
| `results/eda/rolling_vol.png`, `acf_spy.png` | 6 | EDA: volatility changes and clusters |
| `results/eda/corr_heatmaps.png`, `rolling_corr_spy_tlt.png`, `eda_facts.json` | 6 | EDA: correlations change (calm vs crisis, stock–bond) |
| `results/eda/vix_vs_future_vol.png` | 6 | EDA: VIX predicts next-month volatility |
| `results/eda/scaled_feature_hists.png`, `scaled_feature_ranges.csv` | 6 | Features: scaled distributions |
| `results/baseline_checks.json` | 7 | Baselines: EWMA λ choice, DCC parameters, forecast checks |
| `results/scores.csv`, `results/dm_tests.csv` | 7 | Results: validation scores and significance |
| `results/backtest_summary.csv`, `results/backtest_wealth.png` | 8 | Results: portfolio backtest |
| `results/backtest_daily.csv`, `results/backtest_weights.csv` | 8 | Results: daily returns and weights |

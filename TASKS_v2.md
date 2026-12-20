# Version 2 task file — new model design (for Claude Code)

This is the task file for **version 2** of the CS495 risk-forecasting model. Work through it **one step at a time, in order**. Every design choice below was decided by the project owner (solo project) and is recorded with its reasons in the Claude project doc `round2-decisions.md` (R2-1 … R2-8). Do not redesign. If something below is impossible or clearly wrong, stop and ask.

Version 1 (the round 1 model, its training and its reports) is **put aside, not deleted**: it lives on branch `design-v1`, and its results in `reports/` stay as they are.

---

## How to work (applies to every step)

1. **Skill:** load and follow the **ponytail** skill at the start of the session, and apply it to every file you write or change, so the code stays clean and minimal. If the skill is not available, stop and say so.
2. **One step at a time.** After each step:
   - run that step's checks (listed under "Done when");
   - run the existing tests (`pytest`);
   - show the results;
   - **stop for review.** Do not continue until the owner says so.
3. **Git:** all work happens on branch **`design-v2`**. After a step is approved, commit with a short message (`v2 step N: …`) and push to `origin design-v2`. Never commit to `main` or `design-v1`, and never force-push.
4. **GPU:** training runs on **CUDA inside WSL** (see Step 0). CPU is only a fallback if the owner agrees.
5. **Keep it simple.** Change existing modules rather than adding new ones. Add a new module only where a step says so. No new folders under `src/`.
   - Existing tests stay and must pass. Update a test only where it encodes an old fixed decision that version 2 changes (e.g. 11 features). **Do not add new test files.**
6. **Coding rules from `CLAUDE.md` still apply:**
   - no look-ahead and no negative shifts in feature code;
   - every number comes from `config.yaml`;
   - float64 for covariance, loss and optimizer code;
   - every random choice uses the config seed;
   - short functions, each with a one-line docstring giving the WHY.
7. **Ask before** adding any dependency, changing any decision in this file, or reading test-period (2020+) results before Step 11.
8. **The test period stays sealed until Step 11.**
   - Training, tuning and every comparison in Steps 1–10 use train (≤ 2015) and validation (2016–2019) only. Test examples are never loaded before Step 11. Keep the existing assertion style ("test examples are never loaded").
   - Step 11 runs **once**, only after the owner explicitly says "run the test".

---

## Step 0 — Environment, branch, skill

1. **WSL + CUDA.** Work from WSL (Ubuntu). The repo is at `/mnt/c/Users/admin_it/Desktop/medtech/Projects/DynamicAssetAllocation`.
   - Run `nvidia-smi` in WSL. If it fails, stop: the Windows NVIDIA driver with WSL support is missing.
   - Create a Python virtual environment in WSL (Python 3.11 to match Windows), then `pip install -r requirements.txt`.
   - Replace the CPU torch with the CUDA build of the **same version** (`torch==2.11.0`), from the PyTorch wheel index that matches the CUDA version `nvidia-smi` reports (`pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cuXXX`). Do not change `requirements.txt` without asking.
   - Check `python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"`. It must print `True` and the GPU name.
2. **Git, from WSL only.** Use WSL's git consistently; do not mix it with Windows git on the same checkout.
   - `git status` must be clean apart from `TASKS_v2.md`. If every file shows as modified (line endings, CRLF), stop and ask; do not "fix" it by committing.
   - `git checkout design-v1 && git pull`
   - `git checkout -b design-v2`
   - Commit this file (`TASKS_v2.md`) as the first commit.
   - `git push -u origin design-v2`
3. **Skill.** Load the ponytail skill and confirm it is active.

**Done when:** CUDA is visible from torch in WSL, branch `design-v2` exists on `origin`, and the existing tests pass in the WSL environment. Report the GPU name, the CUDA version and the torch version.

---

## Step 1 — Project rules and config for version 2

1. **`CLAUDE.md`.** Update it to version 2, keeping its structure and style.
   - "team's approval" → "the owner's approval" (solo project).
   - Fixed decisions now: the 13 features (Step 3); the EWMA hint speeds (Step 4); backtest computed both uncapped and capped (20% per fund, 50% for the bond group TLT, IEF, LQD, HYG); training on CUDA.
   - Keep everything else, including the no-look-ahead rule and the data-correction rules.
   - Point to this task file as "the task file".
2. **`config.yaml`.** Add only what version 2 needs, with short comments:
   - `features:` / `log_features:` — the new lists (Step 3).
   - `hint_lambdas: [0.83, 0.955, 0.996]` — EWMA decays with memory (centre of mass) of about 5, 21 and 252 trading days, i.e. 1 week, 1 month and 1 year.
   - `model:` → `width: 24`, `heads: 2`, `time_layers: 1`, `relation_layers: 1`, `feed_forward: 48` (2 × width), `profile_size: 4`, `patch_len: 7`, `dropout: 0.25`, `init_swing: 1.0`, `time_reader: patch_transformer` (or `gru`), `fund_identity: false`.
   - `train:` → keep the existing keys and add `device: cuda`, `n_seeds: 5`, `ema_decay: 0.99`, `portfolio_weight: 0.0` (λ), `shuffle_funds: true`, `vol_rescale: {enabled: false, prob: 0.5, k_min: 0.5, k_max: 2.0}`. Change `weight_decay` to 0.1, the round 1 tuned value.
   - `portfolio:` → `max_weight: 0.20`, `bond_group: [TLT, IEF, LQD, HYG]`, `bond_group_max: 0.50`.
   - `search:` → the ranges in Step 9.

**Done when:** `CLAUDE.md` and `config.yaml` are updated, `load_config()` works, and the tests pass. That may need small edits to tests that hard-code old fixed decisions; list every test edit.

---

## Step 2 — Data: the 3-month VIX

1. **Download.** Download `^VIX3M` (close only) with the existing `download_close()`.
   - `data/raw/` is frozen. Save the new series in a **new dated folder** (e.g. `data/raw_2026-12-20_vix3m/`), with a small manifest (rows, first/last date, sha256), the same way `download.py` does.
2. **Check the start date.** It is expected to begin around Dec 2007, after the first training days.
   - Before the first available date, the VIX slope feature is set to **0** (flat term structure). This uses no future data.
   - Report how many training days are affected and stop for review.
3. **Clean.** Align the series to the trading calendar with the same rule as `^VIX` (`ffill2`), and save it to `data/clean/` next to `vix.parquet`.

**Done when:** the series is saved with its manifest and aligned; the first date, the number of filled days and any gaps are reported.

---

## Step 3 — Features: 13 per fund per day (`data/features.py`, `data/splits.py`)

**Feature list, in this order** (decision R2-3b):

| # | Name | Definition (data dated ≤ t only) | Group |
|---|---|---|---|
| 1 | `log_ret` | existing | base |
| 2 | `swing_5` | existing | base |
| 3 | `hl_range` | existing | base |
| 4 | `ret_21` | existing | base |
| 5 | `rel_volume` | existing | base |
| 6 | `down_vol_21` | sqrt(mean over the last 21 days of min(log_ret, 0)²) | stress |
| 7 | `corr_spy_63` | 63-day correlation of the fund's log returns with SPY's (equals 1 for SPY) | correlation |
| 8 | `corr_tlt_63` | 63-day correlation with TLT (equals 1 for TLT) | correlation |
| 9 | `log_vix` | existing, market-wide | base |
| 10 | `vix_change_21` | existing, market-wide | base |
| 11 | `vix_slope` | log(VIX3M / VIX), market-wide; 0 before VIX3M exists (Step 2) | stress |
| 12 | `avg_corr_63` | mean of the off-diagonal 63-day pairwise correlations across the 20 funds, market-wide | correlation |
| 13 | `credit_21` | 21-day change in log(HYG adj close / IEF adj close), market-wide | stress |

- **Dropped:** `abs_ret`, `swing_21`, `swing_63`, `ewma_swing`. Remove their functions if nothing else uses them.
- **Market-wide features** are copied to every fund with the existing `_broadcast`.
- **`log_features`:** `swing_5`, `hl_range`, `down_vol_21` (log step, then z-score). Correlations, slope and credit are z-scored only.
- **Scaling:** the existing method (pooled across funds, fitted on training days ≤ 2015-12-31 only).
- **Groups:** record the three groups (base / correlation / stress) in `config.yaml` (`feature_groups:`), for the ablation in Step 8.
- Rerun steps 3 and 4 of the pipeline (features, examples) and the split and scaling step. The example table and the order of the baseline forecasts must stay **identical** to before. If the warm-up period changes the first usable day, stop and report before touching anything downstream.

**Done when:**
- shape is (days, 20, 13);
- no NaN or inf after warm-up;
- market-wide features are identical across funds;
- `corr_spy_63` = 1 for SPY and `corr_tlt_63` = 1 for TLT;
- a no-look-ahead spot check passes: recompute day t using data cut at t and get the same value;
- `examples.csv` is unchanged;
- the train-only mean and std per feature are reported.

---

## Step 4 — Hints: EWMA risk tables at 3 speeds (new module `data/hints.py`)

- **What to build.** For every day t, compute EWMA covariance tables at the three `hint_lambdas`, using returns dated ≤ t only. Reuse `ewma_covs()` from `modeling/baselines.py` (same units: simple % returns, daily variance in %²).
- **Save.** `data/clean/hints.npy`, shape (days, 3, 20, 20), float64, aligned with `features.npy` rows.
- **What the model will use from it:**
  - per fund, the log of the 3 EWMA volatilities, sqrt of the diagonal: shape (20, 3);
  - per pair, the 3 EWMA correlation tables: shape (3, 20, 20).
  - The model computes both from the saved tables, so the file stays one simple array.
- **Warm-up.** The slow speed (0.996) needs a long warm-up. Initialise all three with the existing `init_days` rule and report how different the slow table is from the medium one over the first training year. Do not drop examples.

**Done when:**
- every table is symmetric and positive definite;
- shape and alignment are checked against `features.npy`;
- the no-look-ahead spot check passes;
- the average volatility at each speed is reported for 2008 and for 2016–2019.

---

## Step 5 — Baseline and portfolio rules (`modeling/baselines.py`, `evaluation/backtest.py`)

1. **New baseline `mhex`.** A multi-speed EWMA blend.
   - Forecast = Σₖ wₖ · Hintₖ(t), with weights w ≥ 0 shared across funds.
   - Fit w by least squares on the **training** examples only, against the realized 21-day covariance (mean of r rᵀ over days t+1 … t+21).
   - Check the result is positive definite.
   - Save `data/forecasts/mhex.npy` in the existing forecast order (`index.csv`), and add `mhex` to `METHODS` / `FORECAST_METHODS`.
   - Report the fitted weights and the train and validation NLL next to the other baselines (validation NLLs from round 1: DCC 13.87, EWMA 15.16).
2. **Capped minimum variance.** Add `min_variance_weights_capped(sigma, max_weight, group_idx, group_max)` to `backtest.py`.
   - Same SLSQP set-up, with bounds (0, max_weight) and one inequality: the sum of the bond-group weights ≤ group_max.
   - The backtest produces **both** versions (uncapped and capped) for every method.
   - Output tables get a `rule` column (`uncapped` / `capped`).
3. **Validation backtest.** Run the backtest on the **validation years only** for all baselines, both rules.

**Done when:**
- `mhex` is scored on train and validation;
- the capped weights respect every limit (max weight ≤ 0.20 + 1e-6, bond group ≤ 0.50 + 1e-6, weights sum to 1, no negatives);
- the validation backtest tables for both rules are shown.

---

## Step 6 — Model version 2 (`modeling/model.py`, edited in place; version 1 stays on `design-v1`)

**Input:** `x` (B, N=20, L=63, F=13), `hints` (B, 3, N, N). **Output:** the risk table (B, N, N) in float64. Keep the notebook-like layout of `forward`: numbered stages with the shape after each line.

1. **Stage 1 — patches.** Reshape the 63 days into 9 patches of `patch_len` = 7 days and flatten each patch (7 × 13 = 91 numbers). A linear layer projects it to `width`. Add a fixed sin/cos pattern over the 9 patch positions (most recent last).
2. **Stage 2 — time reader.** One pre-norm Transformer encoder layer over the 9 patches (shared across funds, GELU, `batch_first`), then keep the **last patch** as the fund summary (B, N, D).
   - **Comparison option:** `time_reader: gru`. A 1-layer GRU over the 63 daily feature vectors (input 13, hidden `width`), last hidden state as the summary. Same stages afterwards.
3. **Stage 3 — per-fund hint.** log(EWMA vols) (B, N, 3) → linear layer → added to the fund summary.
4. **Stage 4 — relationship reader.** One pre-norm encoder layer across the 20 funds, with the EWMA correlations as an **attention hint**.
   - Additive attention bias: bias[h, i, j] = Σₖ a[h, k] · corr_k(i, j), with a learned (heads × 3) matrix initialised to 0.
   - It is passed as a float `mask` of shape (B · heads, N, N) to `nn.TransformerEncoderLayer`.
   - Starting at zero means the model starts by ignoring the hint and learns how much to use it.
5. **Stage 5 — table builder.** Unchanged math (`build_table`): swing head (softplus, bias initialised so it starts at `init_swing`), direction head with `profile_size` = 4, noise head; computed in float64.
6. **No fund-identity table** by default.
   - **Comparison option:** `fund_identity: true` adds the round 1 learned table (N × width) to the summary.
   - Without it the model treats the 20 funds as interchangeable: permuting the funds in both `x` and `hints` permutes the output table the same way.

**Done when:**
- `count_parameters` is reported for width 16, 24 and 32 (expected roughly 6k, 13k, 22k), and for both comparison options;
- a forward pass on CUDA with a batch of real examples gives a symmetric, positive-definite float64 table;
- the **permutation check** passes (fund_identity false): permuting funds in `x` and `hints` permutes the output (max abs difference below 1e-8, in eval mode);
- with the hint bias at zero, the output does not depend on the correlation hint;
- forward time per batch is reported.

---

## Step 7 — Training version 2 (`training/train.py`)

1. **Device.** Move the model and the batches to `train.device`. Keep the loss and table math in float64.
   - Consumer GPUs are slow at float64. Report the time per epoch. If it is much slower than the CPU, stop and ask.
   - Seed torch and CUDA from the config.
2. **Data.** Load `hints.npy` next to the features. Cut the hints for the same examples, at day t only.
3. **Loss.** `gaussian_nll` (unchanged) + `portfolio_weight` × portfolio term.
   - Portfolio term: w = Σ⁻¹1 / (1ᵀΣ⁻¹1) (closed form, no optimizer layer, may contain negative weights during training), and the term is the mean over the 21 days of (wᵀ r_d)².
   - Report the typical size of each term on training data at initialisation. Then propose the λ grid for Step 9 ("small" and "medium" so the term is about 10% and about 50% of the loss) and stop for review.
4. **Weight averaging.** Keep an EMA of the weights (`torch.optim.swa_utils.AveragedModel` with a `get_ema_multi_avg_fn(ema_decay)` style update, or an equivalent short function). Evaluate, early-stop and save with the EMA weights.
5. **Fund shuffling** (`shuffle_funds`). Each training batch uses one random permutation of the 20 funds, applied to `x`, `hints` and `y` consistently.
6. **Volatility rescaling** (experiment, `vol_rescale.enabled`). With probability `prob`, pick k log-uniform in [k_min, k_max] per example and apply it consistently:
   - targets y × k; hint tables × k²;
   - unscaled `log_ret` and `ret_21` × k;
   - logged vol features (`swing_5`, `hl_range`, `down_vol_21`) + log k;
   - `log_vix` + log k (assumption: VIX scales with market volatility);
   - correlations, `vix_change_21`, `vix_slope`, `credit_21` and `rel_volume` unchanged.
   - Apply the training scaler after rescaling. Do it in a small function with a docstring stating these assumptions.
7. **Seed ensemble.** `main()` trains `n_seeds` copies (seed, seed+1, …).
   - Save each checkpoint plus the **average of their tables** as `data/forecasts/transformer_v2.npy` (train + validation only, in `index.csv` order).
   - Log per seed and for the ensemble to `results/train_log_v2.csv` and `results/train_checks_v2.json`, including validation NLL, validation min-variance portfolio volatility (both rules) and the parameter count.
8. Keep `fit`, `evaluate` and `predict` short. Reuse version 1 functions where possible.

**Done when:**
- one full run at the default config (λ = 0, no rescaling) finishes on CUDA;
- the ensemble validation NLL is reported next to DCC (13.87), MHEx (Step 5) and EWMA (15.16), plus the spread across seeds;
- epochs, best epoch and time are reported;
- the proposed λ grid is shown for review.

---

## Step 8 — Feature-group check (validation only)

Run the default model (width 24, λ = 0) with 3 seeds each, on three feature sets:
- **(a)** base only;
- **(b)** base + correlation;
- **(c)** base + correlation + stress (all 13).

Select features by the `feature_groups` in config, without code duplication.

- **Report:** validation NLL (mean ± spread across seeds) and validation portfolio volatility (both rules) for each set.
- **Caution in the report:** 2016–2019 has no crash, so the stress group may look useless on validation even if it matters in a crash.
- **Stop.** The owner decides which groups to keep.

**Done when:** the table is shown and the owner has chosen the feature set.

---

## Step 9 — Choosing the settings (new module `training/search.py`)

1. **Random search.** 25 random trials, 1 seed each, on the chosen feature set:
   - width ∈ {16, 24, 32}
   - dropout ∈ {0.1, 0.25, 0.4}
   - lr ∈ {3e-4, 1e-3, 3e-3}
   - weight_decay ∈ {0.01, 0.1}
   - Prune a trial if after 8 epochs its validation NLL is worse than the median trial at epoch 8.
   - Log every trial to `results/search_v2.csv` (settings, best validation NLL, best epoch, time).
2. **Rerun the best.** Rerun the best 5 trials with 3 seeds. Choose by **mean validation NLL + 0.5 × spread across seeds**.
3. **λ.** With those settings fixed, run λ ∈ {0, small, medium} (from Step 7) with 3 seeds. Choose λ by **validation min-variance portfolio volatility (uncapped)**, and report the validation NLL next to it. If λ > 0 makes NLL worse by more than 0.1, report this and stop for review.
4. **Experiments, 3 seeds each, at the chosen settings.** Report each against the chosen model:
   - volatility rescaling on (keep it only if validation NLL does not get worse by more than the seed spread; state that validation can't show crash benefits);
   - `time_reader: gru` (comparison);
   - `fund_identity: true` (comparison).
5. **Count everything.** Record the total number of configurations tried in Steps 8–9. It goes into the final report.

**Done when:** the final settings are chosen and the owner approves them.

---

## Step 10 — Freeze

1. Train the final model with `n_seeds` = 5 at the chosen settings. Also train the GRU comparison with 5 seeds.
2. Write `reports/test_protocol_v2.json`, following `reports/test_protocol.json`:
   - freeze time;
   - final settings and feature set;
   - selection rules used;
   - the number of configurations tried;
   - checkpoint sha256 (first 16 characters) for every seed;
   - the cap values;
   - the list of comparison models;
   - the statement that version 2 was designed after seeing round 1 test results.
3. Commit and push. **Nothing may change after this commit.**

**Done when:** the protocol file is committed and pushed and the owner says "run the test".

---

## Step 11 — Test run, once (2020–2026)

Reuse the code that produced `reports/test_results/` (round 1 test run). If it is not in the repository, write `evaluation/test_eval.py` that reproduces those tables.

1. **Reproduce validation first.** Before reading any test number, re-score validation for every model and confirm the scores match Steps 5–9 exactly; stop if not. Then load the test examples and compute forecasts:
   - historical, EWMA, Ledoit–Wolf, DCC-GARCH, **MHEx** (baselines fitted on training years only, as before);
   - version 2 Transformer (5-seed ensemble);
   - the GRU comparison;
   - round 1 results, reused from `reports/test_results/` as they are, not recomputed.
2. **Scores:** NLL and Frobenius; by year (2020, 2021, 2022, 2023–2026) and by VIX level (calm < 20, elevated 20–30, crisis > 30).
3. **Calibration:**
   - realized / predicted volatility of the equal-weight and min-variance portfolios;
   - the average of rᵀΣ⁻¹r over daily returns, which should be about 20.
4. **Significance:**
   - Diebold–Mariano on these pairs only: v2 vs DCC, v2 vs MHEx, v2 vs EWMA. Use HAC with `dm_max_lags` (20) and a Holm correction across the three pairs.
   - The **Model Confidence Set** (`arch.bootstrap.MCS`, already a dependency) over all models, on monthly NLL and on min-variance portfolio realized variance.
5. **Backtest:** every method, both rules (uncapped / capped), with the same summary columns as `backtest_summary.csv`, plus effective number of funds and turnover.
6. **Outputs:** save to `reports/test_results_v2/`, same file style as round 1 (CSV tables plus charts in the existing plot style).

**Done when:** all tables and charts exist, and nothing in the design was changed after seeing them.

---

## Step 12 — Reports and README

1. Write two short reports, docx + pdf, in the same style as `Report1_model_evolution` and `Report2_test_period`:
   - **`Report3_v2_design_and_tuning`:** what changed from version 1 and why (one line each, citing R2-1 … R2-8), the Step 8–9 tables, the final settings, and the number of configurations tried.
   - **`Report4_v2_test_period`:** the bottom line first, then the forecast accuracy, scenario, calibration, significance (DM + Holm, MCS) and backtest tables (both rules). Include this disclosure sentence: *"Version 2 was designed after round 1's test results were seen; 2020–2026 was used once for version 2, after freezing. N configurations were tried."* Show round 1 next to version 2. Say plainly if version 2 ties or loses.
2. **README:** add a short "Version 2" section with the run order (`python -m pipeline.…` commands) and where the results are.
3. Commit and push.

**Done when:** both reports are in `reports/`, the README is updated, and the branch is pushed. Stop for the owner's review.

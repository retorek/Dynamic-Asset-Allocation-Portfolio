# Task file — update branch `design-v1` (the model we present)

The project presents the **round 1 final model**: the EWMA-correction Transformer, "gate50", seeds 42–44. Version 2 (branch `design-v2`) is shown only as an alternative that was tried and didn't work.

Branch `design-v1` already holds this model, but only inside the experiment scripts. This task file makes `design-v1` a clean, self-explaining record of the presented model.

The work is **documentation and code organisation only**:
- No retraining of the presented model.
- No new results.
- **The test period is not run again.**
- The reports in `reports/` and everything under `experiments/runs/`, `experiments/logs/` and `experiments/dm/` stay **unchanged**. Their checksums are recorded in `reports/test_protocol.json`.

---

## How to work

- Work **one step at a time**. After each step, run its checks and `pytest`, show the results, and **stop for the owner's review**.
- Load and follow the **ponytail** skill for every file you write or change. If it isn't available, stop and say so.
- Use WSL and its git only.
  - Never force-push.
  - Never rewrite history.
  - Never touch `main`.
  - Commit to `design-v1` only after a step is approved, with messages like `v1 update step N: …`, then push to `origin design-v1`.
- Rules from `CLAUDE.md` still apply: no look-ahead, numbers in `config.yaml`, float64 for covariance code, short functions with a one-line docstring giving the WHY, ask before adding dependencies.
- Do not add new test files. Existing tests must pass.

---

## Step 0 — Protect version 2, then switch branches

Both branches share the git-ignored `data/` folder. Its current contents (`data/clean/`, `data/forecasts/`) belong to **version 2**: 13 features, hints, MHEx. The version 1 pipeline must not overwrite them without a backup.

1. On `design-v2`, run `git status` and report it. Nothing on `design-v2` is changed, **except** this:
   - `CLAUDE.md` is not tracked on any branch. If it stays untracked, switching branches can lose it.
   - Ask the owner: "Commit the current (version 2) `CLAUDE.md` to `design-v2`?"
   - If yes, commit it there alone (`v2: track CLAUDE.md`) and push.
   - If no, copy it to `data/_backup_v2/CLAUDE.md`.
2. **Back up the version 2 data:** copy `data/clean/` → `data/_backup_v2/clean/` and `data/forecasts/` → `data/_backup_v2/forecasts/`. Copy, don't move. Report the sizes.
3. `git checkout design-v1`, then `git pull`.
4. The owner has put `CLAUDE_v1_original.md` and this file (`TASKS_v1_update.md`) in the repo root. Both are untracked; leave them for now.

**Done when:** the version 2 data is backed up, you are on `design-v1`, and `git status` is reported.

---

## Step 1 — Rebuild the version 1 data and confirm it matches

1. **Find the data the scripts used.** The experiment scripts read the raw snapshot from `dynamic_asset_allocation/raw/*.parquet`, relative to where they were run, in WSL. Find that folder (search the WSL home and the repo) and report its path.
   - Compare its files with `data/raw/` (rows, first/last date, sha256, and the manifest that `download.py` writes).
   - Report whether they are the **same snapshot**. If they differ, stop and report what differs before going further.
2. **Rebuild the version 1 pipeline data** on this branch, in the README run order: features (11) → examples → splits and scaling → baselines (`data/clean/`, `data/forecasts/`, `results/scores.csv`).
3. **Check the rebuild:**
   - The rebuilt baseline validation scores must equal those committed in `results/scores.csv` (DCC-GARCH 13.87, EWMA 15.16, Ledoit–Wolf 16.82, historical 16.95). Use `git diff` on `results/`: committed result files must not change.
   - Report which EWMA λ the baseline chose (the rule is the better of 0.94 and 0.97 by training NLL). The EWMA-correction model uses this same `ewma` forecast as its input.

**Done when:** the snapshot comparison is reported, the version 1 data is rebuilt, and the baseline scores match the committed ones exactly.

---

## Step 2 — Put the presented model in the pipeline (`modeling/model.py`, `config.yaml`)

1. **Add the class.** Add `EwmaCorrected(RiskTableModel)` to `src/pipeline/modeling/model.py`, copied **in meaning** from `experiments/scripts/gate50.py` (lines ~315–338).
   - Formula: Σ = diag(s) · [(1 − g) · C_ewma + g · C_model] · diag(s), where:
     - s = EWMA volatility × exp(swing head);
     - g = sigmoid(gate);
     - C_model comes from the direction and noise heads.
   - The swing head weight and bias start at **0**, so the model starts exactly at EWMA's volatilities.
   - The gate is a trainable scalar. Its starting value comes from config: `gate_init: 0.0` means sigmoid = 0.5.
   - `forward(x, ewma)` takes the EWMA table (B, N, N) in float64 as a second input. Keep the notebook-like numbered stages with the shape after each line, as in `RiskTableModel.forward`.
   - **Parameter names must match the script exactly** (`project`, `fund_identity`, `time_reader`, `relation_reader`, `swing_head`, `direction_head`, `noise_head`, `gate`), so the saved `best.pt` files load with `strict=True`.
   - Reuse `build_table` / the correlation code instead of duplicating it where you can, without changing the math.
2. **`build_model(cfg)`** picks the class from `model.kind`: `full_table` (the existing model) or `ewma_corrected`.
3. **`config.yaml`.** Set the `model:` and `train:` sections to the **final** values from `experiments/runs/gate50_s42/config.json`: width 32, heads 4, time_layers 2, relation_layers 1, feed_forward 64, profile_size 8, dropout 0.25, init_swing 1.0, lr 0.001, weight_decay 0.1, the other train keys unchanged. Also add:
   - `kind: ewma_corrected`
   - `gate_init: 0.0`
   - `seeds: [42, 43, 44]`
   - a one-line comment giving the round 1 **starting** values (width 64, heads 4, feed_forward 128, dropout 0.1, weight_decay 0.01), so the history stays visible.

**Done when:**
- `count_parameters` is reported for the final `ewma_corrected` model;
- all three `experiments/runs/gate50_s4X/best.pt` files load with `strict=True`;
- a forward pass gives symmetric, positive-definite float64 tables.

---

## Step 3 — Train and verify through the pipeline (`training/train.py`)

1. **Make `train.py` handle `kind: ewma_corrected`:**
   - load `data/forecasts/ewma.npy` in `index.csv` order (train + validation rows only; test examples are never loaded);
   - pass it to the model;
   - log the gate value per epoch;
   - train one model per seed in `seeds`.
   - Keep the existing behaviour for `full_table`. Keep functions short and reuse the existing ones.
2. **Add an evaluation-only mode** (a `--from-checkpoints <folder>` argument, or the smallest equivalent). It loads the saved weights instead of training and writes the validation forecasts and scores.
3. **Main check, with no training:**
   - Load `experiments/runs/gate50_s42/43/44/best.pt` into the pipeline model and score validation. Each seed's validation NLL must match `experiments/runs/gate50_s4X/summary.json` (13.338, 13.319, 13.314) to 1e-3.
   - Do the same for `combo_s42/43/44` with `kind: full_table` (14.163, 14.053, 14.161).
   - If anything doesn't match, stop and report. The likely causes are the snapshot, the EWMA λ or a feature difference from Step 1.
4. **Optional, if the owner agrees:** retrain seed 42 through the pipeline on CUDA and report its validation NLL. GPU training is not bit-for-bit repeatable, so expect it to be close (within about 0.1), not equal. Do **not** overwrite anything in `experiments/`; write to `data/checkpoints/`.

**Done when:** all six checkpoints reproduce their recorded validation NLL through the pipeline code.

---

## Step 4 — Documentation

1. **`README.md`:** add a section **"The model (round 1 final)"**:
   - what it is, in 4–6 lines: a Transformer that learns a correction to EWMA's per-fund volatilities and a gate that mixes EWMA correlations with its own; about N learned numbers (from Step 2); seeds 42–44 averaged;
   - the evolution in one short table: base 14.32 → regularized 14.13 → EWMA-correction 13.37 → gate 0.5 13.32 (validation NLL, DCC-GARCH 13.87);
   - the test result: NLL 22.22 vs DCC-GARCH 21.13, p = 0.29, the whole gap in 2020; portfolio volatility 5.40% vs 5.39%;
   - how to rerun: pipeline commands for training and for `--from-checkpoints`;
   - where things are: `experiments/` (exact scripts and runs), `reports/` (Reports 1–2, test protocol);
   - one line: "A second design (version 2, branch `design-v2`) was tried afterwards and did not improve on this model; see Reports 3–4 on that branch."
   - Update the "Where the project stands" section so it no longer says the model is to come.
2. **`experiments/README.md`:** add a short "How to rerun these scripts" note. They read `dynamic_asset_allocation/raw/*.parquet` relative to the working folder (or Google Drive in Colab); point that folder at the snapshot found in Step 1. **Do not edit the scripts.** They are the record of exactly what ran.
3. **`CLAUDE.md` for this branch:**
   - Replace the working-tree `CLAUDE.md` with `CLAUDE_v1_original.md`, renamed to `CLAUDE.md`, then update it:
     - "team" → "owner" (solo project);
     - the model section: final model = EWMA-correction, settings in `config.yaml`;
     - the test period is used: it was scored once, see `reports/test_protocol.json`;
     - point to this task file.
   - Commit `CLAUDE.md` on `design-v1`. `CLAUDE_v1_original.md` is not committed; remove it after the rename.
4. **Software record.** Write `experiments/environment.json` with the Python, torch, CUDA and GPU versions of the WSL environment.
   - If the environment used for the round 1 runs can no longer be confirmed (it may have been upgraded for version 2), say so in the file: `"round1_runs": "not recorded; current environment shown"`.
   - Do not change `requirements.txt` without asking; report any mismatch.
5. **Commit this file** (`TASKS_v1_update.md`) on `design-v1` too.

**Done when:** the README, the `experiments/README.md` note, `CLAUDE.md` and the environment record are committed and pushed after review.

---

## Step 5 — Switch back and restore version 2

1. Run `pytest` and `git status` on `design-v1` (clean), then `git checkout design-v2`.
2. Restore the version 2 data: copy `data/_backup_v2/clean/` → `data/clean/` and `data/_backup_v2/forecasts/` → `data/forecasts/`.
3. **Check that version 2 is intact:**
   - `data/clean/features.npy` has 13 features;
   - `hints.npy` exists;
   - `CLAUDE.md` is the version 2 text;
   - `git status` on `design-v2` is clean.
4. Leave `data/_backup_v2/` in place and tell the owner it can be deleted.

**Done when:** both branches are clean and pushed, version 2's data is back in place, and a final summary lists every commit made on each branch.

# Transformer experiments (phase 3)

Everything behind `reports/Report1_model_evolution` and `reports/Report2_test_period`.
Test period (2020+) was scored once, with frozen weights (`reports/test_protocol.json`, sha256 of every checkpoint).

- `scripts/` — the scripts exactly as run (in WSL, GPU). Each reads `dynamic_asset_allocation/raw/*.parquet`
  (the frozen raw snapshot, not stored here) and writes under `runs/<name>/`. `EwmaCorrected` lives in `ewma_corr.py`.
  - `tune.py` first GPU run · `sweep.py` one-change sweeps · `eval_dm.py` combo + Diebold–Mariano
  - `ewma_corr.py` EWMA-correction model · `nogate.py` gate fixed at 0 · `gate50.py` gate starts at 0.5 (final)
  - `round.py` last tuning round (rel2, prof16, prof4, wide64) · `test_eval.py` the one test-period run
- `runs/<name>/` — `best.pt`, `train_log.csv`, `config.json`, `summary.json`; `runs/summary.csv` lists all runs.
  Final model = `gate50_s42/43/44`; comparison model = `combo_s42/43/44`.
- `dm/` validation Diebold–Mariano tables · `logs/` console output of each script · `runs_overview.csv` one-line-per-setting means.

**How to rerun these scripts.** They read `dynamic_asset_allocation/raw/*.parquet` relative to the working
folder (in Colab: on Google Drive). Copy `data/raw/funds.parquet`, `vix.parquet` and `irx.parquet` into that
folder; they are the same snapshot the runs used (checksums in `data/raw/manifest.json`). A missing file makes
a script download fresh data, which can differ. Do not edit the scripts: they are the record of what ran.
To check the saved weights without training, use `--from-checkpoints` (see the main README).

Validation NLL (3-seed mean): base 14.32 → combo 14.13 → EWMA-correction 13.32 (DCC-GARCH 13.87).
Test NLL: DCC-GARCH 21.13, final model 22.22 (p = 0.29); the gap is all 2020.
The test period is now used: any further model change needs a new, unseen period.

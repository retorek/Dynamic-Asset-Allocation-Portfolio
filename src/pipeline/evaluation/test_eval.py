"""Step 11 (v2) — one-shot evaluation on the test years, after the freeze.

    python -m pipeline.evaluation.test_eval validation   # dry run on validation years: same code, no test data read
    python -m pipeline.evaluation.test_eval test         # the real run; needs reports/test_protocol_v2.json

Before any test number is read, validation is re-scored for every model and must match the saved forecasts.
"""
import copy
import json
import sys

import numpy as np
import pandas as pd
import torch
from arch.bootstrap import MCS
from statsmodels.stats.multitest import multipletests

from pipeline.config import PROJECT_ROOT, TRADING_DAYS_PER_YEAR as YEAR, checkpoint_dir, clean_dir, forecast_dir, load_config, results_dir, used_features
from pipeline.data.examples import load_feature_dates
from pipeline.evaluation.backtest import RULES, rebalance_positions, rule_solvers, run_backtest, summarize
from pipeline.evaluation.metrics import dm_test, frobenius_gap, gaussian_nll, labels
from pipeline.modeling.baselines import dcc_garch_forecasts, ensure_pd, ewma_covs, historical_cov, ledoit_wolf_cov
from pipeline.modeling.model import build_model
from pipeline.plotstyle import SERIES, apply_style, save
from pipeline.training.train import make_tensors, predict

BASELINES = ["historical", "ewma", "ledoit_wolf", "dcc_garch", "mhex"]
MODELS = BASELINES + ["v2", "v2_gru"]
STORED = {"v2": "transformer_v2", "v2_gru": "transformer_gru"}   # saved ensembles from Step 10
CHECKPOINTS = {"v2": "transformer_v2_seed{}.pt", "v2_gru": "transformer_gru_seed{}.pt"}
DM_PAIRS = [("v2", "dcc_garch"), ("v2", "mhex"), ("v2", "ewma")]


# ---------- forecasts ----------

def load_inputs(cfg: dict, window: str) -> dict:
    """Examples of one window (train and validation tables are read for fitting only), plus all arrays."""
    table = pd.read_csv(clean_dir() / "examples.csv")
    names = json.loads((clean_dir() / "feature_names.json").read_text(encoding="utf-8"))
    used = used_features(cfg)
    return {"rows": table[table["split"] == window].reset_index(drop=True), "R": np.load(clean_dir() / "returns_pct.npy"),
            "dates": load_feature_dates(), "hints": np.load(clean_dir() / "hints.npy"),
            "features": np.load(clean_dir() / "features_scaled.npy")[..., [names.index(n) for n in used]]}


def baseline_forecasts(cfg: dict, inp: dict) -> dict:
    """Baselines for the window's examples, with settings fitted on training years only (saved by earlier steps)."""
    R, idx, L, H = inp["R"], inp["rows"]["i"].to_numpy(), cfg["lookback"], cfg["horizon"]
    lam = json.loads((results_dir() / "baseline_checks.json").read_text(encoding="utf-8"))["ewma_chosen_lambda"]
    w = np.array(json.loads((results_dir() / "mhex_checks.json").read_text(encoding="utf-8"))["weights"])
    return {"historical": ensure_pd(np.stack([historical_cov(R, i, L) for i in idx]), "historical", []),
            "ewma": ewma_covs(R, float(lam), L)[idx],
            "ledoit_wolf": np.stack([ledoit_wolf_cov(R, i, L) for i in idx]),
            "dcc_garch": dcc_garch_forecasts(R, inp["dates"], cfg["train_end"], H)[0][idx],
            "mhex": np.einsum("k,tkij->tij", w, inp["hints"][idx])}


def ensemble_forecast(cfg: dict, inp: dict, kind: str) -> np.ndarray:
    """Average of the frozen seeds' tables (kind v2 or v2_gru)."""
    c = copy.deepcopy(cfg)
    if kind == "v2_gru":
        c["model"]["time_reader"] = "gru"
    x, h, _ = make_tensors(inp["rows"], inp["features"], inp["hints"], inp["R"], cfg["lookback"], cfg["horizon"], cfg["train"]["device"])
    tables = []
    for k in range(cfg["train"]["n_seeds"]):
        model = build_model(c).to(cfg["train"]["device"])
        model.load_state_dict(torch.load(checkpoint_dir() / CHECKPOINTS[kind].format(cfg["seed"] + k), map_location=cfg["train"]["device"]))
        tables.append(predict(model, x, h, cfg["train"]["batch_size"]))
    return np.mean(tables, axis=0)


def all_forecasts(cfg: dict, window: str) -> tuple[dict, dict]:
    """Every model's tables for one window, in example order."""
    inp = load_inputs(cfg, window)
    return {**baseline_forecasts(cfg, inp), "v2": ensemble_forecast(cfg, inp, "v2"), "v2_gru": ensemble_forecast(cfg, inp, "v2_gru")}, inp


def check_validation_reproduced(cfg: dict) -> None:
    """Stop before any test number is read if validation scores differ from what Steps 5-10 saved."""
    forecasts, inp = all_forecasts(cfg, "validation")
    index = pd.read_csv(forecast_dir() / "index.csv")
    stored_rows = np.flatnonzero((index["split"] == "validation").to_numpy())
    for name, F in forecasts.items():
        saved = np.load(forecast_dir() / f"{STORED.get(name, name)}.npy", mmap_mode="r")[stored_rows]
        # DCC's fitted a, b move by ~1e-6 with the scipy/arch version (saved on Windows, re-run in WSL); GPU sums vary too
        gap = float((np.abs(F - saved).max(axis=(1, 2)) / np.abs(saved).max(axis=(1, 2))).max())   # per table, so near-zero entries do not dominate
        if not gap <= (1e-4 if name in (*STORED, "dcc_garch") else 1e-6):
            raise SystemExit(f"validation forecasts of {name} differ from the saved ones by {gap:.1e}: stop (nothing from test was read)")
        print(f"validation reproduced: {name}  NLL {np.mean([gaussian_nll(F[k], labels(inp['R'], i, cfg['horizon'])) for k, i in enumerate(inp['rows']['i'])]):.3f}")


# ---------- scores, scenarios, calibration ----------

def per_example_losses(forecasts: dict, inp: dict, horizon: int) -> tuple[dict, dict, dict]:
    """NLL, Frobenius gap and mean y' Sigma^-1 y for every example and model."""
    Y = [labels(inp["R"], i, horizon) for i in inp["rows"]["i"]]
    nll = {m: np.array([gaussian_nll(F[k], y) for k, y in enumerate(Y)]) for m, F in forecasts.items()}
    fro = {m: np.array([frobenius_gap(F[k], y) for k, y in enumerate(Y)]) for m, F in forecasts.items()}
    quad = {m: np.array([np.mean(np.einsum("hn,nh->h", y, np.linalg.solve(F[k], y.T))) for k, y in enumerate(Y)])
            for m, F in forecasts.items()}
    return nll, fro, quad


def scenario_labels(inp: dict, vix: pd.Series) -> dict:
    """Calendar-year buckets and VIX-on-day-t buckets of the window's examples."""
    dates_t = inp["dates"][inp["rows"]["i"].to_numpy()]
    v = vix.reindex(inp["dates"]).to_numpy()[inp["rows"]["i"].to_numpy()]
    return {"year": np.select([dates_t.year == 2020, dates_t.year == 2021, dates_t.year == 2022], ["2020", "2021", "2022"], "2023-2026"),
            "vix": np.select([v < 20, v <= 30], ["calm (<20)", "elevated (20-30)"], "crisis (>30)")}


def scenario_table(groups: np.ndarray, nll: dict, fro: dict) -> pd.DataFrame:
    """Mean scores of every model inside each scenario."""
    return pd.DataFrame([{"scenario": g, "examples": int((groups == g).sum()), "model": m,
                          "mean_nll": nll[m][groups == g].mean(), "mean_frobenius": fro[m][groups == g].mean()}
                         for g in sorted(set(groups)) for m in nll])


def significance(nll: dict, fro: dict, max_lags: int) -> pd.DataFrame:
    """Diebold-Mariano on the three agreed pairs, Holm-corrected across the pairs within each loss."""
    rows = []
    for loss_name, L in (("nll", nll), ("frobenius", fro)):
        part = [{"loss": loss_name, "model": a, "vs": b, "mean_diff": float((L[a] - L[b]).mean()), **dict(zip(["t", "p"], dm_test(L[a], L[b], max_lags)))}
                for a, b in DM_PAIRS]
        for r, p in zip(part, multipletests([r["p"] for r in part], method="holm")[1]):
            rows.append({**r, "p_holm": float(p)})
    return pd.DataFrame(rows)


def mcs_table(losses: dict, cfg: dict, label: str) -> pd.DataFrame:
    """Model Confidence Set: which models cannot be told apart from the best (p-value >= 0.10 is in the set)."""
    mcs = MCS(pd.DataFrame(losses), size=0.10, reps=1000, block_size=3, seed=cfg["seed"])
    mcs.compute()
    return pd.DataFrame({"loss": label, "model": mcs.pvalues.index, "mcs_p": mcs.pvalues["Pvalue"].to_numpy(),
                         "in_set": [m in set(mcs.included) for m in mcs.pvalues.index]})


# ---------- backtest ----------

def backtest(cfg: dict, forecasts: dict, inp: dict, irx: pd.Series) -> dict:
    """Both weight rules for every model plus equal weight; returns summary rows, daily returns and per-period facts."""
    R, dates, H = inp["R"], inp["dates"], cfg["horizon"]
    idx = inp["rows"]["i"].to_numpy()
    reb = rebalance_positions(dates, dates[idx[0]], dates[idx[-1] + H], H)
    row_of = {i: k for k, i in enumerate(idx)}
    rf = irx.reindex(dates) / YEAR
    solvers, out = rule_solvers(cfg), {"summary": [], "daily": {}, "period_var": {}, "pred_real": []}
    for rule in RULES:
        weights = {m: np.stack([solvers[rule](forecasts[m][row_of[i]]) for i in reb]) for m in MODELS}
        weights["equal_weight"] = np.full((len(reb), R.shape[1]), 1 / R.shape[1])
        for m, W in weights.items():
            bt = run_backtest(W, R, reb, H, cfg["trading_cost"])
            s = pd.Series(bt["daily"], index=dates[bt["days"]])
            out["daily"][(m, rule)] = s
            out["period_var"][(m, rule)] = (bt["daily"].reshape(len(reb), H) ** 2).mean(axis=1)
            out["summary"].append({"method": m, "rule": rule, **summarize(s, rf.iloc[bt["days"]].set_axis(s.index), bt["turnovers"], W),
                                   "mean_effective_funds": float(np.mean(1 / (W ** 2).sum(axis=1)))})
            if m != "equal_weight":
                pred = np.array([np.sqrt(w @ forecasts[m][row_of[i]] @ w) for w, i in zip(W, reb)])
                out["pred_real"].append({"method": m, "rule": rule, "realized_over_predicted_vol":
                                         float(np.exp(np.mean(np.log(np.sqrt(out["period_var"][(m, rule)]) / pred))))})
    out["reb"] = reb
    return out


def equal_weight_calibration(forecasts: dict, inp: dict, horizon: int) -> pd.DataFrame:
    """Realized over predicted volatility of the equal-weight portfolio (above 1 = risk underestimated)."""
    n = inp["R"].shape[1]
    w = np.full(n, 1 / n)
    idx = inp["rows"]["i"].to_numpy()
    real = np.array([np.sqrt(np.mean((labels(inp["R"], i, horizon) @ w) ** 2)) for i in idx])
    return pd.DataFrame([{"method": m, "realized_over_predicted_vol": float(np.exp(np.mean(np.log(real / np.array([np.sqrt(w @ S @ w) for S in F])))))}
                         for m, F in forecasts.items()])


# ---------- charts ----------

def charts(out_dir, bt: dict, forecasts: dict, inp: dict, horizon: int) -> None:
    """Wealth and drawdown per rule, predicted vs realized risk, and scores by VIX scenario are saved by the caller."""
    import matplotlib.pyplot as plt
    apply_style()
    for rule in RULES:
        fig, ax = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
        for k, m in enumerate(MODELS + ["equal_weight"]):
            wealth = (1 + bt["daily"][(m, rule)] / 100).cumprod()
            ax[0].plot(wealth.index, wealth, color=SERIES[k % len(SERIES)], label=m)
            ax[1].plot(wealth.index, (wealth / wealth.cummax() - 1) * 100, color=SERIES[k % len(SERIES)])
        ax[0].set_ylabel("Wealth (start = 1)")
        ax[1].set_ylabel("Drawdown (%)")
        ax[0].set_title(f"Backtest, {rule} min-variance")
        ax[0].legend(ncol=3, fontsize=7)
        save(fig, out_dir / f"chart_wealth_{rule}.png")
    n, idx = inp["R"].shape[1], inp["rows"]["i"].to_numpy()
    w = np.full(n, 1 / n)
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.plot(inp["dates"][idx], [np.sqrt(np.mean((labels(inp["R"], i, horizon) @ w) ** 2) * YEAR) for i in idx], color="black", label="realized")
    for k, m in enumerate(["dcc_garch", "ewma", "mhex", "v2"]):
        ax.plot(inp["dates"][idx], [np.sqrt(w @ S @ w * YEAR) for S in forecasts[m]], color=SERIES[k], label=f"predicted: {m}")
    ax.set_ylabel("Equal-weight volatility (% per year)")
    ax.legend(fontsize=7)
    save(fig, out_dir / "chart_pred_vs_realized.png")


def main(window: str) -> None:
    cfg = load_config()
    if window == "test" and not (PROJECT_ROOT / "reports" / "test_protocol_v2.json").exists():
        raise SystemExit("reports/test_protocol_v2.json is missing: freeze first (Step 10)")
    out_dir = PROJECT_ROOT / "reports" / "test_results_v2" if window == "test" else results_dir() / "dry_run_v2"
    out_dir.mkdir(parents=True, exist_ok=True)
    check_validation_reproduced(cfg)
    forecasts, inp = all_forecasts(cfg, window)
    H = cfg["horizon"]
    nll, fro, quad = per_example_losses(forecasts, inp, H)
    scores = pd.DataFrame({"mean_nll": {m: nll[m].mean() for m in MODELS}, "mean_frobenius": {m: fro[m].mean() for m in MODELS},
                           "mean_y_sigma_inv_y": {m: quad[m].mean() for m in MODELS}})
    scores.to_csv(out_dir / "forecast_scores.csv", index_label="model")
    vix = pd.read_parquet(clean_dir() / "vix.parquet").iloc[:, 0]
    groups = scenario_labels(inp, vix)
    scenario_table(groups["year"], nll, fro).to_csv(out_dir / "scenario_year.csv", index=False)
    scenario_table(groups["vix"], nll, fro).to_csv(out_dir / "scenario_vix.csv", index=False)
    significance(nll, fro, cfg["dm_max_lags"]).to_csv(out_dir / "dm_tests.csv", index=False)
    irx = pd.read_parquet(clean_dir() / "irx.parquet").iloc[:, 0]
    bt = backtest(cfg, forecasts, inp, irx)
    pd.DataFrame(bt["summary"]).round(4).to_csv(out_dir / "backtest_summary.csv", index=False)
    calib = equal_weight_calibration(forecasts, inp, H).merge(pd.DataFrame(bt["pred_real"]), on="method", how="outer", suffixes=("_equal_weight", "_min_variance"))
    calib.to_csv(out_dir / "calibration.csv", index=False)
    row_of = {i: k for k, i in enumerate(inp["rows"]["i"])}
    monthly = [row_of[i] for i in bt["reb"]]
    mcs = [mcs_table({m: nll[m][monthly] for m in MODELS}, cfg, "monthly_nll")] + \
          [mcs_table({m: bt["period_var"][(m, rule)] for m in MODELS}, cfg, f"min_variance_realized_variance_{rule}") for rule in RULES]
    pd.concat(mcs).to_csv(out_dir / "mcs.csv", index=False)
    if window == "test":
        for name in ("forecast_scores", "backtest_summary"):
            pd.read_csv(PROJECT_ROOT / "reports" / "test_results" / f"{name}.csv").to_csv(out_dir / f"round1_{name}.csv", index=False)
    charts(out_dir, bt, forecasts, inp, H)
    print(scores.round(3).to_string())


if __name__ == "__main__":
    if sys.argv[1:] not in (["test"], ["validation"]):
        raise SystemExit("usage: python -m pipeline.evaluation.test_eval validation|test")
    main(sys.argv[1])

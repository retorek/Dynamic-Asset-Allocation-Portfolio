"""Compute once everything the interface shows, so the app never loads the network or runs an optimiser.

    python -m pipeline.interface.precompute

Writes data/app/: days.csv, tables.npz, returns.npz, weights.csv, backtest_daily.csv, meta.json.
"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize

from pipeline.config import PROJECT_ROOT, TRADING_DAYS_PER_YEAR as YEAR, clean_dir, forecast_dir, load_config
from pipeline.data.examples import load_feature_dates
from pipeline.evaluation.backtest import equal_weights, min_variance_weights, rebalance_positions, run_backtest, summarize
from pipeline.evaluation.metrics import gaussian_nll, labels
from pipeline.modeling.baselines import dcc_garch_forecasts, ewma_covs, historical_cov, ledoit_wolf_cov
from pipeline.modeling.model import build_model, count_parameters
from pipeline.training.train import make_tensors, predict

RUNS = PROJECT_ROOT / "experiments" / "runs"
BASELINES = ["historical", "ewma", "ledoit_wolf", "dcc_garch"]


def app_dir() -> Path:
    """Compact files for the interface (git-ignored with the rest of data/)."""
    path = PROJECT_ROOT / "data" / "app"
    path.mkdir(parents=True, exist_ok=True)
    return path


def min_variance_weights_capped(sigma: np.ndarray, max_weight: float, group_idx: list[int], group_max: float) -> np.ndarray:
    """Min-variance with a cap per fund and on the bond group, so one fund or asset class cannot dominate."""
    n = len(sigma)
    res = minimize(lambda w: w @ sigma @ w, np.full(n, 1 / n), jac=lambda w: 2 * sigma @ w, method="SLSQP",
                   bounds=[(0, max_weight)] * n,
                   constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1},
                                {"type": "ineq", "fun": lambda w: group_max - w[group_idx].sum()}],
                   options={"ftol": 1e-12, "maxiter": 1000})
    if not res.success:
        raise RuntimeError(f"capped min-variance optimization failed: {res.message}")
    return np.clip(res.x, 0, max_weight)   # round-off only


def baseline_tables(cfg: dict, R: np.ndarray, dates: pd.DatetimeIndex, idx: np.ndarray) -> dict:
    """Baselines on every example day, test included, with the pipeline's own functions and training-only fits."""
    L = cfg["lookback"]
    checks = json.loads((PROJECT_ROOT / "results" / "baseline_checks.json").read_text(encoding="utf-8"))
    dcc, _ = dcc_garch_forecasts(R, dates, cfg["train_end"], cfg["horizon"])
    return {"historical": np.stack([historical_cov(R, i, L) for i in idx]),
            "ewma": ewma_covs(R, checks["ewma_chosen_lambda"], L)[idx],
            "ledoit_wolf": np.stack([ledoit_wolf_cov(R, i, L) for i in idx]),
            "dcc_garch": dcc[idx]}


def seed_model(cfg: dict, seed: int) -> torch.nn.Module:
    """The presented model with one seed's saved weights."""
    model = build_model(cfg)
    model.load_state_dict(torch.load(RUNS / f"gate50_s{seed}" / "best.pt", map_location="cpu"), strict=True)
    return model.eval()


def rule_solvers(cfg: dict) -> dict:
    """The two weight rules by name, caps from the config."""
    pf = cfg["portfolio"]
    group = [cfg["tickers"].index(t) for t in pf["bond_group"]]
    return {"uncapped": min_variance_weights,
            "capped": lambda S: min_variance_weights_capped(S, pf["max_weight"], group, pf["bond_group_max"])}


def backtests(cfg: dict, tables: dict, R: np.ndarray, dates: pd.DatetimeIndex, idx: np.ndarray) -> tuple:
    """Weights at every test rebalance and the daily series they produce, for both rules."""
    H = cfg["horizon"]
    start = dates[dates > pd.Timestamp(cfg["val_end"])][0]
    reb = rebalance_positions(dates, start, dates[-1], H)
    row_of = {i: k for k, i in enumerate(idx)}
    weights, daily = [], []
    for rule, solve in rule_solvers(cfg).items():
        W = {m: np.stack([solve(F[row_of[i]]) for i in reb]) for m, F in tables.items()}
        W["equal_weight"] = np.tile(equal_weights(R.shape[1]), (len(reb), 1))
        for name, w in W.items():
            out = run_backtest(w, R, reb, H, cfg["trading_cost"])
            frame = pd.DataFrame(w, columns=cfg["tickers"])
            frame.insert(0, "turnover", out["turnovers"])
            frame.insert(0, "date", dates[reb])
            weights.append(frame.assign(rule=rule, method=name))
            if name == "model":          # the model's performance is the mean over seeds, as published
                continue
            wealth = np.cumprod(1 + out["daily"] / 100)
            daily.append(pd.DataFrame({"rule": rule, "method": name, "date": dates[out["days"]], "ret_pct": out["daily"],
                                       "wealth": wealth,
                                       "drawdown_pct": (wealth / np.maximum.accumulate(wealth) - 1) * 100}))
    return pd.concat(weights, ignore_index=True), pd.concat(daily, ignore_index=True)


def check_tables(cfg: dict, tables: dict, data: tuple, use: pd.DataFrame, R: np.ndarray) -> None:
    """Stored tables are valid, the model loaded right, and train/validation baselines equal the pipeline's."""
    for name, F in tables.items():
        S = F.astype(np.float32).astype(np.float64)
        assert np.abs(S - S.transpose(0, 2, 1)).max() < 1e-5, f"{name} not symmetric"
        assert np.linalg.eigvalsh(S).min() > 0, f"{name} not positive definite"
    old = pd.read_csv(forecast_dir() / "index.csv")["i"].to_numpy()
    n = len(old)
    assert (use["i"].to_numpy()[:n] == old).all()
    for name in BASELINES:
        assert np.allclose(tables[name][:n], np.load(forecast_dir() / f"{name}.npy"), rtol=1e-4, atol=1e-6), name
    k = int(np.flatnonzero(use["split"] == "validation")[100])
    x, ewma = data
    manual = sum(predict(seed_model(cfg, s), (x[k:k + 1], ewma[k:k + 1]), 1)[0] for s in cfg["train"]["seeds"]) / len(cfg["train"]["seeds"])
    assert np.allclose(tables["model"][k], manual, rtol=1e-5), "model table is not the seed average"
    for s in cfg["train"]["seeds"]:
        rows = np.flatnonzero(use["split"] == "validation")
        nll = np.mean([gaussian_nll(tables[f"tf_corr_s{s}"][r], labels(R, use["i"].iloc[r], cfg["horizon"])) for r in rows])
        want = json.loads((RUNS / f"gate50_s{s}" / "summary.json").read_text())["best_val_nll"]
        print(f"seed {s}: validation NLL {nll:.4f} (training run {want:.4f})")
        assert abs(nll - want) < 0.02


def check_backtests(cfg: dict, weights: pd.DataFrame, daily: pd.DataFrame) -> None:
    """Capped weights respect the limits; uncapped results reproduce the published test table."""
    pf, t = cfg["portfolio"], cfg["tickers"]
    capped = weights[weights["rule"] == "capped"]
    capped = capped[capped["method"] != "equal_weight"]
    assert capped[t].to_numpy().max() <= pf["max_weight"] + 1e-9 and capped[t].to_numpy().min() >= 0
    assert capped[pf["bond_group"]].sum(axis=1).max() <= pf["bond_group_max"] + 1e-9
    assert np.allclose(weights[t].sum(axis=1), 1, atol=1e-8)
    published = pd.read_csv(PROJECT_ROOT / "reports" / "test_results" / "backtest_summary.csv", index_col=0)
    irx = pd.read_parquet(clean_dir() / "irx.parquet").iloc[:, 0]
    got = {}
    for name, d in daily[daily["rule"] == "uncapped"].groupby("method"):
        s = d.set_index("date")["ret_pct"]
        w = weights[(weights["rule"] == "uncapped") & (weights["method"] == name)]
        got[name] = summarize(s, irx.reindex(s.index) / YEAR, w["turnover"].to_numpy(), w[t].to_numpy())
    got = pd.DataFrame(got).T
    got.loc["tf_corr"] = got.filter(like="tf_corr_s", axis=0).mean()
    both = [m for m in got.index if m in published.index]
    cols = ["ann_vol_pct", "ann_return_pct", "sharpe", "max_drawdown_pct", "mean_turnover", "largest_weight"]
    gap = (got.loc[both, cols] - published.loc[both, cols]).astype(float).abs()
    print("published vs recomputed, largest absolute gap per column:\n" + gap.max().to_string())
    print(got.loc[both, ["ann_vol_pct"]].assign(published=published.loc[both, "ann_vol_pct"]).to_string())
    assert abs(got.loc["dcc_garch", "ann_vol_pct"] - published.loc["dcc_garch", "ann_vol_pct"]) < 0.01


def fund_metadata(tickers: list[str]) -> list[dict]:
    """Name and asset class of each fund, read from the README table so they are not typed twice."""
    found = {}
    for asset_class, funds in re.findall(r"^\| ([^|]+?) \| ([A-Z]{3} \(.+?) \|\r?$",
                                         (PROJECT_ROOT / "README.md").read_text(encoding="utf-8"), re.M):
        for ticker, name in re.findall(r"([A-Z]{3}) \((.+?)\)(?:, |$)", funds):
            found[ticker] = {"ticker": ticker, "name": name[0].upper() + name[1:], "asset_class": asset_class}
    assert sorted(found) == sorted(tickers), "README fund table differs from config.yaml"
    return [{**found[t], "order": k} for k, t in enumerate(tickers)]


def market_data(dates: pd.DatetimeIndex, tickers: list[str]) -> tuple[pd.DatetimeIndex, np.ndarray, np.ndarray]:
    """Simple returns (%) and the daily T-bill rate (%) on every trading day, for the live simulation."""
    returns = pd.read_parquet(clean_dir() / "ret_simple_pct.parquet")[tickers].dropna()   # first day has no return
    rf = pd.read_parquet(clean_dir() / "irx.parquet").iloc[:, 0].reindex(returns.index) / YEAR
    R = returns.to_numpy(np.float64)
    assert np.isfinite(R).all() and np.isfinite(rf.to_numpy()).all()
    old = np.load(clean_dir() / "returns_pct.npy")
    sample = np.linspace(0, len(dates) - 1, 50, dtype=int)
    assert np.allclose(R[returns.index.get_indexer(dates[sample])], old[sample]), "returns differ from returns_pct.npy"
    return returns.index, R, rf.to_numpy()


def main() -> None:
    cfg = load_config()
    R = np.load(clean_dir() / "returns_pct.npy")
    dates = load_feature_dates()
    examples = pd.read_csv(clean_dir() / "examples.csv")
    use = examples[examples["split"] != "gap"].reset_index(drop=True)
    idx = use["i"].to_numpy()

    tables = baseline_tables(cfg, R, dates, idx)
    features = np.load(clean_dir() / "features_scaled.npy")
    x, _ = make_tensors(use, features, R, cfg["lookback"], cfg["horizon"])
    data = (x, torch.tensor(tables["ewma"], dtype=torch.float64))
    models = {s: seed_model(cfg, s) for s in cfg["train"]["seeds"]}
    for s, model in models.items():
        tables[f"tf_corr_s{s}"] = predict(model, data, cfg["train"]["batch_size"])
    tables["model"] = np.mean([tables[f"tf_corr_s{s}"] for s in models], axis=0)
    check_tables(cfg, tables, data, use, R)

    weights, daily = backtests(cfg, tables, R, dates, idx)
    check_backtests(cfg, weights, daily)

    out = app_dir()
    irx = pd.read_parquet(clean_dir() / "irx.parquet").iloc[:, 0].reindex(dates).to_numpy()
    market_dates, returns, rf = market_data(dates, cfg["tickers"])
    row = market_dates.get_indexer(dates[idx])
    assert (row >= 0).all() and len(set(row)) == len(row), "every example day needs exactly one returns row"
    use[["date_t", "split"]].assign(irx_pct=irx[idx], row=row).to_csv(out / "days.csv", index=False)
    np.savez(out / "returns.npz", dates=market_dates.to_numpy("datetime64[D]"), returns_pct=returns, rf_pct=rf)
    stored = {m: tables[m].astype(np.float32) for m in ["model", *BASELINES]}
    np.savez(out / "tables.npz", **stored)
    weights.to_csv(out / "weights.csv", index=False, date_format="%Y-%m-%d")
    daily.assign(rf_pct=pd.Series(irx / YEAR, index=dates).reindex(daily["date"]).to_numpy()).to_csv(
        out / "backtest_daily.csv", index=False, date_format="%Y-%m-%d")
    meta = {"tickers": cfg["tickers"], "funds": fund_metadata(cfg["tickers"]),
            "n_parameters": count_parameters(models[cfg["train"]["seeds"][0]]),
            "gate_per_seed": {str(s): float(torch.sigmoid(m.gate.detach())) for s, m in models.items()}}
    (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in meta.items() if k not in ("tickers", "funds")}, indent=2))
    for f in sorted(out.iterdir()):
        print(f"{f.name}: {f.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()

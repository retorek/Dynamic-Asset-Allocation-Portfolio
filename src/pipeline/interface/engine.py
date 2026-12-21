"""Allocation rules, risk figures and the simulation loop: plain NumPy, no Streamlit, so they can be checked alone.

Units: returns and rates in % per day, covariance tables in %^2 per day, weights as fractions, money in USD.
Weights cover the funds only; whatever they leave below 1 is cash earning the T-bill rate.
"""
import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm

from pipeline.config import TRADING_DAYS_PER_YEAR as YEAR
from pipeline.evaluation.backtest import equal_weights, min_variance_weights

STRATEGIES = ["custom", "min_variance", "risk_target", "equal_weight"]


# ---------- allocation rules ----------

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


def annual_vol(sigma: np.ndarray, w: np.ndarray) -> float:
    """Predicted portfolio volatility, % p.a."""
    return float(np.sqrt(w @ sigma @ w * YEAR))


def strategy_weights(strategy: str, sigma: np.ndarray, custom: np.ndarray | None = None,
                     cap: tuple | None = None, target_vol: float | None = None) -> np.ndarray:
    """Target weights from the forecast of one date; cap = (max per fund, bond positions, max in bonds) or None."""
    if strategy == "custom":
        return custom
    if strategy == "equal_weight":
        return equal_weights(len(sigma))
    w = min_variance_weights(sigma) if cap is None else min_variance_weights_capped(sigma, *cap)
    if strategy == "risk_target":
        return w * min(1.0, target_vol / annual_vol(sigma, w))
    return w


# ---------- risk figures ----------

def risk_figures(w: np.ndarray, sigma: np.ndarray, capital: float, horizon: int, level: float) -> dict:
    """Gaussian value-at-risk and expected shortfall over one holding period, and who drives the variance."""
    variance = float(w @ sigma @ w)
    sigma_h = np.sqrt(horizon * variance) / 100
    z = norm.ppf(level)
    risky = w / w.sum()
    return {"ann_vol": annual_vol(sigma, w), "sigma_h": float(sigma_h),
            "var": float(z * sigma_h * capital),
            "es": float(norm.pdf(z) / (1 - level) * sigma_h * capital),
            "effective_funds": float(1 / (risky ** 2).sum()),
            "contribution": w * (sigma @ w) / variance}


# ---------- simulation ----------

def simulate(R: np.ndarray, rf: np.ndarray, sigma_at, target_at, start: int, end: int, horizon: int,
             capital: float, rebalance: bool, level: float, cost: float = 0.0) -> dict:
    """Run a portfolio from the close of row `start` to the close of row `end`.

    Every `horizon` days the forecast of that day, sigma_at(row), gives the predicted risk and (when
    rebalancing) the new weights, target_at(row). Nothing later than the row is passed in, so no look-ahead.
    """
    funds, cash = np.zeros(R.shape[1]), capital
    values, rows, log, turnovers, weights = [capital], [start], [], [], []
    for t in range(start, end, horizon):
        value = funds.sum() + cash
        if rebalance or t == start:
            w = target_at(t)
            turnover = float(np.abs(w - funds / value).sum())
            fee = cost * turnover * value
            funds, cash = w * (value - fee), (1 - w.sum()) * (value - fee)
            turnovers.append(turnover)
        w = funds / (funds.sum() + cash)
        weights.append(w)
        risk = risk_figures(w, sigma_at(t), value, horizon, level)
        days = range(t + 1, min(t + horizon, end) + 1)
        for d in days:
            funds = funds * (1 + R[d] / 100)
            cash = cash * (1 + rf[d] / 100)
            values.append(funds.sum() + cash)
            rows.append(d)
        path = np.array(values[-len(days) - 1:])
        pnl = path[-1] - value
        full = len(days) == horizon
        log.append({"row": t, "pred_vol": risk["ann_vol"], "var": risk["var"], "sigma_h": risk["sigma_h"],
                    "value": value, "pnl": pnl, "days": len(days),
                    "real_vol": float(np.std(np.diff(path) / path[:-1], ddof=1) * np.sqrt(YEAR) * 100) if len(days) > 1 else np.nan,
                    "breach": bool(pnl < -risk["var"]) if full else None})
    values = np.array(values)
    return {"rows": np.array(rows), "values": values, "daily": np.diff(values) / values[:-1] * 100,
            "log": log, "turnovers": np.array(turnovers), "weights": np.array(weights)}


def band(out: dict, level: float) -> tuple[np.ndarray, np.ndarray]:
    """Predicted range for every simulated day: the period's starting value +/- z x sigma over the holding period."""
    z = norm.ppf(level)
    counts = [p["days"] for p in out["log"]]
    mid = np.repeat([p["value"] for p in out["log"]], counts)
    half = np.repeat([z * p["sigma_h"] * p["value"] for p in out["log"]], counts)
    return mid - half, mid + half


def summary(out: dict, rf: np.ndarray, level: float) -> dict:
    """The figures of one simulated run; same definitions as the published backtest."""
    values, daily = out["values"], out["daily"]
    excess = daily - rf[out["rows"][1:]]
    full = [p for p in out["log"] if p["breach"] is not None]
    return {"final_value": float(values[-1]),
            "ann_return": float(daily.mean() * YEAR),
            "ann_vol": float(daily.std(ddof=1) * np.sqrt(YEAR)),
            "sharpe": float(excess.mean() / excess.std(ddof=1) * np.sqrt(YEAR)),
            "max_drawdown": float((values / np.maximum.accumulate(values) - 1).min() * 100),
            "worst_month": float(min((p["pnl"] / p["value"] for p in full), default=np.nan) * 100),
            "breaches": sum(p["breach"] for p in full),
            "expected_breaches": (1 - level) * len(full),
            "turnover": float(out["turnovers"][1:].mean() * 100) if len(out["turnovers"]) > 1 else 0.0}

import json

import numpy as np
import pandas as pd
import pytest

from pipeline.config import PROJECT_ROOT, load_config
from pipeline.interface import engine

APP = PROJECT_ROOT / "data" / "app"
H, LEVEL = 21, 0.95


def synthetic(days: int = 130, n: int = 8):
    rng = np.random.default_rng(0)
    R = rng.normal(0, 1, (days, n))
    A = rng.normal(size=(60, n))
    sigma = np.cov(A, rowvar=False) + np.diag([0.01] * 4 + [1.0] * 4)   # first four are very cheap, so caps bind
    return R, np.full(days, 0.01), sigma


def run(R, rf, sigma, strategy="min_variance", end=None, capital=1000.0, **kwargs):
    return engine.simulate(R, rf, lambda t: sigma, lambda t: engine.strategy_weights(strategy, sigma, **kwargs),
                           0, len(R) - 1 if end is None else end, H, capital, True, LEVEL)


def test_capped_weights_respect_fund_and_group_limits():
    _, _, sigma = synthetic()
    w = engine.min_variance_weights_capped(sigma, 0.20, [0, 1, 2, 3], 0.50)
    assert np.isclose(w.sum(), 1)
    assert w.max() <= 0.20 + 1e-9 and w.min() >= 0
    assert w[:4].sum() <= 0.50 + 1e-9


def test_risk_figures_add_up_and_scale():
    R, _, sigma = synthetic()
    w = engine.strategy_weights("equal_weight", sigma)
    a, b = (engine.risk_figures(w, sigma, c, H, LEVEL) for c in (1000.0, 3000.0))
    assert np.isclose(a["contribution"].sum(), 1)
    assert np.isclose(b["var"], 3 * a["var"]) and a["es"] > a["var"] > 0


def test_risk_target_holds_the_target_or_stays_fully_invested():
    _, _, sigma = synthetic()
    full = engine.annual_vol(sigma, engine.strategy_weights("min_variance", sigma))
    w = engine.strategy_weights("risk_target", sigma, target_vol=full / 2)
    assert np.isclose(engine.annual_vol(sigma, w), full / 2) and np.isclose(w.sum(), 0.5)
    assert np.isclose(engine.strategy_weights("risk_target", sigma, target_vol=full * 2).sum(), 1)


def test_weights_do_not_depend_on_later_returns():
    R, rf, sigma = synthetic()
    changed = R.copy()
    changed[2 * H + 1:] *= -3
    a, b = run(R, rf, sigma), run(changed, rf, sigma)
    assert np.allclose(a["weights"][:3], b["weights"][:3])
    assert np.allclose(a["values"][:2 * H + 1], b["values"][:2 * H + 1])


def test_cash_earns_the_bill_rate_and_partial_periods_are_not_counted():
    R, rf, sigma = synthetic(days=31)
    out = engine.simulate(R * 0, rf, lambda t: sigma, lambda t: np.full(8, 0.0625), 0, 30, H, 1000.0, True, LEVEL)
    assert np.isclose(out["values"][H], 500 + 500 * 1.0001 ** H)
    assert [p["days"] for p in out["log"]] == [21, 9] and out["log"][1]["breach"] is None
    assert len(out["values"]) == 31 and engine.band(out, LEVEL)[0].shape == (30,)


@pytest.mark.skipif(not (APP / "returns.npz").exists(), reason="run precompute first")
def test_simulation_reproduces_the_published_volatility():
    cfg = load_config()
    days = pd.read_csv(APP / "days.csv")
    z = np.load(APP / "returns.npz")
    tables = np.load(APP / "tables.npz")
    test = days[days["split"] == "test"]
    k_of = dict(zip(days["row"], range(len(days))))
    published = pd.read_csv(PROJECT_ROOT / "reports" / "test_results" / "backtest_summary.csv", index_col=0)
    for model, name in (("dcc_garch", "dcc_garch"), ("model", "tf_corr")):
        T = tables[model].astype(np.float64)
        out = engine.simulate(z["returns_pct"], z["rf_pct"], lambda t: T[k_of[t]],
                              lambda t: engine.strategy_weights("min_variance", T[k_of[t]]),
                              int(test["row"].iloc[0]), int(test["row"].iloc[-1]), cfg["horizon"],
                              1.0, True, LEVEL)
        got = engine.summary(out, z["rf_pct"], LEVEL)["ann_vol"]
        print(model, got, published.loc[name, "ann_vol_pct"])
        assert abs(got - published.loc[name, "ann_vol_pct"]) < 0.01

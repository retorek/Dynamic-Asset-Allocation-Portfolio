"""Min-variance weights for a diagonal covariance, and buy-and-hold drift in the backtest."""
import numpy as np
import pandas as pd

from pipeline.evaluation.backtest import min_variance_weights, min_variance_weights_capped, rebalance_positions, run_backtest


def test_diagonal_min_variance_is_inverse_variance():
    var = np.array([1.0, 2.0, 4.0, 0.5])
    w = min_variance_weights(np.diag(var))
    expected = (1 / var) / (1 / var).sum()
    np.testing.assert_allclose(w, expected, atol=1e-6)
    assert np.isclose(w.sum(), 1) and (w >= 0).all()


def test_backtest_drift_and_turnover():
    R = np.array([[0, 0], [10.0, 0.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0]])  # % returns
    out = run_backtest(np.array([[0.5, 0.5], [0.5, 0.5]]), R, np.array([0, 2]), horizon=2, trading_cost=0.0)
    assert np.isclose(out["daily"][0], 5.0)                     # 0.5 * 10%
    drifted = np.array([0.55, 0.5]) / 1.05
    assert np.isclose(out["turnovers"][1], np.abs(np.array([0.5, 0.5]) - drifted).sum())
    assert out["turnovers"][0] == 1.0                           # initial purchase from cash


def test_rebalance_positions_leave_full_holding_period():
    dates = pd.bdate_range("2016-01-01", periods=50)
    pos = rebalance_positions(dates, dates[0], dates[-1], 10)
    assert pos[0] == 0 and (np.diff(pos) == 10).all() and pos[-1] + 10 <= 49


def test_capped_weights_respect_limits():
    var = np.array([0.1, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0])   # fund 0 and 1 are the bond group; fund 0 is very safe
    w = min_variance_weights_capped(np.diag(var), max_weight=0.3, group_idx=[0, 1], group_max=0.35)
    assert np.isclose(w.sum(), 1) and (w >= 0).all() and w.max() <= 0.3 + 1e-6
    assert w[[0, 1]].sum() <= 0.35 + 1e-6 and w[0] > 0.25      # the safe fund is held up to the cap

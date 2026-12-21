"""Bad data stops the pipeline instead of passing through."""
import numpy as np
import pandas as pd
import pytest

from pipeline.config import load_config
from pipeline.data.download import check_download
from pipeline.data.features import build_feature_array, feature_inputs
from pipeline.evaluation.backtest import summarize


def test_empty_download_column_is_rejected():
    cols = pd.MultiIndex.from_product([["Open", "High", "Low", "Close", "Adj Close", "Volume"], ["A", "B"]])
    funds = pd.DataFrame(1.0, index=range(3), columns=cols)
    ok = pd.Series([1.0])
    check_download(funds, ok, ok, ["A", "B"])
    funds[("Volume", "B")] = np.nan
    with pytest.raises(SystemExit, match="Volume/B"):
        check_download(funds, ok, ok, ["A", "B"])


def test_zero_volume_stops_the_features():
    cfg = load_config()
    dates = pd.bdate_range("2020-01-01", periods=200)
    values = 100 * np.exp(np.random.default_rng(0).normal(0, 0.01, (200, 2)).cumsum(axis=0))
    frame = pd.DataFrame(values, index=dates, columns=["SPY", "B"])
    prices = pd.concat({"Adj Close": frame, "High": frame * 1.01, "Low": frame * 0.99, "Volume": frame * 1000}, axis=1)
    vix = pd.Series(20.0, index=dates)
    build_feature_array(feature_inputs(prices, vix, ["SPY", "B"]), cfg)
    prices.loc[dates[150], ("Volume", "B")] = 0.0
    with pytest.raises(ValueError, match="infinite"):
        build_feature_array(feature_inputs(prices, vix, ["SPY", "B"]), cfg)


def test_drawdown_counts_a_loss_on_the_first_day():
    daily = pd.Series([-5.0, 1.0, 1.0])
    out = summarize(daily, daily * 0, np.array([1.0, 0.0]), np.array([[1.0]]))
    assert np.isclose(out["max_drawdown_pct"], -5.0)

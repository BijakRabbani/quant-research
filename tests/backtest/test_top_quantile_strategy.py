import numpy as np
import pandas as pd
import pytest

from quant_research.backtest.strategy import TopQuantileStrategy


def _make_inputs(date, stocks, values, quantile_threshold=0.5):
    index = pd.MultiIndex.from_product(
        [[date], stocks], names=["date", "stock"]
    )
    signals = pd.Series(values, index=index, dtype=float, name="signal")
    universe = pd.Series(
        [stocks], index=pd.Index([date], name="date")
    )

    return TopQuantileStrategy(signals, universe, quantile_threshold)


def test_rebalance_selects_top_quantile_and_equal_weights():
    date = pd.Timestamp("2026-01-30")
    strategy = _make_inputs(
        date, ["A", "B", "C", "D"], [0.1, 0.2, 0.3, 0.4]
    )

    weights = strategy.rebalance(date)

    assert set(weights.index) == {(date, "C"), (date, "D")}
    assert np.allclose(weights.to_numpy(), [0.5, 0.5])
    assert weights.sum() == pytest.approx(1.0)


def test_rebalance_excludes_stocks_outside_universe():
    date = pd.Timestamp("2026-01-30")
    index = pd.MultiIndex.from_tuples(
        [(date, "A"), (date, "B"), (date, "X")],
        names=["date", "stock"],
    )
    signals = pd.Series(
        [0.1, 0.9, 1.0], index=index, name="signal"
    )
    universe = pd.Series(
        [["A", "B"]], index=pd.Index([date], name="date")
    )
    strategy = TopQuantileStrategy(signals, universe, 0.5)

    weights = strategy.rebalance(date)

    assert (date, "X") not in weights.index
    assert list(weights.index) == [(date, "B")]
    assert weights.iloc[0] == pytest.approx(1.0)


def test_rebalance_drops_missing_signals_before_ranking():
    date = pd.Timestamp("2026-01-30")
    strategy = _make_inputs(
        date, ["A", "B", "C"], [0.2, np.nan, 0.8]
    )

    weights = strategy.rebalance(date)

    assert (date, "B") not in weights.index
    assert list(weights.index) == [(date, "C")]
    assert weights.iloc[0] == pytest.approx(1.0)
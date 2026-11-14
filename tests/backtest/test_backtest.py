import pandas as pd
import pytest

from quant_research.backtest.backtest import run_backtest


class MockStrategy:

    def __init__(self, weights):
        self.universe = pd.Series(["AAA"])
        self.weights = weights

    def rebalance(self, date):
        return self.weights[date]


@pytest.fixture
def backtest_data():

    dates = pd.bdate_range("2026-01-01", periods=3)

    trading_dates = pd.Series(dates)
    rebalancing_dates = pd.Series([dates[1]])

    price = pd.DataFrame(
        {"AAA": [10.0, 10.0, 10.0]},
        index=dates
    )

    params = {
        "start_date": dates[0],
        "end_date": dates[-1],
        "initial_cash": 10_000,
        "buy_fee": 0.01,
        "sell_fee": 0.01,
        "slippage_cost": 0.01,
    }

    return dates, trading_dates, rebalancing_dates, price, params


def test_buy_with_sufficient_cash(backtest_data):

    dates, trading_dates, rebalancing_dates, price, params = backtest_data

    strategy = MockStrategy({
        dates[0]: pd.Series({"AAA": 0.5})
    })

    port = run_backtest(
        strategy,
        rebalancing_dates,
        trading_dates,
        price,
        params
    )

    assert port.shares.loc[dates[1], "AAA"] == 500
    assert port.cash.loc[dates[1]] == pytest.approx(4900)
    assert port.aum.loc[dates[1]] == pytest.approx(9900)
    assert port.weights.loc[dates[1], "AAA"] == pytest.approx(5000 / 9900)


def test_sell_existing_holdings(backtest_data):

    dates, trading_dates, _, price, params = backtest_data

    rebalancing_dates = pd.Series(dates[1:])

    strategy = MockStrategy({
        dates[0]: pd.Series({"AAA": 1.0}),
        dates[1]: pd.Series({"AAA": 0.0}),
    })

    port = run_backtest(
        strategy,
        rebalancing_dates,
        trading_dates,
        price,
        params
    )

    assert port.shares.loc[dates[2], "AAA"] == 0
    assert port.cash.loc[dates[2]] == pytest.approx(9608)
    assert port.aum.loc[dates[2]] == pytest.approx(9608)
    assert port.weights.loc[dates[2], "AAA"] == 0


def test_insufficient_cash(backtest_data):

    dates, trading_dates, rebalancing_dates, price, params = backtest_data

    strategy = MockStrategy({
        dates[0]: pd.Series({"AAA": 1.0})
    })

    port = run_backtest(
        strategy,
        rebalancing_dates,
        trading_dates,
        price,
        params
    )

    assert port.shares.loc[dates[1], "AAA"] == 980
    assert port.cash.loc[dates[1]] == pytest.approx(4)
    assert port.cash.loc[dates[1]] >= 0
    assert port.aum.loc[dates[1]] == pytest.approx(9804)
import pandas as pd
import numpy as np
from tqdm import tqdm
import statsmodels.api as sm


class Portfolio:

    def __init__(self, initial_cash, start_date, stocks):
        self.aum = pd.Series([initial_cash], index=[start_date], dtype=float, name='aum')
        self.cash = pd.Series([initial_cash], index=[start_date], dtype=float, name='cash')
        self.shares = pd.DataFrame(0, columns=stocks, index=[start_date], dtype=float)
        self.weights = pd.DataFrame(0, columns=stocks, index=[start_date], dtype=float)
        self.turnover = pd.Series()

    def update_all(self, date, price):
        self.cash.loc[date] = self.cash.iloc[-1]
        self.shares.loc[date] = self.shares.iloc[-1]
        self.aum.loc[date] = (self.shares.loc[date] * price).sum() + self.cash.loc[date]
        self.update_weights(date, price)

    def update_weights(self, date, price):
        self.weights.loc[date] = (self.shares.loc[date] * price) / self.aum.loc[date]

    def calculate_turnover(self, buy_value, sell_value, date):
        self.turnover.loc[date] = (buy_value + sell_value) / (2 * self.aum.loc[date])


def run_backtest(
        strategy: pd.DataFrame, 
        rebalancing_dates: pd.Series, 
        trading_dates: pd.Series, 
        price: pd.DataFrame, 
        backtest_params: dict,
        ) -> pd.Series:    
    '''
    Super simple backtest.
    Only use close price for execution and valuation.
    '''
    if backtest_params['end_date'] is None:
        backtest_params['end_date'] = trading_dates.max()
    trading_dates = trading_dates[(trading_dates >= backtest_params['start_date']) & (trading_dates <= backtest_params['end_date'])]
    rebalancing_dates = rebalancing_dates[(rebalancing_dates >= backtest_params['start_date']) & (rebalancing_dates <= backtest_params['end_date'])]
    stocks = strategy.universe.sort_values().unique()
    port = Portfolio(backtest_params['initial_cash'], trading_dates.iloc[0], stocks)
    for date in tqdm(trading_dates):
        
        curr_price = price.loc[date]

        # Update current portfolio
        port.update_all(date, curr_price)

        # Rebalancing
        if date in rebalancing_dates.values:
            
            # Get signal for previous trading date to avoid lookahead bias
            previous_date = trading_dates[trading_dates < date].iloc[-1]
            curr_target_weight = strategy.rebalance(previous_date)
            
            # Calculate target trades
            target_shares = np.floor((port.aum.loc[date] * curr_target_weight) / curr_price).dropna()
            trade_shares = target_shares.sub(port.shares.loc[previous_date], fill_value=0)
            sell_trade = trade_shares[trade_shares<0]
            buy_trade = trade_shares[trade_shares>0]

            # Execute sell
            sell_value = (
                sell_trade.abs() 
                * curr_price 
                * (1 - (backtest_params['slippage_cost'] + backtest_params['sell_fee']))
            ).sum()
            port.cash.loc[date] = port.cash.loc[previous_date] + sell_value

            # Execute buy
            buy_value = (
                buy_trade 
                * curr_price 
                * (1 + (backtest_params['slippage_cost'] + backtest_params['buy_fee']))
            ).sum()

            # Adjust buy trade if buy cost higher than available cash
            if buy_value > port.cash.loc[date]:
                buy_trade = np.floor(buy_trade * port.cash.loc[date] / buy_value)
                buy_value = (
                    buy_trade 
                    * curr_price 
                    * (1 + (backtest_params['slippage_cost'] + backtest_params['buy_fee']))
                ).sum()
            port.cash.loc[date] = port.cash.loc[date] - buy_value

            # Update shares
            port.shares.loc[date] = (
                port.shares.loc[previous_date] 
                + sell_trade.reindex(stocks).fillna(0)
                + buy_trade.reindex(stocks).fillna(0)
            )

            # Calculate turnover
            if date != rebalancing_dates.iloc[0]:
                port.calculate_turnover(buy_value, sell_value, date)

            # Update portfolio after rebalancing
            port.update_all(date, curr_price)

    return port


def evaluate_portfolio(port_value: pd.Series, risk_free_rate: float=0, turnover: pd.Series=None, benchmark_value: pd.Series=None):
    
    metrics = {}
    port_ret = port_value.pct_change().dropna()

    # Annualized return and std
    metrics['Annualized Return'] = ((port_ret + 1).prod()) ** (252 / port_ret.shape[0]) - 1
    metrics['Annualized Std'] = port_ret.std() * np.sqrt(252)

    # Sharpe ratio
    daily_rf = (1 + risk_free_rate) ** (1 / 252) - 1
    excess_return = port_ret - daily_rf
    metrics['Sharpe Ratio'] = excess_return.mean() / excess_return.std() * np.sqrt(252)

    # Max draw down
    metrics['Max Drawdown'] = (port_value / port_value.cummax() - 1).min()

    # Turnover
    if turnover is not None:
        metrics['Turnover'] = turnover.mean()

    # Beta and alpha
    if benchmark_value is not None:
        benchmark_ret = benchmark_value.loc[port_value.index].pct_change().dropna()
        y = port_ret - daily_rf
        x = benchmark_ret - daily_rf
        x = sm.add_constant(x)
        model = sm.OLS(y, x).fit()
        metrics['Alpha'] = model.params.iloc[0] * 252
        metrics['Beta'] = model.params.iloc[1]

    return pd.Series(metrics)
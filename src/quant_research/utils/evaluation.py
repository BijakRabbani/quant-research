from datetime import datetime
import pandas as pd
import numpy as np


class BacktestResults:
    '''
    '''
    def __init__(self, name, parameters, benchmark=None, description=""):
        self.name = name
        self.description = description
        self.parameters = parameters
        self.start_date = parameters['start_date']
        self.end_date = parameters['end_date']
        self.benchmark = benchmark
        self.date_created = datetime.now()
        self.portfolio_values = {}
        self.metrics = {}
        self.add_benchmark()

    def add_benchmark(self):
        if self.benchmark is not None:
            self.portfolio_values[self.benchmark.name] = self.benchmark.loc[self.start_date:self.end_date]
            self.metrics[self.benchmark.name] = evaluate_portfolio(
                                                    self.portfolio_values[self.benchmark.name], 
                                                    risk_free_rate=self.parameters.get('risk_free_rate', 0)
                                                    )

    def add_backtest(self, name, port_value):
        self.portfolio_values[name] = port_value
        self.metrics[name] = evaluate_portfolio(
            port_value, 
            risk_free_rate=self.parameters.get('risk_free_rate', 0)
            )

    def get_metric_table():
        NotImplementedError

    def get_relative_return():
        NotImplementedError

    def plot_relative_return():
        NotImplementedError


def evaluate_portfolio(port_value: pd.Series, risk_free_rate: float=0):
    
    metrics = {}
    port_ret = port_value.pct_change().dropna()
    metrics['Annualized Return'] = ((port_ret + 1).cumprod().iloc[-1]) ** (252 / port_ret.shape[0]) - 1
    metrics['Annualized Std'] = port_ret.std() * np.sqrt(252)
    metrics['Sharpe Ratio'] = (metrics['Annualized Return'] - risk_free_rate) / metrics['Annualized Std']
    metrics['Max Drawdown'] = (port_value / port_value.expanding().max() - 1).min()
    return pd.Series(metrics)
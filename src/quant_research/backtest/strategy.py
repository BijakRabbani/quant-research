import pandas as pd
import cvxpy as cp
from quant_research.pipelines.risk_model.nodes import unmelt_covariance_matrix


class TopQuantileStrategy:
    '''
    Strategy class which pick top X quantile and apply equal weight
    '''

    def __init__(self, signals, universe, quantile_threshold):
        self.signals = signals
        self.universe = universe
        self.quantile_threshold = quantile_threshold
        if not 0 < quantile_threshold < 1:
            raise ValueError("quantile_threshold must be between 0 and 1.")

    def rebalance(self, date):
        curr_uni = self.universe.loc[date]
        curr_signal = self.signals.loc[date].loc[curr_uni].dropna()
        threshold = curr_signal.quantile(self.quantile_threshold)
        selected_stocks = curr_signal[curr_signal >= threshold].index

        if selected_stocks.empty:
            return pd.Series(dtype=float, name="weight")

        target_weight = pd.Series(
            1 / len(selected_stocks),
            index=selected_stocks,
            dtype=float, name="weight"
        )
        return target_weight



class EqualWeightStrategy:
    '''
    Strategy class which gives equal weight to all stocks at the universe
    '''

    def __init__(self, universe):
        self.universe = universe

    def rebalance(self, date):
        curr_uni = self.universe.loc[date]
        selected_stocks = curr_uni.values
        target_weight = pd.Series(
            1 / len(selected_stocks),
            index=selected_stocks,
            dtype=float, name="weight"
        )
        return target_weight


class MinimumVarianceStrategy:
    '''
    Strategy class which apply minimum variance optimization
    '''
    def __init__(self, covariance_matrix, universe):
        self.cov_matrix = covariance_matrix
        self.universe = universe

    def rebalance(self, date):
        curr_uni = self.universe.loc[date]
        curr_cov_matrix = self.cov_matrix.loc[date]

        curr_cov_matrix = unmelt_covariance_matrix(curr_cov_matrix, curr_uni)
        target_weight = self.run_min_variance_optimization(curr_cov_matrix)
        
        return target_weight

    def run_min_variance_optimization(self, cov_mat_: pd.DataFrame) -> pd.DataFrame:
        '''
        Calculate minimum variance portfolio
        '''
        n = cov_mat_.shape[0]
        weights = cp.Variable(n)
        portfolio_variance = cp.quad_form(weights, cov_mat_.values)

        objective = cp.Minimize(portfolio_variance)
        constraints = [
            cp.sum(weights) == 1,
            weights >= 0,
        ]

        # Form and solve the problem
        prob = cp.Problem(objective, constraints)
        prob.solve()

        return pd.Series(weights.value, index=cov_mat_.index, name='weights')
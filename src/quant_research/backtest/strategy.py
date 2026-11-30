import pandas as pd
import numpy as np
import cvxpy as cp
from scipy.cluster.hierarchy import linkage, to_tree
from scipy.spatial.distance import squareform
from ..pipelines.risk_model.nodes import unmelt_covariance_matrix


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
    

class RiskParityStrategy:
    '''
    Strategy class for risk parity which optimize the weight so each asset has equal risk contribution.
    Ref: https://www.ssrn.com/abstract=4250812
    '''
    def __init__(self, covariance_matrix, universe):
        self.covariance_matrix = covariance_matrix
        self.universe = universe

    def rebalance(self, date):
        # Prepare covariance matrix
        curr_uni = self.universe.loc[date]
        curr_covmat = self.covariance_matrix.loc[date]
        cov_matrix = unmelt_covariance_matrix(curr_covmat, curr_uni)

        # Define objective function for risk parity, using the convex function
        n = cov_matrix.shape[0]
        x = cp.Variable(n)
        objective_function = 0.5 * cp.quad_form(x, cov_matrix.values) - cp.sum(cp.log(x)) / n
        objective = cp.Minimize(objective_function)
        constraints = [
            x >= 0,
        ]

        # Form and solve the problem
        prob = cp.Problem(objective, constraints)
        prob.solve()

        # Standardize to be equal to one
        weight = x.value / x.value.sum()
        weight = pd.Series(weight, index=cov_matrix.index, name='weights')
        return weight


class HierarchicalRiskParityStrategy:
    '''
    Portfolio optimization using hierarchical risk parity
    '''
    def __init__(self, covariance_matrix, universe):
        self.covariance_matrix = covariance_matrix
        self.universe = universe

    def rebalance(self, date):
        curr_uni = self.universe.loc[date]
        curr_covmat = self.covariance_matrix.loc[date]
        cov_matrix = unmelt_covariance_matrix(curr_covmat, curr_uni)

        # Convert covariance to correlation matrix
        std = np.sqrt(np.diag(cov_matrix))
        corr_mat = cov_matrix / np.outer(std, std)
        corr_mat = corr_mat.mask(np.eye(len(corr_mat), dtype=bool), 1)

        # Convert correlation to distance matrix
        dist_mat = np.sqrt(0.5 * (1 - corr_mat.clip(-1, 1)))

        # Only take the pairwise distance
        pairwise_dist = squareform(dist_mat)

        # Clustering and get sorted stocks based on clusters
        link = linkage(pairwise_dist, 'single')
        sorted_id = to_tree(link, rd=False).pre_order()
        sorted_stock = cov_matrix.index[sorted_id]

        # Calculate weights
        weights = pd.Series(1.0, index=sorted_stock)
        cluster_items = [sorted_stock.tolist()] 
        while len(cluster_items) > 0:

            # Divide into two clusters on the middle
            cluster_items = [
                i[j:k]
                for i in cluster_items
                for j, k in ((0, len(i) // 2), (len(i) // 2, len(i)))
                if len(i) > 1
            ]

            # For each cluster, calculate the weights 
            for i in range(0, len(cluster_items), 2):
                first_cluster = cluster_items[i]
                second_cluster = cluster_items[i + 1]

                # Form the inverse variance portfolio for this pair
                first_variance = self.calculate_cluster_var(cov_matrix, first_cluster)
                second_variance = self.calculate_cluster_var(cov_matrix, second_cluster)
                alpha = 1 - first_variance / (first_variance + second_variance)
                weights[first_cluster] *= alpha  
                weights[second_cluster] *= 1 - alpha  

        return weights.reindex(curr_uni)

    def calculate_cluster_var(self, cov_matrix, cluster_items):
        '''
        Calculate variance for a cluster. Used in HRP.
        '''
        cov_cluster = cov_matrix.loc[cluster_items, cluster_items]
        weights = pd.Series(1 / np.diag(cov_cluster), index=cluster_items)
        weights = weights / weights.sum()
        return weights.T @ cov_cluster @ weights


class MeanVarianceStrategy:
    '''
    Optimize portfolio using mean variance optimization
    '''
    def __init__(self, covariance_matrix, universe, expected_return, risk_aversion):
        self.covariance_matrix = covariance_matrix
        self.universe = universe
        self.expected_return = expected_return
        self.risk_aversion = risk_aversion

    def rebalance(self, date):
        # Prepare covariance matrix and expected return
        curr_uni = self.universe.loc[date]
        curr_covmat = self.covariance_matrix.loc[date]
        cov_matrix = unmelt_covariance_matrix(curr_covmat, curr_uni)
        exp_ret = self.expected_return.loc[date]

        # Optimize!
        weights = self.run_mean_variance_optimization(cov_matrix, exp_ret)

        return weights

    def run_mean_variance_optimization(self, cov_mat, exp_ret):
        n = cov_mat.shape[0]
        weights = cp.Variable(n)
        objective = exp_ret.values @ weights - (self.risk_aversion / 2) * cp.quad_form(weights, cov_mat.values) 

        objective = cp.Maximize(objective)
        constraints = [
            cp.sum(weights) == 1,
            weights >= 0,
        ]

        # Form and solve the problem
        prob = cp.Problem(objective, constraints)
        prob.solve()
        
        return pd.Series(weights.value, index=cov_mat.index, name='weights')
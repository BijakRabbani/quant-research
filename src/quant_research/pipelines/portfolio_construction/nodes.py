import numpy as np
import pandas as pd
from tqdm import tqdm
from ...backtest.strategy import HierarchicalRiskParityStrategy, MeanVarianceStrategy
from ..risk_model.nodes import unmelt_covariance_matrix


def select_quantile(factor, universe, date_eom, threshold):
    # Filter by universe if provided
    if not universe.empty:
        factor = factor.reindex(universe.reset_index())
    
    # Filter by end-of-month dates
    if date_eom is not None:
        factor = factor.loc[date_eom]
    
    # Drop NaN values to avoid issues with nlargest
    factor = factor.dropna()

    # Get the top k stocks for each date
    selected_mask = factor.groupby(level="date").transform(
        lambda x: x >= x.quantile(threshold)
    )
    selected = factor[selected_mask]

    # Reset the index to have a clean DataFrame
    selected = selected.reset_index()
    selected = selected[['date','stock']].set_index('date')['stock']
    return selected


def calculate_lagged_ic(factor, future_return, dates):
    ic_data = pd.DataFrame()
    for date in dates:
        curr_ic = factor.loc[date].to_frame().corrwith(future_return.loc[date], method='spearman')
        curr_ic.name = date
        ic_data = pd.concat([ic_data, curr_ic], axis=1)
    lagged_ic_data = ic_data.T.shift(1)
    return lagged_ic_data


def calculate_grinold_alpha(lagged_ic, factor, universe, risk_model, dates, window):
    alphas = pd.DataFrame()
    for date in dates:
        curr_uni = universe.loc[date]
        curr_covmat = risk_model.loc[date]
        cov_matrix = unmelt_covariance_matrix(curr_covmat, curr_uni)

        # Calculate average IC and get volatility
        lagged_ic_mean = lagged_ic.loc[:date].iloc[-window:].mean()
        curr_vol = np.sqrt(np.diag(cov_matrix))

        # Calculate z score and winsorize
        curr_factor = factor.loc[date]
        z_score = (curr_factor - curr_factor.mean()) / curr_factor.std()
        z_score = z_score.loc[curr_uni]
        z_score = z_score.clip(-3, 3)

        # Calculate alpha
        alpha = lagged_ic_mean * curr_vol * z_score
        alpha.name = date
        alpha = alpha.to_frame().stack().reset_index()
        alpha.columns = ['stock','date','alpha']

        alphas = pd.concat([alphas, alpha], axis=0)

    return alphas.set_index(['date','stock'])['alpha']


def create_hrp_strategy(covariance_matrix, universe):
    return HierarchicalRiskParityStrategy(
        covariance_matrix=covariance_matrix, 
        universe=universe,
    )


def create_mean_variance_strategy(covariance_matrix, universe, expected_return, risk_aversion):
    return MeanVarianceStrategy(
        covariance_matrix=covariance_matrix,
        universe=universe,
        expected_return=expected_return,
        risk_aversion=risk_aversion,
    )
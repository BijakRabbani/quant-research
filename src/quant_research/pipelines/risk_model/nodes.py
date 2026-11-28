import numpy as np
import pandas as pd
from pypfopt.risk_models import CovarianceShrinkage
from tqdm import tqdm
from ...utils import transpose


def fix_non_psd(covmat: pd.DataFrame) -> pd.DataFrame:
    '''
    Check and fix non positive semi-definite covariance matrix using eigenvalue adjustment
    '''
    eigenvalues, eigenvectors = np.linalg.eigh(covmat)
    if any(eigenvalues > 0):
        eigenvalues = np.maximum(eigenvalues, 1e-12)
        with np.errstate(divide='ignore', over='ignore', invalid='ignore'): # Bug in M4 https://github.com/numpy/numpy/issues/28687
            covmat_fixed = eigenvectors @ np.diag(eigenvalues) @ eigenvectors.T
        covmat_fixed = pd.DataFrame(covmat_fixed, index=covmat.index, columns=covmat.columns)
        return covmat_fixed
    else:
        return covmat


def melt_covariance_matrix(matrix: pd.DataFrame, date: str) -> pd.DataFrame:
    '''
    Reformat covariance matrix to long dataframe
    '''
    mask = np.triu(np.ones(matrix.shape), k=0).astype(bool)
    matrix = matrix.where(mask)

    matrix_melted = matrix.stack()
    matrix_melted.name = 'cov'
    matrix_melted.index.names = ['stock_1', 'stock_2']
    matrix_melted = matrix_melted.reset_index()
    matrix_melted['date'] = date
    return matrix_melted


def unmelt_covariance_matrix(cov_matrix: pd.DataFrame, uni: pd.Series) -> pd.DataFrame:
    '''
    Unmelt covariance matrix, convert to square form
    '''
    cov_matrix = cov_matrix[cov_matrix['stock_1'].isin(uni) & cov_matrix['stock_2'].isin(uni)]
    cov_matrix = cov_matrix.pivot(index='stock_1', columns='stock_2', values='cov')
    cov_matrix = cov_matrix.combine_first(cov_matrix.T)
    return cov_matrix.loc[uni,uni]


def generate_decoupled_covariance_matrix(data, universe, dates, window, variance_halflife, correlation_halflife):
    data_t = transpose(data)
    cov_mat = pd.DataFrame({
            'date': pd.Series(dtype='datetime64[ns]'),
            'stock_1': pd.Series(dtype='string'),
            'stock_2': pd.Series(dtype='string'),
            'cov': pd.Series(dtype='float64'),
        })
    for date in tqdm(dates):

        # Select subset of the data
        curr_data = data_t.loc[:date, universe.loc[date].sort_values()].iloc[-window:]
        if curr_data.shape[0] < window:
            continue
        
        # Calculate std
        curr_std = (curr_data
                        .ewm(halflife=variance_halflife)
                        .std()
                        .loc[date])

        # Calculate correlation
        curr_corr = (curr_data
                        .ewm(halflife=correlation_halflife)
                        .corr()
                        .loc[date])

        # Combine correlation and std
        curr_covmat = np.diag(curr_std) @ curr_corr @ np.diag(curr_std)
        curr_covmat.columns = curr_std.index
        curr_covmat.index = curr_std.index

        # Fix non positive definite matrix
        curr_covmat = fix_non_psd(curr_covmat)
        curr_covmat = curr_covmat * 21

        # Reformat
        curr_covmat_melted = melt_covariance_matrix(curr_covmat, date)

        cov_mat = pd.concat([cov_mat, curr_covmat_melted], ignore_index=True)

    cov_mat = cov_mat.set_index(['date'])
    return cov_mat


def shrink_covariance_matrix(cov_ori, delta):
    '''
    Deconstruct covariance matrix to correlation matrix, apply the shrinkage using constant correlation,
    then reconstruct covariance matrix
    '''
    # Get correlation matrix from covariance matrix
    std_diag = np.diag(np.sqrt(np.diag(cov_ori)))
    std_diag_inv = np.diag(1 / np.sqrt(np.diag(cov_ori)))
    corr = std_diag_inv @ cov_ori @ std_diag_inv

    # Construct constant correlation matrix as target
    N = len(corr)
    off_diag = ~np.eye(N, dtype=bool)
    C = np.full((N, N), corr[off_diag].mean())
    np.fill_diagonal(C, 1.0)

    # Shrink the correlation matrix
    corr_shrunk = delta * C + (1 - delta) * corr

    # Reconstruct the covariance matrix
    cov_shrunk = std_diag @ corr_shrunk @ std_diag

    # Make sure the matrix symmetric
    cov_shrunk = (cov_shrunk + cov_shrunk.T) / 2
    cov_shrunk.index = cov_ori.index
    cov_shrunk.columns = cov_ori.columns
    return cov_shrunk


def apply_shrinkage(data, universe, dates, window, cov_mat_ori):
    '''
    Apply constant correlation shrinkage
    '''
    data_t = transpose(data)
    cov_mat = pd.DataFrame({
            'date': pd.Series(dtype='datetime64[ns]'),
            'stock_1': pd.Series(dtype='string'),
            'stock_2': pd.Series(dtype='string'),
            'cov': pd.Series(dtype='float64'),
        })
    for date in tqdm(dates):

        # Get current subset
        curr_uni = universe.loc[date].sort_values()
        curr_covmat = unmelt_covariance_matrix(
            cov_mat_ori.loc[date],
            curr_uni
        )
        curr_data = data_t.loc[:date, universe.loc[date].sort_values()].iloc[-window:]

        # Get Ledoit Wolf shrinkage intensity
        cs = CovarianceShrinkage(curr_data, returns_data=True, frequency=1)
        cs.ledoit_wolf(shrinkage_target="constant_correlation")
        delta = cs.delta
        
        # Shrink
        cov_shrunk = shrink_covariance_matrix(curr_covmat, delta)

        # Reformat
        curr_covmat_melted = melt_covariance_matrix(cov_shrunk, date)

        cov_mat = pd.concat([cov_mat, curr_covmat_melted], ignore_index=True)

    return cov_mat.set_index(['date'])
import pandas as pd
import numpy as np
from ...utils import matrix_op


def calculate_multi_periods_features(data: pd.DataFrame, func, windows: int) -> pd.DataFrame:
    '''
    Calculate list of features for multiple periods
    '''
    result = []
    for window in windows:
        result.append(func(data, window))
    return result


def multiplication(data1: pd.DataFrame, data2: pd.DataFrame) -> pd.DataFrame:
    return data1 * data2 


@matrix_op
def moving_average(data: pd.DataFrame, window: str) -> pd.DataFrame:
    return data.rolling(window=window).mean()


@matrix_op
def momentum(data: pd.DataFrame, window: str) -> pd.DataFrame:
    return np.log(data / data.shift(window))


@matrix_op
def reversal(data: pd.DataFrame, window: str) -> pd.DataFrame:
    return -np.log(data / data.shift(window))


@matrix_op
def volatility(data: pd.DataFrame, window: str) -> pd.DataFrame:
    return data.pct_change().rolling(window=window).std()


def calculate_ma(data: pd.DataFrame, windows: list) -> pd.DataFrame:
    return calculate_multi_periods_features(data, moving_average, windows)


def calculate_momentum(data: pd.DataFrame, windows: list) -> pd.DataFrame:
    return calculate_multi_periods_features(data, momentum, windows)


def calculate_vol(data: pd.DataFrame, windows: list) -> pd.DataFrame:
    return calculate_multi_periods_features(data, volatility, windows)


def calculate_reversal(data: pd.DataFrame, windows: list) -> pd.DataFrame:
    return calculate_multi_periods_features(data, reversal, windows)


def calculate_days_since_listing(stock_listed: pd.DataFrame, listing_data: pd.Series) -> pd.DataFrame:
    '''
    Calculate days since listing for each stock
    '''
    listing_data = listing_data.set_index('stock')['listing_date']
    stock_listed['listing_date'] = pd.to_datetime(stock_listed['stock'].map(listing_data.to_dict()))
    stock_listed['days_since_listing'] = (stock_listed['date'] - stock_listed['listing_date']).dt.days
    return stock_listed.drop(columns=['listing_date']).set_index(['date', 'stock']).sort_index()

@matrix_op
def calculate_volume_shock(volume: pd.DataFrame) -> pd.DataFrame:
    '''
    Calculate spike of number of shares traded.
    Defined as an increase or decrease in monthly trading volume relative to a stock 12-month average
    '''
    monthly_average = volume.rolling(21).mean()
    yearly_average = volume.shift(21).rolling(232).mean() # Excluding current month
    return monthly_average / yearly_average
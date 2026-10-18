import pandas as pd
import numpy as np


def filter_stock_minimum(data: pd.Series, date_eom: pd.Series, minimum_threshold: float, universe: pd.Series=pd.Series()) -> pd.Series:
    '''
    Filter stocks based on the minimum threshold
    '''
    # Filter by universe if provided
    if not universe.empty:
        data = data.reindex(universe.reset_index())
    
    # Filter by end-of-month dates
    if date_eom is not None:
        data = data.loc[date_eom]

    # Drop NaN values to avoid issues with filtering
    data = data.dropna()

    # Filter stocks based on the minimum threshold
    filtered = data[data >= minimum_threshold]
    
    # Reset the index to have a clean DataFrame
    filtered = filtered.reset_index()
    return filtered[['date','stock']].set_index('date')['stock']


def filter_stock_top_k(data: pd.Series, date_eom: pd.Series, universe_threshold: float, universe: pd.Series=pd.Series()) -> pd.Series:
    '''
    Filter top k stocks based on the universe threshold
    '''
    # Filter by universe if provided
    if not universe.empty:
        data = data.reindex(universe.reset_index())
    
    # Filter by end-of-month dates
    if date_eom is not None:
        data = data.loc[date_eom]
    
    # Drop NaN values to avoid issues with nlargest
    data = data.dropna()

    # Get the top k stocks for each date
    top_k = data.groupby(level="date").nlargest(universe_threshold)

    # Reset the index to have a clean DataFrame
    top_k = top_k.reset_index(level=0, drop=True).reset_index()
    return top_k[['date','stock']].set_index('date')['stock']
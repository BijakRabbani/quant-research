import pandas as pd
import numpy as np


def filter_stock(data: pd.Series, universe_threshold: float, universe: pd.Series=pd.Series()) -> pd.Series:
    '''
    Filter top k stocks based on the universe threshold
    '''
    if not universe.empty:
        data = data.loc[universe.reset_index().values.tolist()]
    top_k = data.groupby(level="date").nlargest(universe_threshold)
    top_k = top_k.reset_index(level=0, drop=True).reset_index()
    top_k = top_k.dropna()
    return top_k[['date','stock']].set_index('date')['stock']
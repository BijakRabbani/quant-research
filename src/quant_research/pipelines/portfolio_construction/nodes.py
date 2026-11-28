import numpy as np
import pandas as pd
from tqdm import tqdm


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
        lambda x: x >= x.quantile(0.8)
    )
    selected = factor[selected_mask]

    # Reset the index to have a clean DataFrame
    selected = selected.reset_index()
    selected = selected[['date','stock']].set_index('date')['stock']
    return selected
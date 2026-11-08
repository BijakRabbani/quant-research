import pandas as pd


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



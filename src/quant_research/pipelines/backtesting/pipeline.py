from kedro.pipeline import Pipeline, Node
from ...backtest import run_backtest

def create_pipeline(**kwargs):
    return Pipeline(
        [
            Node(
                run_backtest,
                ['hrp_momentum_strategy', 'rebalancing_date', 'date_list', 'adj_close', 'params:backtest_params_prod'],
                "hrp_momentum_strategy_backtest_result",
                name="run_backtest_hrp_momentum_strategy",
            ),
        ]
    )
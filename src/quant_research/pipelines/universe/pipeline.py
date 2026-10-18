from kedro.pipeline import Pipeline, Node
from kedro.config import OmegaConfigLoader
from kedro.framework.project import settings
from .nodes import (
    filter_stock_minimum,
    filter_stock_top_k,
)


def create_pipeline(**kwargs):
    return Pipeline(
        [
            Node(
                filter_stock_minimum,
                [
                    'days_since_listing', 
                    'date_end_of_month', 
                    'params:universe_age_threshold'
                    ],
                "age_universe",
                name="filter_age",
            ),
            Node(
                filter_stock_top_k,
                [
                    'trading_value_ma_126', 
                    'date_end_of_month', 
                    'params:universe_top_liquidity_threshold',
                    'age_universe',
                    ],
                "investable_universe",
                name="filter_liquidity",
            ),
        ]
    )
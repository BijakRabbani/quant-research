from kedro.pipeline import Pipeline, Node
from .nodes import (
    select_quantile,
)


def create_pipeline(**kwargs):
    return Pipeline(
        [
            Node(
                select_quantile,
                dict(
                    factor='momentum_126', 
                    universe='investable_universe', 
                    date_eom='date_end_of_month',
                    threshold='params:factor_quantile_threshold'
                ),
                'momentum_selection',
                name="select_quantile_momentum",
            ),
        ]
    )
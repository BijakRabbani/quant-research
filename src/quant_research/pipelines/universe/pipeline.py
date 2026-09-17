from kedro.pipeline import Pipeline, Node
from kedro.config import OmegaConfigLoader
from kedro.framework.project import settings
from .nodes import (
    filter_stock,
)


def create_pipeline(**kwargs):
    return Pipeline(
        [
            Node(
                filter_stock,
                ['trading_value_ma_126','params:universe_threshold'],
                "universe",
                name="create_universe",
            ),
        ]
    )
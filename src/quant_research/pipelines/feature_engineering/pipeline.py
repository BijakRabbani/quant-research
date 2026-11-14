from kedro.pipeline import Pipeline, Node
from kedro.config import OmegaConfigLoader
from kedro.framework.project import settings
from .nodes import (
    multiplication,
    calculate_ma,
    calculate_momentum,
    calculate_vol,
    calculate_reversal,
    calculate_days_since_listing,
    calculate_volume_shock,
)


def load_parameters():
    '''
    Load parameters from the configuration files
    '''
    conf_path = str(settings.CONF_SOURCE)
    conf_loader = OmegaConfigLoader(conf_source=conf_path)
    parameters = conf_loader["parameters"]
    return parameters


def create_pipeline(**kwargs):
    parameters = load_parameters()
    return Pipeline(
        [
            Node(
                calculate_days_since_listing,
                ["stock_listed","listing_data"],
                'days_since_listing',
                name="calculate_days_since_listing",
            ),
            Node(
                multiplication,
                ['close','volume'],
                "trading_value",
                name="calculate_trading_value",
            ),
            Node(
                calculate_ma,
                ["trading_value","params:trading_value_windows"],
                [f"trading_value_ma_{window}" for window in parameters['trading_value_windows']],
                name="calculate_trading_value_ma",
            ),
            Node(
                calculate_momentum,
                ["adj_close","params:momentum_windows"],
                [f"momentum_{window}" for window in parameters['momentum_windows']],
                name="calculate_momentum",
            ),
            Node(
                calculate_vol,
                ["adj_close","params:volatility_windows"],
                [f"volatility_{window}" for window in parameters['volatility_windows']],
                name="calculate_vol",
            ),
            Node(
                calculate_reversal,
                ["adj_close","params:reversal_windows"],
                [f"reversal_{window}" for window in parameters['reversal_windows']],
                name="calculate_reversal",
            ),
            Node(
                calculate_volume_shock,
                "volume",
                'volume_shock',
                name="calculate_volume_shock",
            ),
        ]
    )
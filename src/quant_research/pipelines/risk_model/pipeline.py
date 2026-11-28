from kedro.pipeline import Pipeline, Node
from .nodes import (
    generate_decoupled_covariance_matrix,
    apply_shrinkage,
)


def create_pipeline(**kwargs):
    return Pipeline(
        [
            Node(
                generate_decoupled_covariance_matrix,
                dict(
                    data='daily_return', 
                    universe='investable_universe', 
                    dates='calculation_date', 
                    window='params:risk_model.window',
                    variance_halflife='params:risk_model.variance_halflife',
                    correlation_halflife='params:risk_model.correlation_halflife',
                ),
                'decoupled_covariance_matrix',
                name="generate_decoupled_covariance_matrix",
            ),
            Node(
                apply_shrinkage,
                dict(
                    data='daily_return', 
                    universe='investable_universe', 
                    dates='calculation_date', 
                    window='params:risk_model.window',
                    cov_mat_ori='decoupled_covariance_matrix',
                ),
                'shrinkage_covariance_matrix',
                name="apply_shrinkage",
            ),
        ]
    )
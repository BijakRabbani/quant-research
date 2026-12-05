from kedro.pipeline import Pipeline, Node
from .nodes import (
    ingest_ksei_data, 
    extract_listing_data, 
    ingest_jci_value,
    extract_trading_date,
    extract_stock_listed,
    ingest_market_data,
    clean_market_data,
    get_end_of_month_dates,
    get_first_of_month_dates,
    get_end_of_month_dates_in_sample,
    get_first_of_month_dates_in_sample,
    calculate_daily_return,
    calculate_monthly_return,
    calculate_future_month_return,
    get_calculation_dates,
    get_rebalancing_dates,
    get_sector_mapping,
)

def create_pipeline(**kwargs):
    return Pipeline(
        [
            Node(
                ingest_ksei_data,
                None,
                "ksei_raw_data",
                name="ingest_ksei_raw_data",
            ),
            Node(
                extract_listing_data,
                "ksei_raw_data",
                "listing_data",
                name="update_listing_data",
            ),
            Node(
                get_sector_mapping,
                "ksei_raw_data",
                "sector_mapping",
                name="get_sector_mapping",
            ),
            Node(
                ingest_jci_value,
                ["params:start_date", "params:interval"],
                "jci_values",
                name="ingest_jci_value",
            ),
            Node(
                extract_trading_date,
                'jci_values',
                "date_list",
                name="extract_trading_date",
            ),
            Node(
                extract_stock_listed,
                ['listing_data', 'date_list'],
                "stock_listed",
                name="extract_stock_listed",
            ),
            Node(
                ingest_market_data,
                ["stock_listed", "params:interval"],
                "raw_market_data",
                name="ingest_market_data",
            ),
            Node(
                clean_market_data,
                ["raw_market_data", "stock_listed"],
                ["close", "adj_close", "high", "low", "open", "volume"],
                name="clean_market_data",
            ),
            Node(
                get_end_of_month_dates,
                ['date_list'],
                "date_end_of_month",
                name="get_end_of_month_dates",
            ),
            Node(
                get_first_of_month_dates,
                ['date_list'],
                "date_first_of_month",
                name="get_first_of_month_dates",
            ),
            Node(
                get_calculation_dates,
                ['date_list', 'params:start_date_IS'],
                "calculation_date",
                name="get_calculation_dates",
            ),
            Node(
                get_rebalancing_dates,
                ['date_list', 'params:start_date_IS'],
                "rebalancing_date",
                name="get_rebalancing_dates",
            ),
            Node(
                get_end_of_month_dates_in_sample,
                ['date_list', 'params:start_date_IS', 'params:end_date_IS'],
                "date_end_of_month_is",
                name="get_end_of_month_dates_in_sample",
            ),
            Node(
                get_first_of_month_dates_in_sample,
                ['date_list', 'params:start_date_IS', 'params:end_date_IS'],
                "date_first_of_month_is",
                name="get_first_of_month_dates_in_sample",
            ),
            Node(
                calculate_daily_return,
                "adj_close",
                "daily_return",
                name="calculate_daily_return",
            ),
            Node(
                calculate_monthly_return,
                ["adj_close", "rebalancing_date"],
                "monthly_return",
                name="calculate_monthly_return",
            ),
            Node(
                calculate_future_month_return,
                "adj_close",
                "future_month_return",
                name="calculate_future_month_return",
            ),
        ]
    )
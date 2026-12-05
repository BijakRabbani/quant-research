#%%
import streamlit as st
from streamlit import session_state as SS
import pandas as pd
import numpy as np
from kedro.framework.startup import bootstrap_project
from kedro.framework.session import KedroSession
from kedro.utils import find_kedro_project
import datetime as dt
import plotly.graph_objects as go
import plotly.express as px
from pathlib import Path
import os
current_dir = Path.cwd()
project_root = find_kedro_project(current_dir)
os.chdir(project_root)
bootstrap_project(project_root)
from quant_research.backtest import run_backtest, evaluate_portfolio

@st.cache_data()
def load_data():
    with KedroSession.create(project_root) as session:
        context = session.load_context()
        catalog = context.catalog

        end_date_IS = context.params["end_date_IS"]
        risk_free_rate = context.params['risk_free_rate']
    
        trading_dates = catalog.load('date_list')
        calculation_date = catalog.load('calculation_date')
        price_close = catalog.load('close')
        jci_values = catalog.load('jci_values')
        sector_mapping = catalog.load('sector_mapping')

    return trading_dates, calculation_date, price_close, jci_values, sector_mapping, end_date_IS, risk_free_rate

@st.cache_data()
def load_backtest_result(strategy_name):
    with KedroSession.create(project_root) as session:
        context = session.load_context()
        catalog = context.catalog
        port = catalog.load(f"{strategy_name}_backtest_result")

    cumulative_return= pd.DataFrame()
    cumulative_return[strategy_name] = port.aum / port.aum.iloc[0] - 1
    cumulative_return['JCI'] = jci_values.loc[cumulative_return.index] / jci_values.loc[cumulative_return.index[0]] - 1

    return cumulative_return, port


def parse_period(period: str):
    dates = SS.port.aum.index
    last_date = dates[-1]

    if period in {"1M", "3M", "1Y"}:
        months = {"1M": 1, "3M": 3, "1Y": 12}[period]
        selected_dates = dates[dates >= last_date - pd.DateOffset(months=months)]
    elif period == "YTD":
        selected_dates = dates[dates >= pd.Timestamp(last_date.year, 1, 1)]
    elif period == "OOS":
        selected_dates = dates[dates > pd.Timestamp(SS.end_date_IS)]
    else:  # IS + OOS
        selected_dates = dates

    selected_dates = selected_dates.intersection(SS.jci_values.index)

    if len(selected_dates) < 2:
        return None

    return selected_dates


# def plot_cumulative_return(period):
#     returns = SS.cumulative_return
#     selected_dates = parse_period(period)
#     returns = returns.loc[selected_dates]
    
#     fig = go.Figure()

#     if returns.empty:
#         fig.add_annotation(text="No data available for this period", showarrow=False)
#         return fig

#     # Rebase strategy and benchmark to zero at the selected period's start.
#     returns = (1 + returns).div(1 + returns.iloc[0]) - 1

#     strategy_name = returns.columns[0]
#     fig.add_trace(go.Scatter(
#         x=returns.index, y=returns[strategy_name],
#         name=strategy_name, mode="lines", line=dict(width=2),
#     ))
#     fig.add_trace(go.Scatter(
#         x=returns.index, y=returns["JCI"],
#         name="JCI", mode="lines", line=dict(width=2, dash="dot"),
#     ))

#     is_end = pd.Timestamp(SS.end_date_IS)
#     if returns.index[0] <= is_end <= returns.index[-1]:
#         fig.add_vline(
#             x=is_end, line_width=2, line_dash="dash", line_color="gray",
#             annotation_text="In-sample End", annotation_position="top",
#         )

#     fig.add_hline(y=0, line_width=1, line_color="gray", line_dash="dot")
#     fig.update_layout(
#         # title=f"Cumulative Return: Strategy vs JCI ({period})",
#         yaxis_title="Cumulative Return",
#         yaxis_tickformat=".0%",
#         hovermode="x unified",
#         legend=dict(orientation="h", yanchor="bottom", y=1.02,
#                     xanchor="left", x=0),
#         height=500,
#         template="plotly_white",
#         margin=dict(l=40, r=40, t=10, b=40),
#     )
#     fig.update_xaxes(title="Date")
#     return fig
from plotly.subplots import make_subplots

def plot_cumulative_return(period):
    returns = SS.cumulative_return
    selected_dates = parse_period(period)
    returns = returns.loc[selected_dates]

    fig = make_subplots(
        rows=2, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        row_heights=[0.65, 0.35],
    )

    if returns.empty:
        fig.add_annotation(text="No data available for this period", showarrow=False)
        return fig

    # Rebase strategy and benchmark to zero at selected period's start
    returns = (1 + returns).div(1 + returns.iloc[0]) - 1

    strategy_name = returns.columns[0]

    # Calculate drawdown
    wealth = 1 + returns
    running_max = wealth.cummax()
    drawdown = wealth / running_max - 1

    # --- Row 1: Cumulative Return ---
    strategy_color = "#1f77b4"
    jci_color = "#ff7f0e"
    fig.add_trace(go.Scatter(
        x=returns.index,
        y=returns[strategy_name],
        name=strategy_name,
        mode="lines",
        line=dict(width=2, color=strategy_color)
    ), row=1, col=1)

    fig.add_trace(go.Scatter(
        x=returns.index,
        y=returns["JCI"],
        name="JCI",
        mode="lines",
        line=dict(width=2, dash="dot", color=jci_color),
    ), row=1, col=1)

    # --- Row 2: Drawdown ---
    fig.add_trace(go.Scatter(
        x=drawdown.index,
        y=drawdown[strategy_name],
        name=f"{strategy_name} Drawdown",
        mode="lines",
        fill="tozeroy",
        showlegend=False,
        line=dict(width=1.5, color=strategy_color),
    ), row=2, col=1)

    fig.add_trace(go.Scatter(
        x=drawdown.index,
        y=drawdown["JCI"],
        name="JCI Drawdown",
        mode="lines",
        fill="tozeroy",
        showlegend=False,
        line=dict(width=1.5, color=jci_color),
    ), row=2, col=1)

    # In-sample end marker
    is_end = pd.Timestamp(SS.end_date_IS)

    if returns.index[0] <= is_end <= returns.index[-1]:
        fig.add_vline(
            x=is_end,
            line_width=2,
            line_dash="dash",
            line_color="gray",
            annotation_text="In-sample End",
            annotation_position="top",
        )

    # Zero reference lines
    fig.add_hline(
        y=0, line_width=1, line_color="gray", line_dash="dot",
        row=1, col=1
    )

    fig.add_hline(
        y=0, line_width=1, line_color="gray", line_dash="dot",
        row=2, col=1
    )

    fig.update_layout(
        hovermode="x unified",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0,
        ),
        height=650,
        template="plotly_white",
        margin=dict(l=40, r=40, t=40, b=40),
    )

    fig.update_yaxes(
        title_text="Cumulative Return",
        tickformat=".0%",
        row=1, col=1,
    )

    fig.update_yaxes(
        title_text="Drawdown",
        tickformat=".0%",
        row=2, col=1,
    )

    fig.update_xaxes(title_text="Date", row=2, col=1)

    return fig

def create_period_metrics(period):
    selected_dates = parse_period(period)

    aum = SS.port.aum.loc[selected_dates]
    turnover = SS.port.turnover.loc[SS.port.turnover.index.isin(selected_dates)]
    benchmark = SS.jci_values.loc[selected_dates]

    strategy_metrics = evaluate_portfolio(
        aum,
        SS.risk_free_rate,
        turnover,
        benchmark_value=benchmark,
    )
    strategy_metrics.name = SS.strategy_name

    benchmark_metrics = evaluate_portfolio(benchmark, SS.risk_free_rate)
    benchmark_metrics.name = "JCI"

    return pd.concat([strategy_metrics, benchmark_metrics], axis=1)


def plot_drawdown(period: str) -> go.Figure:
    selected_dates = parse_period(period)
    aum = SS.port.aum.loc[selected_dates]
    drawdown = (aum / aum.cummax() - 1).fillna(0)

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=drawdown.index, y=drawdown,
        name="Drawdown", mode="lines", line=dict(width=2, color="red"),
    ))

    is_end = pd.Timestamp(SS.end_date_IS)
    if drawdown.index[0] <= is_end <= drawdown.index[-1]:
        fig.add_vline(
            x=is_end, line_width=2, line_dash="dash", line_color="gray",
            annotation_text="In-sample End", annotation_position="top",
        )

    # fig.update_layout(
    #     yaxis_title="Drawdown",
    #     yaxis_tickformat=".0%",
    #     hovermode="x unified",
    #     legend=dict(orientation="h", yanchor="bottom", y=1.02,
    #                 xanchor="left", x=0),
    #     height=500,
    #     template="plotly_white",
    #     margin=dict(l=40, r=40, t=10, b=40),
    # )
    fig.add_trace(go.Scatter(
        x=drawdown.index,
        y=drawdown * 100,
        fill="tozeroy",
        mode="lines",
        name="Drawdown"
    ))

    fig.update_layout(
        title="Portfolio Drawdown",
        yaxis_title="Drawdown (%)",
        template="plotly_white",
        hovermode="x unified",
        showlegend=False
    )
    fig.update_xaxes(title="Date")
    return fig


def calculate_target_shares(target_weights: pd.Series, prices: pd.Series, aum: float, lot_size: int = 100) -> pd.DataFrame:
    df = pd.DataFrame({
        "weight": target_weights,
        "price": prices,
    })
    df = df.loc[df["weight"] > 0]  # Filter out stocks with zero weight

    df["target_value"] = aum * df["weight"]
    df["target_shares"] = (
        np.floor(
            df["target_value"] / (df["price"] * lot_size)
        ) * lot_size
    ).dropna().astype(int)

    df["allocated_value"] = df["target_shares"] * df["price"]
    return df


def plot_sector_distribution(sector_table: pd.DataFrame) -> go.Figure:
    sector_distribution = (
        sector_table
        .groupby("sector")["weight"]
        .sum()
        .sort_values(ascending=False)
        .reset_index()
    )
    fig = px.bar(
        sector_distribution,
        x="weight",
        y="sector",
        color="sector",
        orientation="h",
        text=sector_distribution["weight"].map("{:.1%}".format),
    )

    fig.update_layout(
        xaxis_title="Portfolio Weight",
        yaxis_title=None,
        xaxis_tickformat=".0%",
        showlegend=False,
        height=350,
        template="plotly_white",
    )

    fig.update_traces(
        textposition="outside",
        cliponaxis=False,
    )
    return fig


strategy_descriptions = {
    "hrp_momentum_strategy": """
        **HRP Momentum Strategy**

        A monthly rebalanced equity strategy that combines momentum-based
        stock selection with Hierarchical Risk Parity (HRP) for portfolio
        construction. Momentum signals determine the eligible stocks, while
        HRP allocates portfolio weights based on their estimated risk and
        correlation structure.
        
        Detailed experiments, factor analysis, risk model evaluation, and
        methodological decisions are documented in the `notebooks/` directory.
        """
}


#%% Header
st.set_page_config(layout="wide")
st.write('# Quant Strategy')

# info_col, data_col = st.columns([2, 1])
# with info_col:
st.info('''
    This dashboard provides an overview of quantitative investment strategy performance and portfolio allocation. 
    It presents historical backtesting results, evaluates strategy performance against the Jakarta Composite Index (JCI), 
    and provides portfolio rebalancing recommendations based on the selected strategy.
    \n
    **Disclaimer:** Historical performance does not guarantee future results, and all investment decisions remain the sole responsibility of the investor.
    ''')

# Load data
trading_dates, calculation_date, price_close, jci_values, sector_mapping, end_date_IS, risk_free_rate = load_data()
SS.end_date_IS = end_date_IS
SS.jci_values = jci_values
SS.risk_free_rate = risk_free_rate

# Sidebar
with st.sidebar:
    st.title('Settings')

    # Data Management and run pipeline
    st.header("Data Management")
    st.caption(
        "Update market data and regenerate research outputs."
    )
    st.metric(
        "Latest Market Data",
        trading_dates.iloc[-1].date().strftime("%d %b %Y")
    )
    if st.button("Run Pipeline", type="primary", use_container_width=True):
        try:
            with st.spinner("Running pipeline..."):
                with KedroSession.create(project_path=project_root) as session:
                    session.run()

            st.cache_data.clear()
            st.success("Pipeline completed successfully!")
            st.rerun()

        except Exception as e:
            st.error(f"Pipeline failed: {e}")
    st.divider()

    # Select strategy
    st.header("Strategy")
    SS.strategy_name = st.selectbox(
        "Select Strategy",
        ["hrp_momentum_strategy"],
        index=0,
    )
    with st.expander("About this strategy"):
        st.markdown(strategy_descriptions[SS.strategy_name])

# Load strategy class
with KedroSession.create(project_root) as session:
    context = session.load_context()
    catalog = context.catalog
    SS.strategy = catalog.load(SS.strategy_name)

# Load backtest
SS.cumulative_return, SS.port = load_backtest_result(SS.strategy_name)

# Define tabs
performance_tab, rebalancing_tab = st.tabs(["Performance", "Rebalancing"])

with performance_tab:
    period = st.selectbox(
        "Select period",
        ["1M", "3M", "1Y", "YTD", "IS + OOS", "OOS"],
        index=4,
    )

    left, _, right = st.columns([3, 0.05, 1])
    with left:
        st.subheader('Cumulative Performance')
        st.plotly_chart(plot_cumulative_return(period), use_container_width=True)
        # st.plotly_chart(plot_drawdown(period), use_container_width=True)

    with right:
        st.subheader(f"Metrics: {period}")
        period_metrics = create_period_metrics(period)
        if period_metrics is None:
            st.info("Not enough data in this period to calculate metrics.")
        else:
            st.table(period_metrics)

with rebalancing_tab:
    
    signal_date = calculation_date.iloc[-1]
    price_date = trading_dates.iloc[-2]
    curr_price = price_close.loc[price_date]
    with st.container(border=True):
        reb_info_col, reb_input_col, _ = st.columns([1, 1, 2])
        with reb_info_col:
            st.write(f"Strategy: {SS.strategy_name}")
            st.write(f"Signal date: {pd.Timestamp(signal_date).date()}")
            st.write(f"Reference price date: {pd.Timestamp(price_date).date()}")

        with reb_input_col:
            aum = st.number_input(
                "Input portfolio AUM (IDR)",
                min_value=1_000_000,
                value=100_000_000,
                step=10_000_000,
                format="%d",
                width=300,
            )
            is_rebalancing = st.button("Run Rebalancing", type="primary", width=300)

    if is_rebalancing:
        st.subheader("Rebalancing Target")
        target_table = calculate_target_shares(
            target_weights=SS.strategy.rebalance(signal_date),
            prices=curr_price,
            aum=aum,
            lot_size=100,
        )
        target_table_styled = target_table.style.format({
            "weight": "{:.2%}",
            "price": "{:,.0f}",
            "target_value": "{:,.0f}",
            "target_shares": "{:,.0f}",
            "allocated_value": "{:,.0f}",
        })

        target_table_col, sector_distribution_col = st.columns([1, 1])
        with target_table_col:
            st.write(f'Current AUM: IDR {aum:,.0f}')
            st.write(f'Remaining cash after rebalancing: IDR {aum - target_table["allocated_value"].sum():,.0f}')
            st.table(target_table_styled)

        with sector_distribution_col:
            st.subheader("Sector Distribution")
            sector_table = target_table.join(sector_mapping, how='left')

            sector_fig = plot_sector_distribution(sector_table)
            st.plotly_chart(sector_fig, use_container_width=True)
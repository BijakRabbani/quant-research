# Quant Research Portfolio

This repository explores quantitative investing in the Indonesian stock market, from data preparation and factor research to risk modeling and portfolio construction. Price data is sourced from Yahoo Finance, and KSEI data is used to update the list of listed stocks.

I use Jupyter notebooks to investigate ideas, conduct experiments, and document the research process. Kedro pipelines then organize selected parts of that work into reusable, configurable steps. This keeps experimentation flexible while making the data workflow easier to reproduce and review.


## Repository layout

```text
conf/                 Kedro catalog and pipeline parameters
data/                 Data inputs and Kedro-managed data layers
notebooks/            Research notebooks and analysis
src/quant_research/   Pipeline, feature, universe, risk, and backtest code
tests/                Tests for selected components
```

Data files are not generally committed. The repository includes a listing-data input under `data/01_raw/`. Other datasets may need to be obtained or generated according to the relevant pipeline and catalog configuration. 

## Research notebooks

The notebooks are numbered to follow the current research sequence:

1. `1.data_quality_and_validation.ipynb` 
    - Inspect and validate the source data.
    - Examine outliers and evaluate data cleaning method.
2. `2.universe.ipynb`
    - Define investable universe based on listing age and liquidity.
    - Analyze the characteristics of the resulting universe.
3. `3.factor_analysis.ipynb` 
    - Compare several factors including momentum, reversal, volatility, trading value, and volume shock.
    - Inspect the factor behaviour through correlation, information coefficients, and quantile analysis
    - Conduct factor backtesting and assess each factor performance
4. `4.risk_model.ipynb`
    - Implement a risk model using exponential weighted model.
    - Investigate on decoupling parameters between variance and covariance estimates
    - Apply shrinkage based on Ledoit-Wolf method and assess the effect
5. `5.portfolio_construction.ipynb`
    - Implement and compare portfolio construction methods such as minimum variance optimization, risk parity, hierarchical risk parity, and mean variance optimization.
    - Backtest the portfolios while accounting for transaction costs.

## Portfolio Dashboard

The repository includes an interactive Streamlit dashboard for exploring portfolio performance and supporting portfolio analysis. The dashboard uses outputs from the Kedro pipeline and provides the following features:

- **Performance monitoring:** Visualize cumulative portfolio returns against the JCI benchmark, with configurable date ranges and an in-sample/out-of-sample period marker.
- **Risk analysis:** Examine historical drawdowns and compare portfolio performance across in-sample and out-of-sample periods.
- **Performance metrics:** Review key portfolio performance and risk metrics, including annualized return, volatility, Sharpe ratio, and maximum drawdown.
- **Portfolio allocation:** Inspect portfolio composition and sector distribution.
- **Rebalancing support:** Review target portfolio weights and corresponding share quantities based on the selected portfolio allocation and available AUM.

## Limitation
A major limitation of this project is potential survivorship bias. The current implementation does not account for delisting dates, and Yahoo Finance may not provide historical price data for some delisted stocks. As a result, the historical universe and backtest may omit stocks that later delisted and their subsequent returns.

## Latest results

These findings reflect the analyses and backtests documented in the notebooks. They are exploratory and subject to the data limitations described above.
- Factor selection: Among the tested factors, 126-day momentum had the strongest long-only backtest. It outperformed the JCI benchmark and the other tested factors on annualized return and Sharpe ratio, though it also had higher risk and a deeper maximum drawdown.
- Risk model: The notebook selects an EWMA covariance model with a 126-day variance half-life and a 252-day correlation half-life. It also evaluates Ledoit–Wolf shrinkage toward a constant-correlation target, with modest improvements in the risk estimates.
- Portfolio construction: In the notebook comparison, hierarchical risk parity (HRP) had the strongest risk-adjusted result among the tested portfolios. Mean-variance optimization produced a slightly higher annualized return, but with greater volatility and a deeper drawdown.
- Current pipeline implementation: The Kedro pipeline currently implemented HRP approach using the shrinkage covariance model and stocks selection based on the momentum factor.

## Run the project

Use Python 3.10 or newer. Create and activate a virtual environment, then install the project and its dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e ".[dev]"
```

Run the default Kedro pipeline with:

```bash
kedro run
```

Open the notebooks in JupyterLab with:

```bash
kedro jupyter lab
```

Pipeline inputs, outputs, and parameters are configured under `conf/base/`. Review those settings and ensure the required input data is available before running a pipeline. Local overrides belong in `conf/local/`.

## Reproducibility and scope

Kedro provides structure for expressing data dependencies and separating pipeline logic from configuration. The goal is to make the implementation inspectable and repeatable while keeping research exploration flexible. Results depend on the data and parameter choices used for a run, those assumptions should be reviewed in the notebooks and configuration alongside any reported output.

This repository is a research portfolio project, not investment advice or a live trading system. Backtesting and research results can be sensitive to data quality, survivorship and look-ahead bias, transaction costs, and other modeling assumptions.

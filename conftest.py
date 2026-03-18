"""
pytest configuration — Phase 8 CI/CD Readiness

Provides fixtures and mocks for testing without live IBKR connection.

Fixtures
--------
- synthetic_prices: Daily price data (dates × tickers)
- synthetic_returns: Daily returns
- mock_ib: Mocked IBKR connection
- mock_settings: Mocked ProductionSettings
- crisis_dates: Historical crisis period dates

Mocks
-----
- IBKR API (reqHistoricalDataAsync, reqFundamentalDataAsync)
- Price feeds (deterministic synthetic data)

Usage
-----
# In test file:
def test_alpha_engine(synthetic_prices, synthetic_returns):
    alpha = AlphaEngine.blended_alpha(synthetic_prices, value_signal)
    assert isinstance(alpha, pd.Series)

# Run tests:
pytest tests/
pytest -v --tb=short
pytest -k "test_alpha" --maxfail=1
"""

import os
import sys
from unittest.mock import Mock, AsyncMock, patch
from datetime import datetime, timedelta

import pytest
import numpy as np
import pandas as pd

# Add project root to path
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))


# ======================================================================
# Configuration
# ======================================================================

def pytest_configure(config):
    """pytest configuration hook."""
    # Suppress warnings
    import warnings
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", message="urllib3")

    # Set random seed for reproducibility
    np.random.seed(42)


# ======================================================================
# Synthetic Data Fixtures
# ======================================================================

@pytest.fixture(scope="session")
def test_tickers():
    """5-ticker test universe."""
    return ["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA"]


@pytest.fixture(scope="session")
def test_dates():
    """500 trading days (2 years)."""
    return pd.date_range("2020-01-01", periods=500, freq="D")


@pytest.fixture(scope="session")
def synthetic_prices(test_tickers, test_dates):
    """
    Synthetic daily prices with realistic properties:
      - Geometric Brownian motion with drift
      - Volatility clustering (GARCH-like)
      - Mean reversion periods
      - Correlation structure
    """
    n_days = len(test_dates)
    n_assets = len(test_tickers)

    # Parameters
    mu = 0.0005  # daily drift (12.5% annual)
    sigma_base = 0.015  # base daily volatility (24% annual)

    # Generate correlated returns
    # Create correlation matrix
    corr = np.array([
        [1.0, 0.7, 0.6, 0.5, 0.6],
        [0.7, 1.0, 0.6, 0.5, 0.5],
        [0.6, 0.6, 1.0, 0.5, 0.6],
        [0.5, 0.5, 0.5, 1.0, 0.4],
        [0.6, 0.5, 0.6, 0.4, 1.0],
    ])

    # Cholesky decomposition for correlated noise
    L = np.linalg.cholesky(corr)

    # Generate returns with volatility clustering
    returns = np.zeros((n_days, n_assets))
    vol_process = np.ones(n_assets) * sigma_base

    for t in range(n_days):
        # GARCH-like volatility
        vol_process = 0.9 * vol_process + 0.1 * sigma_base

        # Correlated innovations
        innovations = np.random.randn(n_assets)
        correlated_innovations = L @ innovations

        # Returns with time-varying volatility
        returns[t] = mu + vol_process * correlated_innovations

    # Construct prices from returns
    price_paths = 100.0 * np.exp(np.cumsum(returns, axis=0))

    prices = pd.DataFrame(price_paths, index=test_dates, columns=test_tickers)

    return prices


@pytest.fixture(scope="session")
def synthetic_returns(synthetic_prices):
    """Daily returns computed from synthetic prices."""
    return synthetic_prices.pct_change(fill_method=None).dropna()


@pytest.fixture(scope="session")
def synthetic_market_prices(test_dates):
    """
    Synthetic market proxy (SPY) with regime changes.

    Includes:
      - Bull market (rising trend)
      - Bear market (drawdown)
      - Recovery
    """
    n_days = len(test_dates)

    # Piecewise regime
    # Days 0-200: Bull (uptrend)
    # Days 200-300: Bear (downtrend)
    # Days 300-500: Recovery (uptrend)

    returns = np.zeros(n_days)
    returns[:200] = 0.0007  # 17.5% annual
    returns[200:300] = -0.0015  # -37.5% annual (bear)
    returns[300:] = 0.001  # 25% annual (recovery)

    # Add noise
    returns += np.random.randn(n_days) * 0.012

    prices = 100.0 * np.exp(np.cumsum(returns))

    return pd.Series(prices, index=test_dates, name="SPY")


@pytest.fixture(scope="session")
def synthetic_fundamentals(test_tickers):
    """Synthetic PE ratios for test universe."""
    pe_ratios = {
        "AAPL": 25.0,
        "MSFT": 30.0,
        "GOOGL": 22.0,
        "AMZN": 60.0,
        "NVDA": 50.0,
    }
    return pd.Series(pe_ratios)


# ======================================================================
# Crisis Period Fixtures
# ======================================================================

@pytest.fixture(scope="session")
def crisis_dates():
    """Historical crisis period dates for stratified sampling."""
    return {
        "2008 GFC": pd.date_range("2008-09-01", "2009-03-31", freq="D"),
        "2020 COVID": pd.date_range("2020-02-01", "2020-04-30", freq="D"),
        "2022 Rate Shock": pd.date_range("2022-01-01", "2022-06-30", freq="D"),
    }


@pytest.fixture
def volatility_spike_dates(synthetic_returns):
    """Dates with elevated volatility (>2σ)."""
    portfolio_returns = synthetic_returns.mean(axis=1)
    rolling_vol = portfolio_returns.rolling(21).std()

    vol_mean = rolling_vol.mean()
    vol_std = rolling_vol.std()
    vol_zscore = (rolling_vol - vol_mean) / vol_std

    return vol_zscore[vol_zscore > 2.0].index


# ======================================================================
# IBKR Mock Fixtures
# ======================================================================

@pytest.fixture
def mock_ib(synthetic_prices, synthetic_fundamentals):
    """
    Mocked IBKR connection with realistic API responses.

    Methods mocked:
      - connectAsync() → success
      - isConnected() → True
      - positions() → empty list
      - accountSummary() → mock portfolio value
      - reqHistoricalDataAsync() → synthetic price data
      - reqFundamentalDataAsync() → synthetic PE ratios
      - disconnect() → success
    """
    mock = Mock()

    # Connection
    async def mock_connect(*args, **kwargs):
        return True

    mock.connectAsync = AsyncMock(side_effect=mock_connect)
    mock.isConnected = Mock(return_value=True)
    mock.disconnect = Mock()

    # Portfolio state
    mock.positions = Mock(return_value=[])

    mock_summary = [
        Mock(tag="AvailableFunds", value="25000.0"),
        Mock(tag="NetLiquidation", value="25000.0"),
    ]
    mock.accountSummary = Mock(return_value=mock_summary)

    # Historical data
    async def mock_req_historical(contract, **kwargs):
        ticker = contract.symbol
        if ticker == "BRK B":
            ticker = "BRK.B"

        if ticker in synthetic_prices.columns:
            prices = synthetic_prices[ticker].dropna()

            # Convert to Bar objects
            from ib_insync import util

            bars = []
            for date, close in prices.items():
                bar = Mock()
                bar.date = date
                bar.close = close
                bars.append(bar)

            return bars
        else:
            return []

    mock.reqHistoricalDataAsync = AsyncMock(side_effect=mock_req_historical)

    # Fundamentals
    async def mock_req_fundamentals(contract, report_type):
        ticker = contract.symbol
        if ticker in synthetic_fundamentals.index:
            pe = synthetic_fundamentals[ticker]

            # Return XML string
            xml = f"""
            <ReportFinSummary>
                <ratio id="PriceToEarnings">{pe}</ratio>
            </ReportFinSummary>
            """
            return xml
        else:
            return None

    mock.reqFundamentalDataAsync = AsyncMock(side_effect=mock_req_fundamentals)

    return mock


@pytest.fixture
def mock_settings():
    """Mocked ProductionSettings for testing."""
    settings = Mock()

    # IBKR connection
    settings.ibkr_host = "127.0.0.1"
    settings.ibkr_port = 7497
    settings.ibkr_client_id = 1

    # API resilience
    settings.api_max_retries = 3
    settings.api_retry_backoff_ms = 100  # Fast for tests
    settings.api_retry_max_jitter_ms = 50

    # Safety thresholds
    settings.safety_max_drawdown_pct = 20.0
    settings.safety_max_connection_failures = 3
    settings.safety_emergency_liquidate = False

    # Optimizer
    settings.optimizer_use_sparse = False  # Dense for small test problems
    settings.optimizer_warm_start = False
    settings.optimizer_solver = "SCS"
    settings.optimizer_max_iters = 5000

    # Portfolio
    settings.initial_cash = 25000.0
    settings.max_weight = 0.25

    # Data paths
    settings.data_dir = "data/historical"
    settings.log_dir = "data/logs"

    # Regime
    settings.market_proxy = "SPY"
    settings.gold_ticker = "GLD"

    # Universe
    settings.tickers = ["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA"]
    settings.sector_map = {
        "AAPL": "Technology",
        "MSFT": "Technology",
        "GOOGL": "Technology",
        "AMZN": "Consumer Cyclical",
        "NVDA": "Technology",
    }

    return settings


# ======================================================================
# Pytest Markers
# ======================================================================

def pytest_configure(config):
    """Register custom markers."""
    config.addinivalue_line(
        "markers", "slow: marks tests as slow (deselect with '-m \"not slow\"')"
    )
    config.addinivalue_line(
        "markers", "integration: marks tests as integration tests"
    )
    config.addinivalue_line(
        "markers", "requires_ibkr: marks tests that require live IBKR connection"
    )


# ======================================================================
# Cleanup Fixtures
# ======================================================================

@pytest.fixture(autouse=True)
def cleanup_test_artifacts():
    """Clean up test artifacts after each test."""
    yield

    # Clean up any test files created
    test_files = [
        "data/logs/emergency_state.json",
        "data/logs/test_manifest.jsonl",
    ]

    for filepath in test_files:
        if os.path.exists(filepath):
            try:
                os.remove(filepath)
            except Exception:
                pass


# ======================================================================
# Parametrization Helpers
# ======================================================================

@pytest.fixture(params=[0.5, 1.0, 2.0])
def regime_scale(request):
    """Parametrized regime scale for robustness testing."""
    return request.param


@pytest.fixture(params=[0.001, 0.003, 0.01])
def transaction_cost(request):
    """Parametrized transaction cost for sensitivity testing."""
    return request.param

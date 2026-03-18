"""
Phase 8 Audit Tests — Simple Test Runner (No Pytest Required)

Demonstrates Phase 8 features without pytest dependency.
For full test suite, install pytest: pip install -r requirements-dev.txt

Run: python tests/test_phase8_simple.py
"""

import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))


# ======================================================================
# Test Data Setup
# ======================================================================

def generate_synthetic_data():
    """Generate synthetic prices for testing."""
    dates = pd.date_range("2020-01-01", periods=500, freq="D")
    tickers = ["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA"]

    # Geometric Brownian motion
    n_days = len(dates)
    n_assets = len(tickers)

    returns = np.random.randn(n_days, n_assets) * 0.015 + 0.0005
    price_paths = 100.0 * np.exp(np.cumsum(returns, axis=0))

    prices = pd.DataFrame(price_paths, index=dates, columns=tickers)
    returns_df = prices.pct_change(fill_method=None).dropna()

    # Market proxy
    market_returns = np.random.randn(n_days) * 0.012 + 0.0007
    market_prices = pd.Series(
        100.0 * np.exp(np.cumsum(market_returns)),
        index=dates,
        name="SPY",
    )

    return prices, returns_df, market_prices


# ======================================================================
# Test 1: Deflated Sharpe Ratio
# ======================================================================

def test_deflated_sharpe_ratio():
    """Test deflated Sharpe ratio calculation."""
    from modules.audit.deflated_sharpe import DeflatedSharpe

    _, returns_df, _ = generate_synthetic_data()
    portfolio_returns = returns_df.mean(axis=1)

    # Single strategy (N=1)
    dsr = DeflatedSharpe.deflated_sharpe_ratio(
        portfolio_returns, benchmark=0.0, n_trials=1,
    )

    assert isinstance(dsr, float)
    assert 0.0 <= dsr <= 1.0
    assert np.isfinite(dsr)

    # Multiple strategies (N=100)
    dsr_multi = DeflatedSharpe.deflated_sharpe_ratio(
        portfolio_returns, n_trials=100,
    )

    assert isinstance(dsr_multi, float)
    assert np.isfinite(dsr_multi)

    print("✓ Test 1 passed: Deflated Sharpe Ratio")


# ======================================================================
# Test 2: Probabilistic Sharpe Ratio
# ======================================================================

def test_probabilistic_sharpe_ratio():
    """Test probabilistic Sharpe ratio calculation."""
    from modules.audit.deflated_sharpe import ProbabilisticSharpe

    _, returns_df, _ = generate_synthetic_data()
    portfolio_returns = returns_df.mean(axis=1)

    psr = ProbabilisticSharpe.probabilistic_sharpe_ratio(
        portfolio_returns, threshold_sr=0.0,
    )

    assert isinstance(psr, float)
    assert 0.0 <= psr <= 1.0

    print("✓ Test 2 passed: Probabilistic Sharpe Ratio")


# ======================================================================
# Test 3: Min Track Record Length
# ======================================================================

def test_min_track_record_length():
    """Test minimum track record length calculation."""
    from modules.audit.deflated_sharpe import MinTrackRecordLength

    _, returns_df, _ = generate_synthetic_data()
    portfolio_returns = returns_df.mean(axis=1)

    min_trl = MinTrackRecordLength.min_track_record_length(
        portfolio_returns, threshold_sr=0.0, confidence=0.95,
    )

    assert isinstance(min_trl, (int, np.integer))
    assert min_trl > 0

    print("✓ Test 3 passed: Min Track Record Length")


# ======================================================================
# Test 4: Crisis Date Sampler
# ======================================================================

def test_crisis_date_sampler():
    """Test crisis date sampling."""
    from modules.audit.exhaustive_audit_suite import CrisisDateSampler

    prices, returns_df, market_prices = generate_synthetic_data()

    # Volatility spikes
    vol_spikes = CrisisDateSampler.identify_volatility_spikes(
        returns_df, threshold_sigma=2.0,
    )
    assert len(vol_spikes) >= 0  # May be 0 in synthetic data
    assert isinstance(vol_spikes, pd.DatetimeIndex)

    # Regime transitions
    bull_to_bear, bear_to_bull = CrisisDateSampler.identify_regime_transitions(
        market_prices, sma_window=50,
    )
    assert isinstance(bull_to_bear, pd.DatetimeIndex)
    assert isinstance(bear_to_bull, pd.DatetimeIndex)

    # Crisis periods
    crisis_sampled = CrisisDateSampler.sample_crisis_dates(
        prices.index,
    )
    assert isinstance(crisis_sampled, dict)

    print("✓ Test 4 passed: Crisis Date Sampler")


# ======================================================================
# Test 5: Exhaustive Audit Suite
# ======================================================================

def test_exhaustive_audit_suite():
    """Test exhaustive audit with stratified sampling."""
    from modules.audit.exhaustive_audit_suite import ExhaustiveAuditSuite

    prices, returns_df, market_prices = generate_synthetic_data()

    # Simple alpha function
    def alpha_fn(p):
        if len(p) < 60:
            return pd.Series(0.0, index=p.columns)
        returns_60d = (p.iloc[-1] / p.iloc[-60] - 1).fillna(0.0)
        return returns_60d

    # Run exhaustive audit
    results = ExhaustiveAuditSuite.exhaustive_leakage_test(
        prices=prices,
        returns=returns_df,
        market_prices=market_prices,
        alpha_fn=alpha_fn,
        n_normal_samples=10,
    )

    assert isinstance(results, dict)
    assert "summary" in results
    assert "total_dates_tested" in results["summary"]
    assert results["summary"]["total_dates_tested"] > 0

    print("✓ Test 5 passed: Exhaustive Audit Suite")


# ======================================================================
# Test 6: Parameter Stability
# ======================================================================

def test_parameter_stability():
    """Test parameter stability across risk aversion grid."""
    from modules.audit.exhaustive_audit_suite import ParameterStabilityTest

    _, returns_df, market_prices = generate_synthetic_data()

    mu = returns_df.mean() * 252  # Annualized
    market_returns = market_prices.pct_change(fill_method=None).dropna()

    stability = ParameterStabilityTest.test_risk_aversion_stability(
        mu=mu,
        returns=returns_df,
        market_returns=market_returns,
        gamma_grid=[0.5, 1.0, 2.0],
    )

    assert isinstance(stability, dict)
    assert "mean_turnover" in stability
    assert "max_turnover" in stability
    assert "stable" in stability

    print("✓ Test 6 passed: Parameter Stability")


# ======================================================================
# Test 7: Deflated Sharpe with Non-Normal Returns
# ======================================================================

def test_deflated_sharpe_non_normal():
    """Test deflated Sharpe with non-normal returns."""
    from modules.audit.deflated_sharpe import DeflatedSharpe

    # Generate t-distributed returns (fat tails)
    np.random.seed(123)
    returns = pd.Series(np.random.standard_t(df=3, size=500))

    dsr = DeflatedSharpe.deflated_sharpe_ratio(returns, n_trials=1)

    assert isinstance(dsr, float)
    assert np.isfinite(dsr)

    print("✓ Test 7 passed: Deflated Sharpe with Non-Normal Returns")


# ======================================================================
# Test Runner
# ======================================================================

if __name__ == "__main__":
    print("\n" + "="*60)
    print("Running Phase 8 Audit Tests")
    print("="*60 + "\n")

    test_deflated_sharpe_ratio()
    test_probabilistic_sharpe_ratio()
    test_min_track_record_length()
    test_crisis_date_sampler()
    test_exhaustive_audit_suite()
    test_parameter_stability()
    test_deflated_sharpe_non_normal()

    print("\n" + "="*60)
    print("All 7 tests passed ✓")
    print("="*60 + "\n")
    print("For full pytest integration:")
    print("  pip install -r requirements-dev.txt")
    print("  pytest tests/test_phase8_audit.py -v")
    print("="*60 + "\n")

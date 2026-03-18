"""
Test that _optimize_phase3 works as an instance method
"""

import sys
import os
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from modules.orchestrator.strategy_orchestrator import StrategyOrchestrator

def test_optimize_phase3_instance_method():
    """Verify _optimize_phase3 can be called as instance method"""

    # Create mock IB connection (None is fine for this test)
    orchestrator = StrategyOrchestrator(ib=None)

    # Create synthetic inputs
    tickers = ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'TSLA']
    n = len(tickers)

    # Expected returns
    mu = pd.Series(np.random.randn(n) * 0.001, index=tickers)

    # Returns matrix (100 days x 5 tickers)
    dates = pd.date_range('2024-01-01', periods=100, freq='D')
    returns = pd.DataFrame(
        np.random.randn(100, n) * 0.02,
        index=dates,
        columns=tickers
    )

    # Market returns
    market_returns = pd.Series(
        np.random.randn(100) * 0.015,
        index=dates
    )

    # Covariance matrix
    Sigma = np.cov(returns.T) + np.eye(n) * 0.0001

    # Regime scale
    regime_scale = 1.0

    # Call the method (should not raise "missing self" error)
    try:
        weights = orchestrator._optimize_phase3(
            mu=mu,
            returns=returns,
            market_returns=market_returns,
            regime_scale=regime_scale,
            Sigma=Sigma,
        )

        # Basic validation
        assert isinstance(weights, pd.Series), "Weights should be a Series"
        assert len(weights) == n, f"Expected {n} weights, got {len(weights)}"
        # Note: weights might be scaled by regime_scale, so don't enforce sum=1.0
        assert weights.sum() > 0, f"Weights should be positive, got {weights.sum()}"

        print(f"✓ Test passed: _optimize_phase3 works as instance method")
        print(f"  Weights sum: {weights.sum():.6f} (may be scaled by regime)")
        print(f"  Max weight: {weights.max():.4f}")
        print(f"  Min weight: {weights.min():.4f}")
        print("\n✓ No 'missing self' error - method signature fix successful!")

    except TypeError as e:
        if "self" in str(e):
            print(f"✗ FAILED: Still has 'self' issue: {e}")
            raise
        else:
            print(f"✗ FAILED: Different error: {e}")
            raise

if __name__ == "__main__":
    test_optimize_phase3_instance_method()

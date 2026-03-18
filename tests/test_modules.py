import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from modules.regime.regime_engine import RegimeEngine
from modules.alpha.alpha_engine import AlphaEngine
from modules.risk.risk_engine import RiskEngine
from modules.execution.trade_manager import TradeManager
from modules.macro.macro_overlay import MacroOverlay
from modules.risk.drawdown import drawdown_scale
from config.settings import Settings

# Helper functions instead of pytest fixtures
def sample_prices():
    dates = pd.date_range('2020-01-01', '2026-01-30', freq='B')
    return pd.DataFrame({
        'AAPL': np.random.normal(150, 10, len(dates)),
        'MSFT': np.random.normal(200, 15, len(dates))
    }, index=dates)

def sample_returns(prices):
    return prices.pct_change().dropna()

def sample_value_signal():
    return pd.Series({'AAPL': 0.6, 'MSFT': 0.4})

# Unit test for RegimeEngine
def test_regime_exposure():
    engine = RegimeEngine()
    prices = sample_prices()
    scale = engine.exposure(prices['AAPL'])
    assert Settings.MACRO_EXPOSURE_MIN <= scale <= Settings.MACRO_EXPOSURE_MAX, "Exposure out of bounds"
    print(f"✓ Regime exposure test passed: {scale:.3f}")

# Unit test for AlphaEngine
def test_blended_alpha():
    prices = sample_prices()
    value_signal = sample_value_signal()
    alpha = AlphaEngine.blended_alpha(prices, value_signal)
    assert isinstance(alpha, pd.Series)
    assert len(alpha) == 2
    assert all(-1 <= v <= 1 for v in alpha.values)
    print(f"✓ Blended alpha test passed")

# Integration test: Macro → Alpha → Optimizer → Guidance
def test_full_flow():
    prices = sample_prices()
    returns = sample_returns(prices)
    value_signal = sample_value_signal()
    
    engine = RegimeEngine()
    scale = engine.exposure(prices['AAPL'])

    alpha = AlphaEngine.blended_alpha(prices, value_signal)
    weights = RiskEngine.optimize(alpha, returns, scale, Settings.MAX_WEIGHT)
    assert isinstance(weights, pd.Series)
    assert np.isclose(weights.sum(), 1.0, atol=0.05)
    print(f"✓ Full flow test passed - weights sum: {weights.sum():.3f}")

# Unit test for drawdown_scale
def test_drawdown_scale():
    prices = pd.Series([100, 90, 80, 70, 60])  # Deep drawdown
    scale = drawdown_scale(prices)
    assert scale == 0.3, "Deep drawdown not detected"
    print(f"✓ Drawdown scale test passed: {scale}")

def run_all_tests():
    print("Running integration tests...")
    test_regime_exposure()
    test_blended_alpha()
    test_full_flow()
    test_drawdown_scale()
    print("All tests completed!")

if __name__ == "__main__":
    run_all_tests()
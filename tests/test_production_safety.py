"""
Test suite for Phase 7 Production Safety & Resilience.

Tests:
  1. ProductionSettings validation
  2. GlobalSafetySwitch state transitions
  3. Retry logic with exponential backoff
  4. ProductionOptimizer sparse matrix handling

Run: python tests/test_production_safety.py
"""

import os
import sys
import tempfile
import asyncio
from unittest.mock import Mock, AsyncMock, patch

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))


# ======================================================================
# Test 1: ProductionSettings Validation
# ======================================================================

def test_production_settings_validation():
    """Verify Pydantic settings validate correctly (or fall back to legacy)."""
    from config.production_settings import ProductionSettings, PYDANTIC_AVAILABLE

    if not PYDANTIC_AVAILABLE:
        print("⊘ Test 1 skipped: pydantic-settings not installed (using legacy Settings)")
        return

    # Test default settings
    settings = ProductionSettings()
    assert settings.ibkr_host == "127.0.0.1"
    assert settings.ibkr_port == 7497
    assert settings.api_max_retries == 3
    assert settings.safety_max_drawdown_pct == 20.0
    assert len(settings.tickers) == 68
    assert settings.optimizer_use_sparse is True
    assert settings.optimizer_warm_start is True

    # Test port validation warning
    with patch('logging.warning') as mock_warn:
        settings_live = ProductionSettings(ibkr_port=7496)
        assert settings_live.ibkr_port == 7496
        # Should have warned about live port
        assert any("7496" in str(call) for call in mock_warn.call_args_list)

    # Test solver validation
    try:
        ProductionSettings(optimizer_solver="INVALID_SOLVER")
        assert False, "Should have raised ValueError"
    except ValueError as e:
        assert "optimizer_solver" in str(e).lower()

    # Test ticker uniqueness
    try:
        ProductionSettings(tickers=["AAPL", "AAPL", "MSFT"])
        assert False, "Should have raised ValueError for duplicate tickers"
    except ValueError as e:
        assert "duplicate" in str(e).lower()

    print("✓ Test 1 passed: ProductionSettings validation")


# ======================================================================
# Test 2: GlobalSafetySwitch State Transitions
# ======================================================================

def test_global_safety_switch_states():
    """Verify safety switch state transitions."""
    from modules.safety.global_safety_switch import GlobalSafetySwitch, SafetyState

    # Create mock settings object
    settings = Mock()
    settings.safety_max_drawdown_pct = 20.0
    settings.safety_max_connection_failures = 3
    settings.safety_emergency_liquidate = False
    settings.log_dir = "data/logs"

    # Mock IBKR connection
    mock_ib = Mock()
    mock_ib.isConnected.return_value = True

    switch = GlobalSafetySwitch(mock_ib, settings)

    # Initial state should be OPERATIONAL
    assert switch.state == SafetyState.OPERATIONAL
    assert switch.is_operational()

    # Test drawdown monitoring (below threshold)
    switch.update_drawdown(current_value=22000, peak_value=25000)
    assert switch.current_drawdown_pct == 12.0  # (25000 - 22000) / 25000 * 100
    assert switch.state == SafetyState.OPERATIONAL

    # Approach threshold (80% of 20% = 16%)
    switch.update_drawdown(current_value=21000, peak_value=25000)
    assert switch.current_drawdown_pct == 16.0
    assert switch.state == SafetyState.DEGRADED

    # Connection failures (below threshold)
    switch.record_connection_failure()
    assert switch.connection_failure_count == 1
    assert switch.state == SafetyState.DEGRADED

    # Reset connection failures
    switch.reset_connection_failures()
    assert switch.connection_failure_count == 0
    # Should return to OPERATIONAL since drawdown is resolved
    switch.update_drawdown(current_value=24000, peak_value=25000)
    assert switch.state == SafetyState.OPERATIONAL

    print("✓ Test 2 passed: GlobalSafetySwitch state transitions")


# ======================================================================
# Test 3: Retry Logic with Exponential Backoff
# ======================================================================

def test_retry_logic():
    """Verify retry logic with exponential backoff."""
    from modules.utils.retry_logic import retry_with_backoff

    # Mock async function that fails twice then succeeds
    call_count = {"count": 0}

    @retry_with_backoff(max_retries=3, base_delay_ms=100, max_jitter_ms=50)
    async def flaky_function():
        call_count["count"] += 1
        if call_count["count"] < 3:
            raise ConnectionError(f"Attempt {call_count['count']} failed")
        return "success"

    # Run async test
    async def run_test():
        result = await flaky_function()
        assert result == "success"
        assert call_count["count"] == 3  # Failed twice, succeeded on 3rd

    asyncio.run(run_test())

    # Test max retries exceeded
    call_count["count"] = 0

    @retry_with_backoff(max_retries=2, base_delay_ms=100)
    async def always_fails():
        call_count["count"] += 1
        raise ConnectionError("Always fails")

    async def run_fail_test():
        try:
            await always_fails()
            assert False, "Should have raised ConnectionError"
        except ConnectionError:
            assert call_count["count"] == 3  # Initial + 2 retries

    asyncio.run(run_fail_test())

    print("✓ Test 3 passed: Retry logic with exponential backoff")


# ======================================================================
# Test 4: ProductionOptimizer Sparse Matrix Handling
# ======================================================================

def test_production_optimizer_sparse():
    """Verify ProductionOptimizer handles sparse matrices correctly."""
    from modules.risk.production_optimizer import ProductionOptimizer

    n_assets = 50
    dates = pd.date_range('2020-01-01', periods=200, freq='D')
    tickers = [f"TICK{i}" for i in range(n_assets)]

    # Synthetic returns
    returns = pd.DataFrame(
        np.random.randn(200, n_assets) * 0.01,
        index=dates,
        columns=tickers,
    )

    market_returns = pd.Series(
        np.random.randn(200) * 0.01,
        index=dates,
    )

    mu = pd.Series(np.random.randn(n_assets) * 0.001, index=tickers)

    # Test sparse covariance estimation
    # Note: For N < 200, sparse mode may still return dense matrix
    Sigma_sparse = ProductionOptimizer._estimate_covariance_sparse(
        returns, use_sparse=True, sparsity_threshold=0.1,
    )

    import scipy.sparse as sp
    # Sparse mode should at least return the right shape
    if sp.issparse(Sigma_sparse):
        assert Sigma_sparse.shape == (n_assets, n_assets)
    else:
        # Returned dense for small N
        assert isinstance(Sigma_sparse, np.ndarray)
        assert Sigma_sparse.shape == (n_assets, n_assets)

    # Test warm start preparation
    prev_weights = pd.Series(1.0 / n_assets, index=tickers)
    warm_start = ProductionOptimizer._prepare_warm_start(
        prev_weights, pd.Index(tickers),
    )
    assert warm_start is not None
    assert len(warm_start) == n_assets
    assert np.allclose(warm_start.sum(), 1.0)

    # Test solver configuration
    config_small = ProductionOptimizer._configure_solver(50)
    assert config_small["max_iters"] == 5000

    config_large = ProductionOptimizer._configure_solver(600)
    assert config_large["max_iters"] == 20000

    # Test solve timeout check
    assert ProductionOptimizer.check_solve_timeout(250.0, 50, max_time_per_asset_ms=5.0)
    assert not ProductionOptimizer.check_solve_timeout(500.0, 50, max_time_per_asset_ms=5.0)

    print("✓ Test 4 passed: ProductionOptimizer sparse matrix handling")


# ======================================================================
# Test 5: Safety Switch Drawdown Breach
# ======================================================================

def test_safety_switch_drawdown_breach():
    """Verify safety switch triggers on drawdown breach."""
    from modules.safety.global_safety_switch import GlobalSafetySwitch, SafetyState

    settings = Mock()
    settings.safety_max_drawdown_pct = 20.0
    settings.safety_emergency_liquidate = False
    settings.log_dir = "data/logs"

    mock_ib = Mock()
    mock_ib.isConnected.return_value = True

    switch = GlobalSafetySwitch(mock_ib, settings)

    # Patch sys.exit to prevent test from exiting
    with patch('sys.exit') as mock_exit:
        # Trigger drawdown breach (will call emergency_halt → sys.exit)
        switch.update_drawdown(current_value=19000, peak_value=25000)
        assert switch.current_drawdown_pct == 24.0  # Exceeds 20% threshold
        assert switch.state == SafetyState.HALTED  # Transitioned to HALTED

        # Verify sys.exit was called with code 2
        mock_exit.assert_called_once_with(2)

    # Verify events were logged (both DRAWDOWN_BREACH and MANUAL_HALT)
    assert len(switch.events) >= 2
    event_types = [e.event_type for e in switch.events]
    assert "DRAWDOWN_BREACH" in event_types
    assert "MANUAL_HALT" in event_types

    print("✓ Test 5 passed: Safety switch drawdown breach")


# ======================================================================
# Test 6: Safety Switch Connection Failures
# ======================================================================

def test_safety_switch_connection_failures():
    """Verify safety switch triggers on connection failures."""
    from modules.safety.global_safety_switch import GlobalSafetySwitch, SafetyState

    settings = Mock()
    settings.safety_max_connection_failures = 3
    settings.safety_emergency_liquidate = False
    settings.log_dir = "data/logs"

    mock_ib = Mock()
    mock_ib.isConnected.return_value = True

    switch = GlobalSafetySwitch(mock_ib, settings)

    # Record first failure
    switch.record_connection_failure()
    assert switch.connection_failure_count == 1
    # State may still be OPERATIONAL if < 80% of threshold

    # Record second failure (2/3 = 67%, still below 80% threshold)
    switch.record_connection_failure()
    assert switch.connection_failure_count == 2

    # Patch sys.exit for breach
    with patch('sys.exit') as mock_exit:
        # Breach threshold (will trigger emergency halt)
        switch.record_connection_failure()
        assert switch.connection_failure_count == 3
        assert switch.state == SafetyState.HALTED

        # Verify sys.exit was called
        mock_exit.assert_called_once_with(2)

    # Verify events logged
    event_types = [e.event_type for e in switch.events]
    assert "CONNECTION_FAILURE" in event_types

    print("✓ Test 6 passed: Safety switch connection failures")


# ======================================================================
# Test Runner
# ======================================================================

if __name__ == "__main__":
    print("\n" + "="*60)
    print("Running Production Safety Tests (Phase 7)")
    print("="*60 + "\n")

    test_production_settings_validation()
    test_global_safety_switch_states()
    test_retry_logic()
    test_production_optimizer_sparse()
    test_safety_switch_drawdown_breach()
    test_safety_switch_connection_failures()

    print("\n" + "="*60)
    print("All 6 tests passed ✓")
    print("="*60 + "\n")

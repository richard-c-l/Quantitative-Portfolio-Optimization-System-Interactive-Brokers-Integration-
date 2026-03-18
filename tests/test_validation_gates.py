"""
Validation Gates Unit Tests — Phase 8+ Remediation

Tests for data integrity validation gates that prevent downstream failures:
  - Zero variance detection in price data
  - Covariance matrix validation (PSD, non-zero diagonal)
  - Expected returns (μ) vector collapse detection

All tests use plain assert statements (no pytest required).
Tests should raise DataIntegrityError when validation fails.
"""

import sys
import os
import numpy as np
import pandas as pd

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from modules.utils.exceptions import DataIntegrityError
from modules.utils.data_fetch import IBDataFetcher
from modules.risk.factor_risk import StableRiskEngine
from modules.alpha.returns_model import AdvancedReturnsModel


# ======================================================================
# Test 1: Zero Variance Detection
# ======================================================================

def test_zero_variance_detection():
    """Verify zero variance in prices raises DataIntegrityError"""
    # Create synthetic data with one constant-price asset
    dates = pd.date_range('2020-01-01', periods=300, freq='D')
    prices = pd.DataFrame({
        'AAPL': [100.0] * 300,  # Constant price → zero variance
        'MSFT': np.random.randn(300).cumsum() + 100,  # Normal
    }, index=dates)

    try:
        IBDataFetcher.validate_returns(prices)
        assert False, "Expected DataIntegrityError but validation passed"
    except DataIntegrityError as e:
        assert "Zero variance" in str(e), f"Wrong error message: {e}"
        print("✓ Test 1 passed: Zero variance detection works")


# ======================================================================
# Test 2: Insufficient Data Detection
# ======================================================================

def test_insufficient_data():
    """Verify insufficient observations raises DataIntegrityError"""
    # Create data with only 50 observations (< 252 required)
    dates = pd.date_range('2020-01-01', periods=50, freq='D')
    prices = pd.DataFrame({
        'AAPL': np.random.randn(50).cumsum() + 100,
        'MSFT': np.random.randn(50).cumsum() + 200,
    }, index=dates)

    try:
        IBDataFetcher.validate_returns(prices, min_observations=252)
        assert False, "Expected DataIntegrityError but validation passed"
    except DataIntegrityError as e:
        assert "Insufficient data" in str(e), f"Wrong error message: {e}"
        print("✓ Test 2 passed: Insufficient data detection works")


# ======================================================================
# Test 3: Covariance Validation (Singular Matrix)
# ======================================================================

def test_covariance_validation_singular():
    """Verify singular covariance matrix raises DataIntegrityError"""
    # Create singular matrix (all zeros)
    n = 10
    Sigma = np.zeros((n, n))
    tickers = [f'TICK{i}' for i in range(n)]

    try:
        StableRiskEngine.validate_covariance(Sigma, tickers, context="Test")
        assert False, "Expected DataIntegrityError but validation passed"
    except DataIntegrityError as e:
        assert "Zero diagonal" in str(e), f"Wrong error message: {e}"
        print("✓ Test 3 passed: Singular covariance detection works")


# ======================================================================
# Test 4: Covariance Validation (Non-PSD)
# ======================================================================

def test_covariance_validation_non_psd():
    """Verify non-PSD covariance matrix raises DataIntegrityError"""
    # Create non-PSD matrix (negative eigenvalue)
    n = 5
    Sigma = np.array([
        [ 1.0, -0.9, -0.9, -0.9, -0.9],
        [-0.9,  1.0, -0.9, -0.9, -0.9],
        [-0.9, -0.9,  1.0, -0.9, -0.9],
        [-0.9, -0.9, -0.9,  1.0, -0.9],
        [-0.9, -0.9, -0.9, -0.9,  1.0],
    ])
    tickers = [f'TICK{i}' for i in range(n)]

    try:
        StableRiskEngine.validate_covariance(Sigma, tickers, context="Test")
        assert False, "Expected DataIntegrityError but validation passed"
    except DataIntegrityError as e:
        assert "not PSD" in str(e), f"Wrong error message: {e}"
        print("✓ Test 4 passed: Non-PSD covariance detection works")


# ======================================================================
# Test 5: Covariance Validation (Non-Symmetric)
# ======================================================================

def test_covariance_validation_asymmetric():
    """Verify non-symmetric matrix raises DataIntegrityError"""
    n = 5
    Sigma = np.random.randn(n, n)
    Sigma = Sigma @ Sigma.T  # Make PSD
    Sigma[0, 1] += 0.1  # Break symmetry
    tickers = [f'TICK{i}' for i in range(n)]

    try:
        StableRiskEngine.validate_covariance(Sigma, tickers, context="Test")
        assert False, "Expected DataIntegrityError but validation passed"
    except DataIntegrityError as e:
        assert "not symmetric" in str(e), f"Wrong error message: {e}"
        print("✓ Test 5 passed: Asymmetric covariance detection works")


# ======================================================================
# Test 6: μ Vector Collapse Detection
# ======================================================================

def test_mu_collapse_detection():
    """Verify μ vector collapse raises DataIntegrityError"""
    # Create near-zero μ vector (< 5% non-zero)
    tickers = ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'TSLA']
    mu = pd.Series([1e-10, 1e-11, 1e-12, 0.0, 0.0], index=tickers)

    try:
        AdvancedReturnsModel._validate_mu(mu, context="Test")
        assert False, "Expected DataIntegrityError but validation passed"
    except DataIntegrityError as e:
        assert "collapsed" in str(e).lower(), f"Wrong error message: {e}"
        print("✓ Test 6 passed: μ collapse detection works")


# ======================================================================
# Test 7: Valid Data Passes Validation
# ======================================================================

def test_valid_data_passes():
    """Verify valid data passes all validation gates"""
    # Create valid price data
    dates = pd.date_range('2020-01-01', periods=300, freq='D')
    np.random.seed(42)
    prices = pd.DataFrame({
        'AAPL': np.random.randn(300).cumsum() + 100,
        'MSFT': np.random.randn(300).cumsum() + 200,
        'GOOGL': np.random.randn(300).cumsum() + 150,
    }, index=dates)

    # Should not raise
    IBDataFetcher.validate_returns(prices)

    # Create valid covariance
    n = 5
    A = np.random.randn(n, n)
    Sigma = A @ A.T + np.eye(n) * 0.01  # PSD + floor
    tickers = [f'TICK{i}' for i in range(n)]

    # Should not raise
    StableRiskEngine.validate_covariance(Sigma, tickers, context="Test")

    # Create valid μ vector
    mu = pd.Series(np.random.randn(10) * 0.001, index=[f'T{i}' for i in range(10)])

    # Should not raise
    AdvancedReturnsModel._validate_mu(mu, context="Test")

    print("✓ Test 7 passed: Valid data passes all checks")


# ======================================================================
# Test 8: Covariance Shape Mismatch
# ======================================================================

def test_covariance_shape_mismatch():
    """Verify shape mismatch raises DataIntegrityError"""
    Sigma = np.eye(5)
    tickers = [f'TICK{i}' for i in range(10)]  # Wrong size

    try:
        StableRiskEngine.validate_covariance(Sigma, tickers, context="Test")
        assert False, "Expected DataIntegrityError but validation passed"
    except DataIntegrityError as e:
        assert "shape mismatch" in str(e).lower(), f"Wrong error message: {e}"
        print("✓ Test 8 passed: Shape mismatch detection works")


# ======================================================================
# Run All Tests
# ======================================================================

def run_all_tests():
    """Execute all validation gate tests"""
    tests = [
        ("Zero Variance Detection", test_zero_variance_detection),
        ("Insufficient Data Detection", test_insufficient_data),
        ("Covariance Singular Matrix", test_covariance_validation_singular),
        ("Covariance Non-PSD", test_covariance_validation_non_psd),
        ("Covariance Asymmetric", test_covariance_validation_asymmetric),
        ("μ Vector Collapse", test_mu_collapse_detection),
        ("Valid Data Passes", test_valid_data_passes),
        ("Covariance Shape Mismatch", test_covariance_shape_mismatch),
    ]

    print("="*70)
    print("VALIDATION GATES UNIT TESTS")
    print("="*70)
    print()

    passed = 0
    failed = 0

    for name, test_fn in tests:
        print(f"Running: {name}")
        try:
            test_fn()
            passed += 1
        except Exception as e:
            print(f"✗ FAILED: {name}")
            print(f"  Error: {e}")
            failed += 1
        print()

    print("="*70)
    print(f"Results: {passed} passed, {failed} failed")
    print("="*70)

    if failed > 0:
        sys.exit(1)


if __name__ == "__main__":
    run_all_tests()

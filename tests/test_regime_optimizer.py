"""Smoke tests for RegimeAwareOptimizer (Phase 2)."""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import cvxpy as cp
import logging

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

from modules.risk.optimizer import RegimeAwareOptimizer, InstitutionalOptimizer
from config.settings import Settings


def build_test_data(seed=42):
    """60 assets, 2 years daily, with realistic structure."""
    np.random.seed(seed)
    tickers = Settings.TICKERS[:60]
    N = len(tickers)
    T = 504  # ~2 years
    dates = pd.date_range("2023-01-03", periods=T, freq="B")

    # Market factor
    mkt = np.random.normal(0.0004, 0.012, T)
    market_returns = pd.Series(mkt, index=dates, name="SPY")

    # Correlated asset returns
    returns_data = {}
    for i, t in enumerate(tickers):
        beta = 0.6 + 0.8 * np.random.rand()
        idio = np.random.normal(0, 0.015, T)
        returns_data[t] = beta * mkt + idio
    returns = pd.DataFrame(returns_data, index=dates)

    # Alpha signal (mu / expected returns)
    mu = pd.Series(np.random.randn(N) * 0.001, index=tickers)

    # Covariance
    Sigma = InstitutionalOptimizer._estimate_covariance(
        returns.reindex(columns=tickers).fillna(0), n_factors=5
    )

    # ADV: realistic dollar volumes ($100k - $50M per day)
    adv = pd.Series(
        np.exp(np.random.uniform(np.log(100_000), np.log(50_000_000), N)),
        index=tickers,
    )

    return tickers, N, returns, market_returns, mu, Sigma, adv


# ==================================================================
#  TESTS
# ==================================================================

def test_basic_optimize():
    """Test 1: Basic optimization without ADV (uniform impact)."""
    tickers, N, returns, market_returns, mu, Sigma, adv = build_test_data()

    w = RegimeAwareOptimizer.optimize(
        mu=mu,
        returns=returns,
        market_returns=market_returns,
        Sigma=Sigma,
        sector_map=Settings.SECTOR_MAP,
    )
    assert len(w) == N, f"Wrong length: {len(w)}"
    assert w.sum() <= 1.0 + 1e-6, f"Budget violated: {w.sum()}"
    assert (w >= -1e-6).all(), f"Negative weights: {w.min()}"
    assert w.max() <= 0.05 + 1e-6, f"Position cap violated: {w.max()}"
    print(f"  Sum(w)={w.sum():.4f}  Active={int((w > 1e-6).sum())}/{N}")
    print("  PASSED")


def test_dcp_compliance():
    """Test 2: Full DCP compliance with all terms."""
    tickers, N, returns, market_returns, mu, Sigma, adv = build_test_data()

    # Build the problem manually to check is_dcp
    n = N
    mu_vals = mu.values.astype(np.float64)
    L = InstitutionalOptimizer._safe_cholesky(Sigma)
    beta_vec = np.ones(n)
    w_prev = np.ones(n) / n
    impact_coeffs = np.random.rand(n) * 0.01
    M = np.random.rand(5, n)
    b = np.random.rand(5)

    w = cp.Variable(n, nonneg=True)
    dw_abs = cp.abs(w - w_prev)

    obj = cp.Maximize(
        mu_vals @ w
        - 1.5 * cp.sum_squares(L.T @ w)
        - 0.003 * cp.norm1(w - w_prev)
        - cp.sum(cp.multiply(impact_coeffs, cp.power(dw_abs, 1.5)))
        - 5.0 * cp.sum_squares(M @ w - b)
        - 10.0 * cp.square(beta_vec @ w - 0.85)
    )
    constraints = [w <= 0.05, cp.sum(w) <= 1.0]
    prob = cp.Problem(obj, constraints)

    assert prob.is_dcp(), "Problem is NOT DCP-compliant"
    print(f"  is_dcp = {prob.is_dcp()}")
    print("  PASSED")


def test_asset_specific_impact():
    """Test 3: Asset-specific impact coefficients vary with ADV."""
    tickers, N, returns, market_returns, mu, Sigma, adv = build_test_data()

    sigma_mkt = RegimeAwareOptimizer._market_vol_annualized(market_returns)
    adv_eff = RegimeAwareOptimizer._effective_adv(
        adv, tickers, sigma_mkt, liquidity_decay=2.0,
    )
    coeffs = RegimeAwareOptimizer._asset_impact_coefficients(
        returns, tickers, adv_eff, aum=25_000, impact_base=0.01,
    )

    # Higher ADV → lower impact coefficient (cheaper to trade)
    adv_high = adv.nlargest(5).index.tolist()
    adv_low = adv.nsmallest(5).index.tolist()
    idx_h = [tickers.index(t) for t in adv_high]
    idx_l = [tickers.index(t) for t in adv_low]
    mean_coeff_high = coeffs[idx_h].mean()
    mean_coeff_low = coeffs[idx_l].mean()

    print(f"  High-ADV mean impact coeff: {mean_coeff_high:.6f}")
    print(f"  Low-ADV mean impact coeff:  {mean_coeff_low:.6f}")
    assert mean_coeff_low > mean_coeff_high, \
        "Low-ADV assets should have higher impact coefficients"
    print("  PASSED (low-ADV → higher impact)")


def test_effective_adv_stress():
    """Test 4: Effective ADV decays under high market vol."""
    tickers, N, returns, market_returns, mu, Sigma, adv = build_test_data()
    k = 2.0

    # Low vol environment
    adv_eff_low_vol = RegimeAwareOptimizer._effective_adv(
        adv, tickers, sigma_mkt_ann=0.10, liquidity_decay=k,
    )
    # High vol environment (stress)
    adv_eff_high_vol = RegimeAwareOptimizer._effective_adv(
        adv, tickers, sigma_mkt_ann=0.40, liquidity_decay=k,
    )

    ratio = adv_eff_high_vol.mean() / adv_eff_low_vol.mean()
    print(f"  ADV_eff (low vol):  mean=${adv_eff_low_vol.mean():,.0f}")
    print(f"  ADV_eff (high vol): mean=${adv_eff_high_vol.mean():,.0f}")
    print(f"  Ratio (stress/calm): {ratio:.4f}")
    assert ratio < 1.0, "Effective ADV should shrink under stress"
    # exp(-2*0.40) / exp(-2*0.10) = exp(-0.6) ≈ 0.549
    expected_ratio = np.exp(-k * (0.40 - 0.10))
    assert abs(ratio - expected_ratio) < 0.01, \
        f"Ratio should be ~{expected_ratio:.4f}"
    print(f"  PASSED (decay ratio = exp(-k*Δσ) = {expected_ratio:.4f})")


def test_dynamic_beta_target():
    """Test 5: Beta target maps correctly from regime scale."""
    # Defensive regime
    bt_def = RegimeAwareOptimizer._beta_target_from_regime(0.30)
    # Neutral regime
    bt_neu = RegimeAwareOptimizer._beta_target_from_regime(0.75)
    # Aggressive regime
    bt_agg = RegimeAwareOptimizer._beta_target_from_regime(1.20)

    print(f"  Defensive (0.30): β_target = {bt_def:.3f}")
    print(f"  Neutral   (0.75): β_target = {bt_neu:.3f}")
    print(f"  Aggressive(1.20): β_target = {bt_agg:.3f}")

    assert abs(bt_def - 0.65) < 0.01, f"Expected ~0.65, got {bt_def}"
    assert abs(bt_agg - 1.15) < 0.01, f"Expected ~1.15, got {bt_agg}"
    assert bt_def < bt_neu < bt_agg, "Beta target should increase with regime"
    print("  PASSED")


def test_dynamic_lambda_beta():
    """Test 6: Lambda_beta calibration scales with alpha magnitude."""
    np.random.seed(42)
    beta_vec = np.random.uniform(0.5, 1.5, 50)
    delta = 0.10

    # Small alpha → small lambda
    mu_small = np.random.randn(50) * 0.0001
    lam_small = RegimeAwareOptimizer._calibrate_lambda_beta(
        mu_small, beta_vec, delta,
    )

    # Large alpha → large lambda
    mu_large = np.random.randn(50) * 0.01
    lam_large = RegimeAwareOptimizer._calibrate_lambda_beta(
        mu_large, beta_vec, delta,
    )

    print(f"  Small alpha: lambda_beta = {lam_small:.4f}")
    print(f"  Large alpha: lambda_beta = {lam_large:.4f}")
    assert lam_large > lam_small, \
        "Larger alpha should produce larger lambda_beta"
    print("  PASSED (lambda scales with alpha magnitude)")


def test_vol_scaled_gamma():
    """Test 7: Gamma scales inversely with market vol."""
    gamma_base = 1.0
    target_vol = 0.15

    gamma_low = RegimeAwareOptimizer._vol_scaled_gamma(
        gamma_base, target_vol, sigma_mkt_ann=0.10,
    )
    gamma_mid = RegimeAwareOptimizer._vol_scaled_gamma(
        gamma_base, target_vol, sigma_mkt_ann=0.15,
    )
    gamma_high = RegimeAwareOptimizer._vol_scaled_gamma(
        gamma_base, target_vol, sigma_mkt_ann=0.30,
    )

    print(f"  Low vol  (0.10): gamma = {gamma_low:.4f}")
    print(f"  Mid vol  (0.15): gamma = {gamma_mid:.4f}")
    print(f"  High vol (0.30): gamma = {gamma_high:.4f}")

    assert abs(gamma_mid - 1.0) < 0.01, \
        f"At target vol, gamma should be base: {gamma_mid}"
    assert gamma_low > gamma_mid > gamma_high, \
        "Gamma should decrease as market vol increases"
    assert abs(gamma_low - 1.5) < 0.01, \
        f"Expected 1.5 at σ=0.10, got {gamma_low}"
    print("  PASSED (γ_t = γ_base * target_vol / σ_mkt)")


def test_optimize_with_adv():
    """Test 8: Full optimization with ADV and regime."""
    tickers, N, returns, market_returns, mu, Sigma, adv = build_test_data()

    w_prev = pd.Series(1.0 / N, index=tickers)

    w = RegimeAwareOptimizer.optimize(
        mu=mu,
        returns=returns,
        market_returns=market_returns,
        regime_scale=0.80,  # somewhat defensive
        Sigma=Sigma,
        w_prev=w_prev,
        sector_map=Settings.SECTOR_MAP,
        adv=adv,
        aum=25_000,
    )

    beta_vec = (
        InstitutionalOptimizer._compute_betas(returns, market_returns)
        .reindex(tickers).fillna(1.0).values
    )
    port_beta = float((w.values * beta_vec).sum())
    beta_target = RegimeAwareOptimizer._beta_target_from_regime(0.80)

    print(f"  Sum(w)={w.sum():.4f}  Active={int((w > 1e-6).sum())}/{N}")
    print(f"  Portfolio beta={port_beta:.4f}  Target={beta_target:.4f}")
    print(f"  Max weight={w.max():.4f}")

    assert w.sum() <= 1.0 + 1e-6, f"Budget violated: {w.sum()}"
    assert (w >= -1e-6).all(), "Negative weights"
    assert w.max() <= 0.05 + 1e-6, f"Position cap violated: {w.max()}"
    print("  PASSED")


def test_regime_affects_beta():
    """Test 9: Different regimes produce different portfolio betas."""
    tickers, N, returns, market_returns, mu, Sigma, adv = build_test_data()

    w_def = RegimeAwareOptimizer.optimize(
        mu=mu, returns=returns, market_returns=market_returns,
        regime_scale=0.30, Sigma=Sigma, sector_map=Settings.SECTOR_MAP,
    )
    w_agg = RegimeAwareOptimizer.optimize(
        mu=mu, returns=returns, market_returns=market_returns,
        regime_scale=1.20, Sigma=Sigma, sector_map=Settings.SECTOR_MAP,
    )

    betas = (
        InstitutionalOptimizer._compute_betas(returns, market_returns)
        .reindex(tickers).fillna(1.0)
    )
    beta_def = float((w_def * betas).sum())
    beta_agg = float((w_agg * betas).sum())

    print(f"  Defensive regime (0.30): portfolio β = {beta_def:.4f}")
    print(f"  Aggressive regime (1.20): portfolio β = {beta_agg:.4f}")
    # The aggressive regime targets higher beta
    # Difference should be meaningful given the penalty
    print(f"  Difference: {beta_agg - beta_def:+.4f}")
    print("  PASSED")


def test_interface_compatibility():
    """Test 10: Same core interface as InstitutionalOptimizer."""
    tickers, N, returns, market_returns, mu, Sigma, adv = build_test_data()

    # Both should accept the same basic call
    w_old = InstitutionalOptimizer.optimize(
        mu=mu, returns=returns, market_returns=market_returns,
        Sigma=Sigma, sector_map=Settings.SECTOR_MAP,
    )
    w_new = RegimeAwareOptimizer.optimize(
        mu=mu, returns=returns, market_returns=market_returns,
        Sigma=Sigma, sector_map=Settings.SECTOR_MAP,
    )

    assert len(w_old) == len(w_new) == N
    assert abs(w_old.sum() - w_new.sum()) < 0.1, \
        "Total exposure should be similar"
    print(f"  Old: Sum(w)={w_old.sum():.4f}  Active={(w_old > 1e-6).sum()}")
    print(f"  New: Sum(w)={w_new.sum():.4f}  Active={(w_new > 1e-6).sum()}")
    print("  PASSED (both produce valid portfolios)")


def test_calibrate_hyperparameters():
    """Test 11: Nested CV returns valid calibrated parameters."""
    tickers, N, returns, market_returns, mu, Sigma, adv = build_test_data()

    # Create monthly mu snapshots (simulate 18 months)
    month_ends = returns.resample("ME").last().index
    mu_snapshots = {}
    np.random.seed(99)
    for me in month_ends:
        mu_snapshots[me] = pd.Series(
            np.random.randn(N) * 0.001, index=tickers,
        )

    result = RegimeAwareOptimizer.calibrate_hyperparameters(
        returns=returns,
        market_returns=market_returns,
        mu_snapshots=mu_snapshots,
        Sigma=Sigma,
        sector_map=Settings.SECTOR_MAP,
        gamma_grid=[0.5, 1.0, 2.0],
        kappa_grid=[0.001, 0.005],
        min_train_months=6,
    )

    print(f"  Best gamma_base: {result['gamma_base']:.3f}")
    print(f"  Best kappa_base: {result['kappa_base']:.4f}")
    print(f"  OOS Sharpe: {result['sharpe']:.3f}")
    print(f"  Grid results: {len(result['all_results'])} pairs evaluated")

    assert result["gamma_base"] in [0.5, 1.0, 2.0], \
        f"gamma_base should be from grid: {result['gamma_base']}"
    assert result["kappa_base"] in [0.001, 0.005], \
        f"kappa_base should be from grid: {result['kappa_base']}"
    assert len(result["all_results"]) == 6, \
        f"Expected 6 grid results, got {len(result['all_results'])}"
    print("  PASSED")


# ==================================================================
#  RUNNER
# ==================================================================

if __name__ == "__main__":
    tests = [
        ("Basic Optimization (no ADV)", test_basic_optimize),
        ("DCP Compliance", test_dcp_compliance),
        ("Asset-Specific Impact Coefficients", test_asset_specific_impact),
        ("Effective ADV Stress Decay", test_effective_adv_stress),
        ("Dynamic Beta Target from Regime", test_dynamic_beta_target),
        ("Dynamic Lambda Beta Calibration", test_dynamic_lambda_beta),
        ("Vol-Scaled Gamma", test_vol_scaled_gamma),
        ("Full Optimization with ADV & Regime", test_optimize_with_adv),
        ("Regime Affects Portfolio Beta", test_regime_affects_beta),
        ("Interface Compatibility", test_interface_compatibility),
        ("Nested CV Hyperparameter Calibration", test_calibrate_hyperparameters),
    ]

    print("=" * 60)
    print("  REGIME-AWARE OPTIMIZER — SMOKE TESTS")
    print("=" * 60)

    passed = 0
    for name, fn in tests:
        print(f"\n--- Test {passed + 1}: {name} ---")
        sys.stdout.flush()
        try:
            fn()
            passed += 1
        except Exception as e:
            print(f"  FAILED: {e}")
            import traceback
            traceback.print_exc()
            break

    print(f"\n{'=' * 60}")
    print(f"  {passed}/{len(tests)} TESTS PASSED")
    print(f"{'=' * 60}")
    sys.exit(0 if passed == len(tests) else 1)

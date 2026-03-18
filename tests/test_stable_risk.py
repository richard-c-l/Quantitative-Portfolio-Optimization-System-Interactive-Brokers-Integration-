"""Smoke tests for StableRiskEngine and TailRiskDiagnostics (Phase 3)."""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import logging

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

from modules.risk.factor_risk import (
    StructuralRiskModel,
    StableRiskEngine,
    TailRiskDiagnostics,
)


# ======================================================================
# Test Data Builders
# ======================================================================

def build_test_data(seed=42, N=40, T=504):
    """
    40 assets, ~2 years daily returns with known factor structure.
    Returns: tickers, returns (T×N), market_returns (T,), sector_map
    """
    np.random.seed(seed)
    tickers = [f'T{i:02d}' for i in range(N)]
    dates = pd.date_range('2022-01-03', periods=T, freq='B')

    # Market factor
    mkt = np.random.normal(0.0004, 0.012, T)

    # Sector assignments (3 sectors for simplicity)
    sectors = ['Tech', 'Finance', 'Healthcare']
    sector_map = {t: sectors[i % len(sectors)] for i, t in enumerate(tickers)}

    # Generate returns with known factor structure
    returns_data = {}
    for i, t in enumerate(tickers):
        beta = 0.6 + 0.8 * np.random.rand()
        sector_effect = (i % len(sectors) - 1) * 0.001
        idio = np.random.normal(0.0, 0.015, T)
        returns_data[t] = beta * mkt + sector_effect + idio
    returns = pd.DataFrame(returns_data, index=dates)
    market_returns = pd.Series(mkt, index=dates)

    return tickers, returns, market_returns, sector_map


def build_fat_tail_data(seed=99, N=30, T=756):
    """
    30 assets with fat-tailed returns (t-distribution with df=5).
    Ensures kurtosis > 3 for testing TailRiskDiagnostics.
    """
    np.random.seed(seed)
    tickers = [f'FT{i:02d}' for i in range(N)]
    dates = pd.date_range('2021-01-04', periods=T, freq='B')

    # Generate from a multivariate t with known df=5
    from scipy.stats import t as t_dist
    returns_data = {}
    mkt = t_dist.rvs(df=5, scale=0.012, size=T)
    for i, tick in enumerate(tickers):
        beta = 0.7 + 0.6 * np.random.rand()
        idio = t_dist.rvs(df=5, scale=0.015, size=T)
        returns_data[tick] = beta * mkt + idio
    returns = pd.DataFrame(returns_data, index=dates)

    return tickers, returns


# ======================================================================
# StableRiskEngine Tests
# ======================================================================

def test_ridge_reduces_condition_number():
    """Test 1: Ridge regression improves condition number vs OLS."""
    tickers, returns, market_returns, sector_map = build_test_data()

    # Get exposures
    B, ref = StructuralRiskModel.compute_exposures(
        returns, market_returns, sector_map=sector_map,
    )

    # OLS factor returns
    F_ols, eps_ols = StructuralRiskModel.estimate_factor_returns(returns, B)

    # Ridge factor returns
    F_ridge, eps_ridge, ridge_info = StableRiskEngine.estimate_factor_returns(
        returns, B,
    )

    cond_ols = ridge_info['cond_ols']
    cond_ridge = ridge_info['cond_ridge']
    improvement = ridge_info['cond_improvement']

    print(f'  cond(B^TB) OLS:   {cond_ols:.1f}')
    print(f'  cond(B^TB) Ridge: {cond_ridge:.1f}')
    print(f'  Improvement:      {improvement:.2f}x')
    print(f'  Ridge lambda:     {ridge_info["ridge_lambda"]:.6f}')
    assert cond_ridge <= cond_ols, \
        f'Ridge should not increase condition number: {cond_ridge:.0f} > {cond_ols:.0f}'
    assert improvement >= 1.0, \
        f'Improvement should be >= 1.0: {improvement}'
    print('  PASSED')


def test_diagonal_residual_covariance():
    """Test 2: Sigma_eps is strictly diagonal (zero off-diagonal)."""
    tickers, returns, market_returns, sector_map = build_test_data()

    result = StableRiskEngine.estimate(
        returns, market_returns, sector_map=sector_map,
    )
    Sigma_eps = result['idio_cov']

    # Check strictly diagonal
    off_diag = Sigma_eps - np.diag(np.diag(Sigma_eps))
    off_diag_norm = np.linalg.norm(off_diag)

    print(f'  Sigma_eps shape:      {Sigma_eps.shape}')
    print(f'  Off-diagonal norm:    {off_diag_norm:.2e}')
    print(f'  idio_type:            {result["risk_decomp"]["idio_type"]}')
    assert off_diag_norm < 1e-14, \
        f'Off-diagonal norm should be zero: {off_diag_norm}'
    assert result['risk_decomp']['idio_type'] == 'diagonal', \
        f'idio_type should be "diagonal": {result["risk_decomp"]["idio_type"]}'
    print('  PASSED')


def test_covariance_is_pd():
    """Test 3: Full covariance is positive definite (Cholesky succeeds)."""
    tickers, returns, market_returns, sector_map = build_test_data()

    result = StableRiskEngine.estimate(
        returns, market_returns, sector_map=sector_map,
    )
    Sigma = result['covariance']

    # Cholesky should succeed
    L = StableRiskEngine.safe_cholesky(Sigma)
    reconstructed = L @ L.T
    error = np.linalg.norm(Sigma - reconstructed) / np.linalg.norm(Sigma)

    # Eigenvalues should all be positive
    eigvals = np.linalg.eigvalsh(Sigma)
    min_eig = eigvals.min()

    print(f'  Min eigenvalue:       {min_eig:.2e}')
    print(f'  Cholesky recon error: {error:.2e}')
    print(f'  Condition number:     {result["risk_decomp"]["condition_number"]:.0f}')
    assert min_eig > 0, f'Min eigenvalue not positive: {min_eig}'
    assert error < 1e-10, f'Cholesky reconstruction error too large: {error}'
    print('  PASSED')


def test_variance_decomposition():
    """Test 4: Systematic + idiosyncratic = 100%."""
    tickers, returns, market_returns, sector_map = build_test_data()

    result = StableRiskEngine.estimate(
        returns, market_returns, sector_map=sector_map,
    )

    sys_pct = result['risk_decomp']['systematic_pct']
    idio_pct = result['risk_decomp']['idiosyncratic_pct']
    total_pct = sys_pct + idio_pct

    print(f'  Systematic:    {sys_pct*100:.1f}%')
    print(f'  Idiosyncratic: {idio_pct*100:.1f}%')
    print(f'  Total:         {total_pct*100:.1f}%')
    assert abs(total_pct - 1.0) < 0.05, \
        f'Systematic + idiosyncratic should ≈ 100%: {total_pct*100:.1f}%'
    assert sys_pct > 0, f'Systematic share should be positive: {sys_pct}'
    assert idio_pct > 0, f'Idiosyncratic share should be positive: {idio_pct}'
    print('  PASSED')


def test_ridge_vs_ols_residual_size():
    """Test 5: Ridge residuals should be comparable to OLS (no blow-up)."""
    tickers, returns, market_returns, sector_map = build_test_data()

    B, ref = StructuralRiskModel.compute_exposures(
        returns, market_returns, sector_map=sector_map,
    )

    _, eps_ols = StructuralRiskModel.estimate_factor_returns(returns, B)
    _, eps_ridge, _ = StableRiskEngine.estimate_factor_returns(returns, B)

    ols_std = eps_ols.values.std()
    ridge_std = eps_ridge.values.std()
    ratio = ridge_std / max(ols_std, 1e-12)

    print(f'  OLS residual std:   {ols_std:.6f}')
    print(f'  Ridge residual std: {ridge_std:.6f}')
    print(f'  Ratio:              {ratio:.4f}')
    # Ridge should have slightly larger residuals (bias-variance tradeoff)
    # but not dramatically so
    assert 0.9 < ratio < 1.5, \
        f'Ridge residuals unexpectedly different from OLS: ratio={ratio:.4f}'
    print('  PASSED')


def test_interface_compatibility():
    """Test 6: StableRiskEngine output has same keys as StructuralRiskModel."""
    tickers, returns, market_returns, sector_map = build_test_data()

    result_base = StructuralRiskModel.estimate(
        returns, market_returns, sector_map=sector_map,
    )
    result_stable = StableRiskEngine.estimate(
        returns, market_returns, sector_map=sector_map,
    )

    base_keys = set(result_base.keys())
    stable_keys = set(result_stable.keys())

    # Stable should have all base keys
    missing = base_keys - stable_keys
    extra = stable_keys - base_keys

    print(f'  Base model keys:   {sorted(base_keys)}')
    print(f'  Stable model keys: {sorted(stable_keys)}')
    print(f'  Missing: {missing}')
    print(f'  Extra:   {extra}')
    assert len(missing) == 0, f'Missing keys in stable model: {missing}'
    assert 'ridge_info' in stable_keys, 'Should have ridge_info'
    # Same covariance shape
    assert result_base['covariance'].shape == result_stable['covariance'].shape, \
        'Covariance shape mismatch'
    print('  PASSED')


# ======================================================================
# TailRiskDiagnostics Tests
# ======================================================================

def test_multivariate_t_fit():
    """Test 7: Multivariate t fit produces reasonable df."""
    tickers, returns = build_fat_tail_data()

    fit = TailRiskDiagnostics.fit_multivariate_t(returns)

    df = fit['df']
    ek = fit['kurtosis_stats']['median_excess']

    print(f'  Estimated df:           {df:.2f}')
    print(f'  Median excess kurtosis: {ek:.3f}')
    print(f'  Shape matrix shape:     {fit["shape"].shape}')
    assert TailRiskDiagnostics.DF_FLOOR <= df <= TailRiskDiagnostics.DF_CEIL, \
        f'df out of range [{TailRiskDiagnostics.DF_FLOOR}, {TailRiskDiagnostics.DF_CEIL}]: {df}'
    assert ek > 0, f'Fat-tailed data should have positive excess kurtosis: {ek}'
    # True df=5 → expect estimate in reasonable range
    assert df < 30, f'df too high for fat-tailed data (true=5): {df}'
    print('  PASSED')


def test_simulation_shape():
    """Test 8: Monte Carlo simulation produces correct output shapes."""
    tickers, returns = build_fat_tail_data()
    N = len(tickers)

    # Equal weights
    weights = pd.Series(1.0 / N, index=tickers)
    fit = TailRiskDiagnostics.fit_multivariate_t(returns)

    n_sims, horizon = 1000, 10
    sim = TailRiskDiagnostics.simulate_portfolio(
        weights, fit, n_sims=n_sims, horizon_days=horizon, seed=42,
    )

    print(f'  portfolio_returns_t shape: {sim["portfolio_returns_t"].shape}')
    print(f'  portfolio_returns_n shape: {sim["portfolio_returns_n"].shape}')
    print(f'  daily_returns_t shape:     {sim["daily_returns_t"].shape}')
    assert sim['portfolio_returns_t'].shape == (n_sims,), \
        f'Wrong shape for t returns: {sim["portfolio_returns_t"].shape}'
    assert sim['portfolio_returns_n'].shape == (n_sims,), \
        f'Wrong shape for normal returns: {sim["portfolio_returns_n"].shape}'
    assert sim['daily_returns_t'].shape == (n_sims, horizon), \
        f'Wrong shape for daily returns: {sim["daily_returns_t"].shape}'
    print('  PASSED')


def test_cvar_greater_than_var():
    """Test 9: CVaR >= VaR (expected shortfall is worse than threshold)."""
    tickers, returns = build_fat_tail_data()
    N = len(tickers)
    weights = pd.Series(1.0 / N, index=tickers)
    fit = TailRiskDiagnostics.fit_multivariate_t(returns)

    sim = TailRiskDiagnostics.simulate_portfolio(
        weights, fit, n_sims=5000, horizon_days=21, seed=42,
    )

    risk_t = TailRiskDiagnostics.compute_risk_measures(
        sim['portfolio_returns_t'],
    )
    risk_n = TailRiskDiagnostics.compute_risk_measures(
        sim['portfolio_returns_n'],
    )

    print(f'  t-dist: VaR={risk_t["var"]:.4f}  CVaR={risk_t["cvar"]:.4f}')
    print(f'  Normal: VaR={risk_n["var"]:.4f}  CVaR={risk_n["cvar"]:.4f}')
    assert risk_t['cvar'] >= risk_t['var'] - 1e-8, \
        f'CVaR_t should >= VaR_t: {risk_t["cvar"]:.6f} < {risk_t["var"]:.6f}'
    assert risk_n['cvar'] >= risk_n['var'] - 1e-8, \
        f'CVaR_n should >= VaR_n: {risk_n["cvar"]:.6f} < {risk_n["var"]:.6f}'
    print('  PASSED')


def test_fat_tail_penalty():
    """Test 10: CVaR under t-distribution > CVaR under Gaussian (fat-tail penalty)."""
    tickers, returns = build_fat_tail_data()
    N = len(tickers)
    weights = pd.Series(1.0 / N, index=tickers)

    diag = TailRiskDiagnostics.full_diagnostics(
        weights, returns, n_sims=5000, horizon_days=21, seed=42,
    )

    cvar_t = diag['t_risk']['cvar']
    cvar_n = diag['normal_risk']['cvar']
    penalty = diag['tail_penalty']['cvar_penalty_pct']

    print(f'  CVaR_t:       {cvar_t:.4f}')
    print(f'  CVaR_normal:  {cvar_n:.4f}')
    print(f'  Tail penalty: {penalty:+.1f}%')
    print(f'  df:           {diag["fit"]["df"]:.2f}')
    assert cvar_t > cvar_n, \
        f'CVaR_t should > CVaR_normal for fat-tailed data: {cvar_t:.4f} vs {cvar_n:.4f}'
    assert penalty > 0, \
        f'Tail penalty should be positive: {penalty:.1f}%'
    print('  PASSED')


def test_risk_measures_sanity():
    """Test 11: Risk measure sanity checks on known distribution."""
    np.random.seed(777)
    # Gaussian returns → kurtosis ≈ 3, CVaR ≈ known
    R = np.random.normal(-0.01, 0.05, 10000)

    measures = TailRiskDiagnostics.compute_risk_measures(R, confidence=0.95)

    print(f'  VaR:          {measures["var"]:.4f}')
    print(f'  CVaR:         {measures["cvar"]:.4f}')
    print(f'  Max loss:     {measures["max_loss"]:.4f}')
    print(f'  Mean return:  {measures["mean_return"]:.4f}')
    print(f'  Loss prob:    {measures["loss_probability"]:.2f}')
    print(f'  Kurtosis:     {measures["kurtosis"]:.2f}')
    assert measures['var'] > 0, f'VaR should be positive: {measures["var"]}'
    assert measures['cvar'] >= measures['var'], \
        f'CVaR >= VaR: {measures["cvar"]} < {measures["var"]}'
    assert measures['max_loss'] > measures['var'], \
        f'Max loss > VaR: {measures["max_loss"]} <= {measures["var"]}'
    assert 0.4 < measures['loss_probability'] < 0.8, \
        f'Loss probability off for N(−0.01, 0.05): {measures["loss_probability"]}'
    assert 2.5 < measures['kurtosis'] < 3.5, \
        f'Kurtosis should be ~3 for Gaussian: {measures["kurtosis"]}'
    print('  PASSED')


def test_full_diagnostics_pipeline():
    """Test 12: Full pipeline returns all expected keys."""
    tickers, returns = build_fat_tail_data()
    N = len(tickers)
    weights = pd.Series(1.0 / N, index=tickers)

    diag = TailRiskDiagnostics.full_diagnostics(
        weights, returns, n_sims=1000, horizon_days=10, seed=42,
    )

    expected_keys = ['fit', 't_risk', 'normal_risk', 'tail_penalty', 'simulation']
    for k in expected_keys:
        assert k in diag, f'Missing key: {k}'

    fit_keys = ['loc', 'shape', 'df', 'covariance', 'tickers', 'kurtosis_stats']
    for k in fit_keys:
        assert k in diag['fit'], f'Missing fit key: {k}'

    risk_keys = ['var', 'cvar', 'max_loss', 'confidence']
    for k in risk_keys:
        assert k in diag['t_risk'], f'Missing t_risk key: {k}'
        assert k in diag['normal_risk'], f'Missing normal_risk key: {k}'

    penalty_keys = ['var_penalty_pct', 'cvar_penalty_pct', 'df', 'interpretation']
    for k in penalty_keys:
        assert k in diag['tail_penalty'], f'Missing tail_penalty key: {k}'

    print(f'  All expected keys present')
    print(f'  Interpretation: {diag["tail_penalty"]["interpretation"]}')
    print('  PASSED')


def test_integration_with_optimizer():
    """Test 13: StableRiskEngine covariance works with safe_cholesky for CVXPY."""
    tickers, returns, market_returns, sector_map = build_test_data()

    result = StableRiskEngine.estimate(
        returns, market_returns, sector_map=sector_map,
    )

    Sigma = result['covariance']
    N = Sigma.shape[0]

    # Cholesky decomposition (used by CVXPY quad_form)
    L = StableRiskEngine.safe_cholesky(Sigma)
    assert L.shape == (N, N), f'Cholesky shape wrong: {L.shape}'

    # Simulate an optimizer call: w^T Sigma w via L
    w = np.ones(N) / N
    risk_via_sigma = w @ Sigma @ w
    risk_via_chol = np.linalg.norm(L.T @ w) ** 2
    error = abs(risk_via_sigma - risk_via_chol) / max(risk_via_sigma, 1e-12)

    print(f'  Risk via Sigma:    {risk_via_sigma:.8f}')
    print(f'  Risk via Cholesky: {risk_via_chol:.8f}')
    print(f'  Relative error:    {error:.2e}')
    assert error < 1e-8, f'Cholesky risk mismatch: {error}'
    print('  PASSED')


def test_precomputed_sigma():
    """Test 14: TailRiskDiagnostics accepts pre-computed Sigma from StableRiskEngine."""
    tickers, returns, market_returns, sector_map = build_test_data()

    # Get covariance from StableRiskEngine
    result = StableRiskEngine.estimate(
        returns, market_returns, sector_map=sector_map,
    )
    Sigma = result['covariance']
    model_tickers = result['tickers']

    # Feed to TailRiskDiagnostics
    returns_aligned = returns[model_tickers]
    weights = pd.Series(1.0 / len(model_tickers), index=model_tickers)

    diag = TailRiskDiagnostics.full_diagnostics(
        weights, returns_aligned, Sigma=Sigma,
        n_sims=1000, horizon_days=10, seed=42,
    )

    cvar = diag['t_risk']['cvar']
    print(f'  CVaR (with pre-computed Sigma): {cvar:.4f}')
    print(f'  df estimated: {diag["fit"]["df"]:.2f}')
    assert cvar > 0, f'CVaR should be positive: {cvar}'
    assert diag['fit']['df'] > 0, f'df should be positive: {diag["fit"]["df"]}'
    print('  PASSED')


# ======================================================================
# Main
# ======================================================================

if __name__ == '__main__':
    tests = [
        # StableRiskEngine
        ("Ridge Reduces Condition Number", test_ridge_reduces_condition_number),
        ("Diagonal Residual Covariance", test_diagonal_residual_covariance),
        ("Covariance is PD", test_covariance_is_pd),
        ("Variance Decomposition", test_variance_decomposition),
        ("Ridge vs OLS Residuals", test_ridge_vs_ols_residual_size),
        ("Interface Compatibility", test_interface_compatibility),
        # TailRiskDiagnostics
        ("Multivariate t Fit", test_multivariate_t_fit),
        ("Simulation Shape", test_simulation_shape),
        ("CVaR >= VaR", test_cvar_greater_than_var),
        ("Fat-Tail Penalty", test_fat_tail_penalty),
        ("Risk Measures Sanity", test_risk_measures_sanity),
        ("Full Diagnostics Pipeline", test_full_diagnostics_pipeline),
        ("Integration with Optimizer", test_integration_with_optimizer),
        ("Pre-computed Sigma", test_precomputed_sigma),
    ]

    print('=' * 60)
    print('  STABLE RISK ENGINE & TAIL RISK — SMOKE TESTS')
    print('=' * 60)

    passed = 0
    for name, fn in tests:
        print(f'\n--- Test {passed+1}: {name} ---')
        sys.stdout.flush()
        try:
            fn()
            passed += 1
        except Exception as e:
            print(f'  FAILED: {e}')
            import traceback
            traceback.print_exc()
            break

    print(f'\n{"=" * 60}')
    print(f'  {passed}/{len(tests)} TESTS PASSED')
    print(f'{"=" * 60}')
    sys.exit(0 if passed == len(tests) else 1)

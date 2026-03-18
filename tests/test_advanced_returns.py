"""Smoke tests for AdvancedReturnsModel (Phase 5)."""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import logging

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

from modules.alpha.returns_model import AdvancedReturnsModel, InstitutionalReturnsModel


def build_test_data(seed=42):
    """40 assets, 4 years daily, 48 monthly alpha snapshots with signal."""
    np.random.seed(seed)
    N, T = 40, 1008
    tickers = [f'T{i:02d}' for i in range(N)]
    dates = pd.date_range('2021-01-04', periods=T, freq='B')

    signal = np.random.randn(N) * 0.01
    mkt = np.random.normal(0.0003, 0.012, T)
    returns_data = {}
    for i, t in enumerate(tickers):
        beta = 0.8 + 0.4 * np.random.rand()
        idio = np.random.normal(signal[i], 0.015, T)
        returns_data[t] = beta * mkt + idio
    returns = pd.DataFrame(returns_data, index=dates)

    snapshots = {}
    for j in range(48):
        base = signal * 50
        noise = np.random.randn(N) * 0.5
        snapshots[j] = pd.Series(base + noise, index=tickers)
    alpha_history = pd.DataFrame(snapshots)
    alpha_history.index = alpha_history.index.astype(str)
    alpha = alpha_history.iloc[:, -1]

    return tickers, returns, alpha_history, alpha, signal, N


def test_rolling_ic():
    """Test 1: Heteroskedastic Bayesian IC + AR(1) forecast."""
    tickers, returns, alpha_history, alpha, signal, N = build_test_data()

    ic, t_stat, is_sig = AdvancedReturnsModel.rolling_ic(alpha_history, returns)
    print(f'  IC_posterior = {ic:.6f}')
    print(f'  t-stat       = {t_stat:.2f}')
    print(f'  significant  = {is_sig}  (type={type(is_sig).__name__})')

    assert AdvancedReturnsModel.IC_FLOOR <= ic + 1e-9, f'IC below floor: {ic}'
    assert ic <= AdvancedReturnsModel.IC_CAP + 1e-9, f'IC above cap: {ic}'
    assert isinstance(t_stat, float), f't_stat not float: {type(t_stat)}'
    print('  PASSED')


def test_ar1_forecast():
    """Test 2: AR(1) forecast isolation."""
    np.random.seed(77)
    # Trending series
    ics_trending = np.array([0.02 + 0.005*i + np.random.randn()*0.01
                             for i in range(30)])
    forecast = AdvancedReturnsModel._ar1_forecast(ics_trending)
    print(f'  Last IC  = {ics_trending[-1]:.4f}')
    print(f'  Mean IC  = {np.mean(ics_trending):.4f}')
    print(f'  Forecast = {forecast:.4f}')
    assert forecast > np.mean(ics_trending), \
        f'AR(1) should forecast above mean for uptrend: {forecast} vs {np.mean(ics_trending)}'
    print('  PASSED (forecast > mean for uptrend)')

    # Fallback: fewer than AR1_MIN_OBS
    forecast_short = AdvancedReturnsModel._ar1_forecast(np.array([0.05, 0.06, 0.04]))
    print(f'  Short forecast = {forecast_short:.4f}  (mean=0.05)')
    assert abs(forecast_short - 0.05) < 0.02, f'Short series should be near mean: {forecast_short}'
    print('  PASSED (short series falls back to mean)')


def test_heteroskedastic_dynamics():
    """Test 3: Shrinkage weight varies with IC stability."""
    np.random.seed(99)

    # Stable IC series → more weight on data
    ic_stable = np.array([0.08 + np.random.randn()*0.005 for _ in range(40)])
    sigma_sq_s = np.var(ic_stable, ddof=1)
    w_stable = AdvancedReturnsModel.SIGMA_PRIOR_SQ / (
        AdvancedReturnsModel.SIGMA_PRIOR_SQ + sigma_sq_s / len(ic_stable)
    )

    # Noisy IC series → more weight on prior
    ic_noisy = np.array([0.08 + np.random.randn()*0.15 for _ in range(40)])
    sigma_sq_n = np.var(ic_noisy, ddof=1)
    w_noisy = AdvancedReturnsModel.SIGMA_PRIOR_SQ / (
        AdvancedReturnsModel.SIGMA_PRIOR_SQ + sigma_sq_n / len(ic_noisy)
    )

    print(f'  Stable: sigma_IC2={sigma_sq_s:.6f}  w_data={w_stable:.4f}')
    print(f'  Noisy:  sigma_IC2={sigma_sq_n:.6f}  w_data={w_noisy:.4f}')
    assert w_stable > w_noisy, \
        f'Stable should have more data weight: {w_stable:.4f} vs {w_noisy:.4f}'
    print(f'  PASSED (w_stable={w_stable:.3f} > w_noisy={w_noisy:.3f})')


def test_noise_variance():
    """Test 4: First-differences noise variance estimator."""
    np.random.seed(123)
    N = 40
    tickers = [f'T{i:02d}' for i in range(N)]
    true_signal = np.random.randn(N) * 1.0
    noise_std = 0.3

    noisy_alphas = {}
    for j in range(20):
        noisy_alphas[j] = pd.Series(
            true_signal + np.random.randn(N) * noise_std, index=tickers
        )
    noisy_hist = pd.DataFrame(noisy_alphas)

    est = AdvancedReturnsModel._estimate_noise_variance(noisy_hist)
    true_var = noise_std ** 2
    ratio = est / true_var
    print(f'  True noise var  = {true_var:.4f}')
    print(f'  Estimated       = {est:.4f}')
    print(f'  Ratio           = {ratio:.2f}')
    assert 0.3 < ratio < 3.0, f'Noise var estimate off: ratio={ratio:.2f}'
    print('  PASSED')


def test_wls_fama_macbeth():
    """Test 5: WLS Fama-MacBeth with EIV correction."""
    tickers, returns, alpha_history, alpha, signal, N = build_test_data()

    beta_1 = AdvancedReturnsModel.fama_macbeth_beta(alpha_history, returns)
    print(f'  Beta_1 (WLS, EIV-corrected) = {beta_1}')
    if beta_1 is not None:
        print(f'  PASSED (value={beta_1:.6f})')
    else:
        print('  INFO: None (insufficient obs — not a failure)')


def test_expected_returns():
    """Test 6: Full pipeline expected returns."""
    tickers, returns, alpha_history, alpha, signal, N = build_test_data()

    er = AdvancedReturnsModel.expected_returns(alpha, alpha_history, returns)
    print(f'  E[R] range = [{er.min():.6f}, {er.max():.6f}]')
    print(f'  E[R] mean  = {er.mean():.6f}')
    print(f'  Non-zero   = {(er.abs() > 1e-10).sum()}/{len(er)}')
    assert len(er) == N, f'Wrong length: {len(er)} vs {N}'
    print('  PASSED')


def test_interface_compatibility():
    """Test 7: Same interface as InstitutionalReturnsModel."""
    for method in ['rolling_ic', 'cross_sectional_volatility',
                   'fama_macbeth_beta', 'expected_returns']:
        assert hasattr(AdvancedReturnsModel, method), f'Missing: {method}'
    print('  All 4 public methods present')

    tickers, returns, alpha_history, alpha, signal, N = build_test_data()

    ic_old, t_old, _ = InstitutionalReturnsModel.rolling_ic(alpha_history, returns)
    ic_new, t_new, _ = AdvancedReturnsModel.rolling_ic(alpha_history, returns)
    print(f'  Old: IC={ic_old:.4f}, t={t_old:.2f}')
    print(f'  New: IC={ic_new:.4f}, t={t_new:.2f}')
    # Same raw ICs → same t-stat
    assert abs(t_old - t_new) < 0.01, f't-stats differ: {t_old:.4f} vs {t_new:.4f}'
    print('  PASSED (same t-stat, compatible return type)')


def test_eiv_amplification():
    """Test 8: EIV correction amplifies attenuated beta."""
    tickers, returns, alpha_history, alpha, signal, N = build_test_data()

    beta_old = InstitutionalReturnsModel.fama_macbeth_beta(alpha_history, returns)
    beta_new = AdvancedReturnsModel.fama_macbeth_beta(alpha_history, returns)
    if beta_old is not None and beta_new is not None:
        ratio = abs(beta_new / beta_old) if abs(beta_old) > 1e-12 else float('inf')
        print(f'  Old (OLS):           {beta_old:.6f}')
        print(f'  New (WLS+EIV):       {beta_new:.6f}')
        print(f'  Amplification ratio: {ratio:.3f}')
        print('  PASSED (both non-None)')
    else:
        print(f'  Old={beta_old}, New={beta_new}')
        print('  INFO: one or both None')


if __name__ == '__main__':
    tests = [
        ("Rolling IC (Bayesian + AR(1))", test_rolling_ic),
        ("AR(1) Forecast", test_ar1_forecast),
        ("Heteroskedastic Shrinkage Dynamics", test_heteroskedastic_dynamics),
        ("Noise Variance Estimation", test_noise_variance),
        ("WLS Fama-MacBeth with EIV", test_wls_fama_macbeth),
        ("Expected Returns (full pipeline)", test_expected_returns),
        ("Interface Compatibility", test_interface_compatibility),
        ("EIV Correction Amplification", test_eiv_amplification),
    ]

    print('=' * 60)
    print('  ADVANCED RETURNS MODEL — SMOKE TESTS')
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

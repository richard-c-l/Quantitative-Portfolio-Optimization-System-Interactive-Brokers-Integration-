"""Smoke tests for AuditEngine — Leakage Assertions & Regime Testing (Phase 4)."""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import logging

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

from modules.audit.audit_engine import AuditEngine
from modules.alpha.returns_model import WalkForwardEngine, WalkForwardResult


# ======================================================================
# Synthetic Data Builder
# ======================================================================

def build_synthetic_prices(seed=42, N=20, T=1260):
    """
    20 assets, 5 years (~1260 trading days) of synthetic price data.
    Cumulative returns from N(0.0003, 0.012) market + idiosyncratic noise.
    Produces enough month_ends (>= 60) for WFE with train_months=12.
    """
    np.random.seed(seed)
    tickers = [f'S{i:02d}' for i in range(N)]
    dates = pd.date_range('2018-01-02', periods=T, freq='B')

    # Market factor
    mkt = np.random.normal(0.0003, 0.012, T)

    prices_data = {}
    for i, t in enumerate(tickers):
        beta = 0.5 + 0.7 * np.random.rand()
        idio = np.random.normal(0.0, 0.015, T)
        daily_ret = beta * mkt + idio
        # Cumulative price from $100
        prices_data[t] = 100.0 * np.cumprod(1.0 + daily_ret)

    prices = pd.DataFrame(prices_data, index=dates)
    return prices


def simple_alpha_fn(prices: pd.DataFrame) -> pd.Series:
    """Simple momentum alpha: 6-month return (no lookahead by construction)."""
    prices = prices.copy()
    prices.columns = prices.columns.astype(str)
    if len(prices) < 126:
        return pd.Series(0.0, index=prices.columns)
    ret_6m = prices.iloc[-1] / prices.iloc[-126] - 1.0
    return ret_6m.fillna(0.0)


# ======================================================================
# Test 1: Leakage pass on clean data
# ======================================================================

def test_leakage_pass_clean_data():
    """Run WFE on clean synthetic data; all 3 assertion methods pass."""
    prices = build_synthetic_prices()

    wfe = WalkForwardEngine(train_months=12, test_months=1)
    results = wfe.run(prices, simple_alpha_fn)

    assert len(results) > 0, "WFE produced no results"

    # All three assertions should pass without raising
    AuditEngine.assert_timestamp_ordering(results)
    AuditEngine.assert_no_future_returns(prices, results)
    AuditEngine.assert_alpha_no_lookahead(prices, simple_alpha_fn)

    print(f'  WFE produced {len(results)} steps, all assertions passed')
    print('  PASSED')


# ======================================================================
# Test 2: Leakage fail on tampered timestamps
# ======================================================================

def test_leakage_fail_tampered_timestamps():
    """Swap train_end and test_end to create overlap; verify AssertionError."""
    prices = build_synthetic_prices()

    wfe = WalkForwardEngine(train_months=12, test_months=1)
    results = wfe.run(prices, simple_alpha_fn)
    assert len(results) > 0, "WFE produced no results"

    # Tamper: set train_end to after test_start (create overlap)
    tampered = []
    for r in results:
        tampered.append(WalkForwardResult(
            step=r.step,
            train_end=r.test_end,      # SWAP: train_end now AFTER test_start
            test_start=r.test_start,
            test_end=r.train_end,       # SWAP: test_end now BEFORE test_start
            ic_estimate=r.ic_estimate,
            ic_t_stat=r.ic_t_stat,
            ic_significant=r.ic_significant,
            beta_1=r.beta_1,
            mu=r.mu,
            realized=r.realized,
            rank_ic_oos=r.rank_ic_oos,
            long_short_return=r.long_short_return,
        ))

    caught = False
    try:
        AuditEngine.assert_timestamp_ordering(tampered)
    except AssertionError as e:
        caught = True
        print(f'  Correctly caught: {str(e)[:80]}...')

    assert caught, "Should have raised AssertionError for tampered timestamps"
    print('  PASSED')


# ======================================================================
# Test 3: Leakage fail on overlapping dates
# ======================================================================

def test_leakage_fail_overlapping_dates():
    """
    Inject results where train dates overlap with test dates.
    Verify assert_no_future_returns catches this.
    """
    prices = build_synthetic_prices()

    wfe = WalkForwardEngine(train_months=12, test_months=1)
    results = wfe.run(prices, simple_alpha_fn)
    assert len(results) > 0, "WFE produced no results"

    # Create a tampered result where test_start is moved back into train period
    r = results[0]
    tampered = [WalkForwardResult(
        step=r.step,
        train_end=r.train_end,
        test_start=r.train_end,         # Same as train_end → overlap
        test_end=r.test_end,
        ic_estimate=r.ic_estimate,
        ic_t_stat=r.ic_t_stat,
        ic_significant=r.ic_significant,
        beta_1=r.beta_1,
        mu=r.mu,
        realized=r.realized,
        rank_ic_oos=r.rank_ic_oos,
        long_short_return=r.long_short_return,
    )]

    caught = False
    try:
        # assert_timestamp_ordering checks train_end < test_start (strict)
        AuditEngine.assert_timestamp_ordering(tampered)
    except AssertionError as e:
        caught = True
        print(f'  Correctly caught overlap: {str(e)[:80]}...')

    assert caught, "Should have raised AssertionError for overlapping dates"
    print('  PASSED')


# ======================================================================
# Test 4: Alpha no-lookahead on clean data
# ======================================================================

def test_alpha_no_lookahead_clean():
    """Verify assert_alpha_no_lookahead passes for a clean alpha function."""
    prices = build_synthetic_prices()

    # Should not raise
    AuditEngine.assert_alpha_no_lookahead(
        prices, simple_alpha_fn, n_checks=5,
    )

    print('  5 alpha lookahead checks passed')
    print('  PASSED')


# ======================================================================
# Test 5: Contamination-free check
# ======================================================================

def test_contamination_free():
    """Recording wrapper confirms all alpha dates within bounds."""
    prices = build_synthetic_prices()

    # Should not raise — the WFE by design only passes prices[:month_end]
    AuditEngine.assert_walkforward_no_contamination(
        prices, simple_alpha_fn,
        train_months=12, test_months=1,
    )

    print('  Walk-forward contamination check passed')
    print('  PASSED')


# ======================================================================
# Test 6: Regime walk-forward on synthetic data
# ======================================================================

def test_regime_walkforward_synthetic():
    """
    Run regime walk-forward on synthetic data covering 2018-2022.
    Produces valid metrics: Max DD <= 0, Turnover >= 0, finite IR.
    """
    prices = build_synthetic_prices()

    result = AuditEngine.run_regime_walkforward(
        prices=prices,
        regime_name="Synthetic Test",
        start_date="2019-06-01",
        end_date="2022-06-30",
        alpha_fn=simple_alpha_fn,
        train_months=12,
        test_months=1,
        tc_bps=10.0,
    )

    print(f'  Regime: {result["regime"]}')
    print(f'  Steps:  {result["n_steps"]}')

    if result.get("skipped"):
        # With this date range and data, we might get few steps
        print(f'  Skipped (insufficient steps) — verifying graceful handling')
        assert np.isnan(result["gross_ir"])
        print('  PASSED')
        return

    assert result["n_steps"] >= 2, f'Need >= 2 steps, got {result["n_steps"]}'
    assert np.isfinite(result["gross_ir"]), f'Gross IR not finite: {result["gross_ir"]}'
    assert np.isfinite(result["net_ir"]), f'Net IR not finite: {result["net_ir"]}'
    assert result["max_dd"] <= 0, f'Max DD should be <= 0: {result["max_dd"]}'
    assert result["turnover"] >= 0, f'Turnover should be >= 0: {result["turnover"]}'

    print(f'  Gross IR: {result["gross_ir"]:.4f}')
    print(f'  Net IR:   {result["net_ir"]:.4f}')
    print(f'  Max DD:   {result["max_dd"]:.4f}')
    print(f'  Turnover: {result["turnover"]:.4f}')
    print('  PASSED')


# ======================================================================
# Test 7: Cross-regime table
# ======================================================================

def test_cross_regime_table():
    """run_all_regimes returns DataFrame with expected columns."""
    prices = build_synthetic_prices()

    df = AuditEngine.run_all_regimes(
        prices=prices,
        alpha_fn=simple_alpha_fn,
        train_months=12,
        test_months=1,
        tc_bps=10.0,
    )

    assert isinstance(df, pd.DataFrame), f'Expected DataFrame, got {type(df)}'

    expected_cols = {"regime", "n_steps", "gross_ir", "net_ir", "max_dd", "turnover"}
    assert expected_cols.issubset(set(df.columns)), (
        f'Missing columns: {expected_cols - set(df.columns)}'
    )

    print(f'  Regime table shape: {df.shape}')
    print(f'  Columns: {list(df.columns)}')
    if not df.empty:
        print(df.to_string(index=False))
    else:
        print('  (No regimes had sufficient data for synthetic 2018-2022 window)')
    print('  PASSED')


# ======================================================================
# Test 8: Full audit pipeline
# ======================================================================

def test_full_audit_pipeline():
    """full_audit returns complete report with all expected keys."""
    prices = build_synthetic_prices()

    report = AuditEngine.full_audit(
        prices=prices,
        alpha_fn=simple_alpha_fn,
        train_months=12,
        test_months=1,
        tc_bps=10.0,
    )

    assert isinstance(report, dict), f'Expected dict, got {type(report)}'
    assert "leakage_check" in report, 'Missing key: leakage_check'
    assert "n_wf_steps_checked" in report, 'Missing key: n_wf_steps_checked'
    assert "regime_table" in report, 'Missing key: regime_table'

    assert report["leakage_check"] == "passed", (
        f'Leakage check should pass: {report["leakage_check"]}'
    )
    assert report["n_wf_steps_checked"] > 0, (
        f'Should have checked > 0 steps, got {report["n_wf_steps_checked"]}'
    )
    assert isinstance(report["regime_table"], pd.DataFrame), (
        f'regime_table should be DataFrame'
    )

    print(f'  Leakage check:     {report["leakage_check"]}')
    print(f'  WF steps checked:  {report["n_wf_steps_checked"]}')
    print(f'  Regime table rows: {len(report["regime_table"])}')
    print('  PASSED')


# ======================================================================
# Main
# ======================================================================

if __name__ == '__main__':
    tests = [
        ("Leakage Pass on Clean Data", test_leakage_pass_clean_data),
        ("Leakage Fail on Tampered Timestamps", test_leakage_fail_tampered_timestamps),
        ("Leakage Fail on Overlapping Dates", test_leakage_fail_overlapping_dates),
        ("Alpha No-Lookahead (Clean)", test_alpha_no_lookahead_clean),
        ("Contamination-Free Check", test_contamination_free),
        ("Regime Walk-Forward (Synthetic)", test_regime_walkforward_synthetic),
        ("Cross-Regime Table", test_cross_regime_table),
        ("Full Audit Pipeline", test_full_audit_pipeline),
    ]

    print('=' * 60)
    print('  AUDIT ENGINE — SMOKE TESTS')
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

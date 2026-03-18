"""
Transaction Cost Model — Phase 9 Quadratic TC + Market Impact

Implements institutional-grade transaction cost modeling:
  1. **Quadratic TC**: λ * (Δw^T @ Σ_tc @ Δw)
  2. **Square-Root Impact Law**: Impact ~ σ * √(OrderSize / DailyVolume)
  3. **Liquidity Collapse Scenario**: Stress testing with 5x bid-ask, 0.5x volume

References:
- Almgren & Chriss (2001): "Optimal Execution of Portfolio Transactions"
- Grinold & Kahn (2000): "Active Portfolio Management" (Chapter 17)
- Kissell & Glantz (2003): "Optimal Trading Strategies"

Classes
-------
TransactionCostModel
    Quadratic TC with market impact and liquidity stress scenarios.

MarketImpactModel
    Square-root impact law calibrated to broker data.
"""

import numpy as np
import pandas as pd
import scipy.sparse as sp
import logging
from typing import Optional, Tuple

logger = logging.getLogger(__name__)


# ======================================================================
# Market Impact Model (Square-Root Law)
# ======================================================================

class MarketImpactModel:
    """
    Square-root market impact law.

    Impact = σ_i * √(|OrderSize_i| / DailyVolume_i) * ImpactCoeff

    The square-root law is empirically validated and captures:
      - Larger orders have greater impact (concave: √x grows slower than x)
      - High-volatility stocks have higher impact
      - Illiquid stocks (low volume) have higher impact

    Calibration:
        ImpactCoeff is calibrated to broker execution data.
        Typical range: 0.5 - 1.0 for equities.
        We use 0.7 as default (conservative).

    References:
    - Almgren, Thum, Hauptmann, Li (2005): "Direct Estimation of Equity Market Impact"
    - Kissell & Malamut (2006): "Algorithmic Decision-Making Framework"
    """

    DEFAULT_IMPACT_COEFF = 0.7  # Calibrated to IBKR data
    MIN_VOLUME_PARTICIPATION = 0.01  # 1% minimum (prevent div-by-zero)
    MAX_VOLUME_PARTICIPATION = 0.25  # 25% maximum (realistic limit)

    @staticmethod
    def compute_impact(
        order_sizes: np.ndarray,
        volatilities: np.ndarray,
        daily_volumes: np.ndarray,
        impact_coeff: float = DEFAULT_IMPACT_COEFF,
    ) -> np.ndarray:
        """
        Compute market impact for each asset.

        Parameters
        ----------
        order_sizes : np.ndarray
            Absolute order sizes (in shares or dollar notional).
        volatilities : np.ndarray
            Asset volatilities (annualized).
        daily_volumes : np.ndarray
            Average daily trading volumes (in shares or dollar notional).
        impact_coeff : float
            Impact coefficient (calibration parameter).

        Returns
        -------
        np.ndarray
            Market impact (in bps) for each asset.
        """
        # Volume participation rate
        participation = np.abs(order_sizes) / np.maximum(daily_volumes, 1e-12)
        participation = np.clip(
            participation,
            MarketImpactModel.MIN_VOLUME_PARTICIPATION,
            MarketImpactModel.MAX_VOLUME_PARTICIPATION,
        )

        # Square-root impact
        impact_bps = impact_coeff * volatilities * np.sqrt(participation) * 10000

        logger.debug(
            "Market impact: mean=%.2f bps  max=%.2f bps  avg_participation=%.2f%%",
            np.mean(impact_bps), np.max(impact_bps), np.mean(participation) * 100,
        )

        return impact_bps

    @staticmethod
    def liquidity_collapse_stress(
        daily_volumes: np.ndarray,
        stress_factor: float = 0.5,
    ) -> np.ndarray:
        """
        Apply liquidity collapse stress scenario.

        Parameters
        ----------
        daily_volumes : np.ndarray
            Normal daily trading volumes.
        stress_factor : float
            Volume multiplier (0.5 = halve volumes).

        Returns
        -------
        np.ndarray
            Stressed daily volumes.
        """
        stressed_volumes = daily_volumes * stress_factor

        logger.info(
            "Liquidity collapse: volumes reduced by %.1f%%",
            (1 - stress_factor) * 100,
        )

        return stressed_volumes


# ======================================================================
# Transaction Cost Model (Quadratic + Impact)
# ======================================================================

class TransactionCostModel:
    """
    Phase 9: Quadratic transaction cost model with market impact.

    Total TC = Linear TC + Quadratic TC + Market Impact

    Components:
      1. **Linear TC**: λ₁ * ||Δw||₁ (flat commission + bid-ask spread)
      2. **Quadratic TC**: λ₂ * Δw^T @ Σ_tc @ Δw (volatility-dependent TC)
      3. **Market Impact**: Σ Impact_i(Δw_i) from square-root law

    The quadratic term penalizes concentrated turnover in high-volatility assets,
    encouraging diversified rebalancing.

    The Σ_tc matrix is diagonal with σ_i² on the diagonal (volatility-scaled TC).
    Off-diagonal elements are zero (assumes independent impact across assets).

    Integration with CVXPY:
        tc_total = lambda_1 * cp.norm(delta_w, 1) +
                   lambda_2 * cp.quad_form(delta_w, Sigma_tc) +
                   cp.sum(impact_vec * cp.abs(delta_w))

    Liquidity Collapse Scenario:
        Stress test by:
          - Increasing bid-ask spreads by 5x (λ₁ *= 5)
          - Halving volume participation limits (volumes *= 0.5)
          - Re-running optimization with stressed parameters
    """

    # Default TC parameters (in bps)
    DEFAULT_LAMBDA_1 = 5.0  # Linear TC: ~5 bps (commission + spread)
    DEFAULT_LAMBDA_2 = 0.1  # Quadratic TC penalty weight

    # Liquidity collapse stress factors
    SPREAD_STRESS_FACTOR = 5.0  # 5x wider bid-ask spreads
    VOLUME_STRESS_FACTOR = 0.5  # Halve participation limits

    @staticmethod
    def build_sigma_tc(
        volatilities: np.ndarray,
        use_sparse: bool = True,
    ) -> np.ndarray:
        """
        Build Σ_tc matrix for quadratic TC term.

        Σ_tc = diag(σ₁², σ₂², ..., σ_N²)

        Volatility-scaled TC: higher volatility → higher TC sensitivity.

        Parameters
        ----------
        volatilities : np.ndarray
            Asset volatilities (annualized).
        use_sparse : bool
            If True, return scipy.sparse.csr_matrix.

        Returns
        -------
        np.ndarray or scipy.sparse.csr_matrix
            Σ_tc matrix (N × N).
        """
        n = len(volatilities)
        sigma_sq = volatilities ** 2

        if use_sparse:
            # Sparse diagonal matrix
            Sigma_tc = sp.diags(sigma_sq, format="csr")
            logger.debug("Built sparse Σ_tc: N=%d  nnz=%d", n, Sigma_tc.nnz)
        else:
            # Dense diagonal matrix
            Sigma_tc = np.diag(sigma_sq)

        return Sigma_tc

    @staticmethod
    def compute_tc_components(
        delta_w: np.ndarray,
        lambda_1: float,
        lambda_2: float,
        Sigma_tc: np.ndarray,
        impact_bps: Optional[np.ndarray] = None,
    ) -> dict:
        """
        Compute individual TC components for diagnostics.

        Parameters
        ----------
        delta_w : np.ndarray
            Position changes (new_w - old_w).
        lambda_1 : float
            Linear TC coefficient (bps).
        lambda_2 : float
            Quadratic TC penalty weight.
        Sigma_tc : np.ndarray
            Σ_tc matrix for quadratic TC.
        impact_bps : np.ndarray, optional
            Pre-computed market impact (bps). If None, impact = 0.

        Returns
        -------
        dict
            - tc_linear: Linear TC (bps)
            - tc_quadratic: Quadratic TC (bps)
            - tc_impact: Market impact (bps)
            - tc_total: Total TC (bps)
        """
        # Linear TC
        turnover = np.sum(np.abs(delta_w))
        tc_linear = lambda_1 * turnover

        # Quadratic TC
        if sp.issparse(Sigma_tc):
            quad = delta_w @ Sigma_tc @ delta_w
        else:
            quad = delta_w.T @ Sigma_tc @ delta_w
        tc_quadratic = lambda_2 * quad

        # Market impact
        if impact_bps is not None:
            tc_impact = np.sum(impact_bps * np.abs(delta_w))
        else:
            tc_impact = 0.0

        # Total TC
        tc_total = tc_linear + tc_quadratic + tc_impact

        logger.info(
            "TC Components: Linear=%.2f bps  Quadratic=%.2f bps  Impact=%.2f bps  Total=%.2f bps",
            tc_linear, tc_quadratic, tc_impact, tc_total,
        )

        return {
            "tc_linear": float(tc_linear),
            "tc_quadratic": float(tc_quadratic),
            "tc_impact": float(tc_impact),
            "tc_total": float(tc_total),
            "turnover": float(turnover),
        }

    @staticmethod
    def stress_test_liquidity_collapse(
        delta_w: np.ndarray,
        lambda_1: float,
        lambda_2: float,
        volatilities: np.ndarray,
        daily_volumes: np.ndarray,
        portfolio_value: float = 1e6,
    ) -> Tuple[dict, dict]:
        """
        Stress test transaction costs under liquidity collapse.

        Liquidity Collapse Scenario:
          - Bid-ask spreads widen 5x (λ₁ *= 5)
          - Volume participation limits halved (volumes *= 0.5)

        Parameters
        ----------
        delta_w : np.ndarray
            Position changes (new_w - old_w).
        lambda_1 : float
            Normal linear TC coefficient (bps).
        lambda_2 : float
            Quadratic TC penalty weight.
        volatilities : np.ndarray
            Asset volatilities.
        daily_volumes : np.ndarray
            Normal daily trading volumes (in shares).
        portfolio_value : float
            Portfolio dollar value (for order size calculation).

        Returns
        -------
        normal_tc : dict
            TC components under normal conditions.
        stressed_tc : dict
            TC components under liquidity collapse.
        """
        # Normal conditions
        Sigma_tc_normal = TransactionCostModel.build_sigma_tc(volatilities, use_sparse=False)

        order_sizes_normal = np.abs(delta_w) * portfolio_value
        impact_normal = MarketImpactModel.compute_impact(
            order_sizes_normal, volatilities, daily_volumes,
        )

        normal_tc = TransactionCostModel.compute_tc_components(
            delta_w, lambda_1, lambda_2, Sigma_tc_normal, impact_normal,
        )

        # Stressed conditions
        lambda_1_stressed = lambda_1 * TransactionCostModel.SPREAD_STRESS_FACTOR
        daily_volumes_stressed = MarketImpactModel.liquidity_collapse_stress(
            daily_volumes, TransactionCostModel.VOLUME_STRESS_FACTOR,
        )

        impact_stressed = MarketImpactModel.compute_impact(
            order_sizes_normal, volatilities, daily_volumes_stressed,
        )

        stressed_tc = TransactionCostModel.compute_tc_components(
            delta_w, lambda_1_stressed, lambda_2, Sigma_tc_normal, impact_stressed,
        )

        logger.warning(
            "Liquidity Collapse: TC increased from %.2f bps to %.2f bps (%.1f%%)",
            normal_tc["tc_total"], stressed_tc["tc_total"],
            (stressed_tc["tc_total"] / max(normal_tc["tc_total"], 1e-6) - 1) * 100,
        )

        return normal_tc, stressed_tc


# ======================================================================
# CVXPY Integration Helpers
# ======================================================================

def add_quadratic_tc_to_objective(
    delta_w_var,
    lambda_1: float,
    lambda_2: float,
    Sigma_tc,
    impact_coeffs: Optional[np.ndarray] = None,
):
    """
    Add quadratic TC and impact to CVXPY objective function.

    Usage in optimizer:
        import cvxpy as cp

        # Decision variables
        w = cp.Variable(n)
        delta_w = w - w_prev

        # Objective with TC
        expected_return = mu @ w
        risk_penalty = gamma * cp.quad_form(w, Sigma)
        tc_penalty = add_quadratic_tc_to_objective(
            delta_w, lambda_1, lambda_2, Sigma_tc, impact_coeffs,
        )

        objective = cp.Maximize(expected_return - risk_penalty - tc_penalty)

    Parameters
    ----------
    delta_w_var : cp.Variable
        CVXPY variable for position changes (w - w_prev).
    lambda_1 : float
        Linear TC coefficient (bps, scaled to match objective units).
    lambda_2 : float
        Quadratic TC penalty weight.
    Sigma_tc : np.ndarray or scipy.sparse.csr_matrix
        Σ_tc matrix for quadratic TC.
    impact_coeffs : np.ndarray, optional
        Pre-computed impact coefficients for each asset.
        If provided, adds cp.sum(impact_coeffs * cp.abs(delta_w)).

    Returns
    -------
    cp.Expression
        TC penalty term (linear + quadratic + impact).
    """
    import cvxpy as cp

    # Linear TC
    tc_linear = lambda_1 * cp.norm(delta_w_var, 1)

    # Quadratic TC
    if sp.issparse(Sigma_tc):
        # Sparse quadratic form
        tc_quadratic = lambda_2 * cp.quad_form(delta_w_var, Sigma_tc)
    else:
        # Dense quadratic form
        tc_quadratic = lambda_2 * cp.quad_form(delta_w_var, Sigma_tc)

    # Market impact (if coefficients provided)
    if impact_coeffs is not None:
        tc_impact = cp.sum(cp.multiply(impact_coeffs, cp.abs(delta_w_var)))
    else:
        tc_impact = 0.0

    tc_total = tc_linear + tc_quadratic + tc_impact

    return tc_total


# ======================================================================
# Example Usage
# ======================================================================

if __name__ == "__main__":
    """
    Example: Compute transaction costs for a rebalancing trade.
    """
    # Setup
    n_assets = 50
    portfolio_value = 1e6  # $1M

    # Asset characteristics
    volatilities = np.random.uniform(0.15, 0.40, n_assets)  # 15-40% annualized vol
    daily_volumes = np.random.uniform(1e5, 1e7, n_assets)  # $100k - $10M daily volume

    # Position changes (random rebalancing)
    delta_w = np.random.uniform(-0.05, 0.05, n_assets)  # +/- 5% position changes

    # TC parameters
    lambda_1 = 5.0  # 5 bps linear
    lambda_2 = 0.1  # Quadratic penalty

    # Build Σ_tc
    Sigma_tc = TransactionCostModel.build_sigma_tc(volatilities, use_sparse=True)

    # Compute market impact
    order_sizes = np.abs(delta_w) * portfolio_value
    impact_bps = MarketImpactModel.compute_impact(order_sizes, volatilities, daily_volumes)

    # Compute TC components
    tc_normal = TransactionCostModel.compute_tc_components(
        delta_w, lambda_1, lambda_2, Sigma_tc.toarray(), impact_bps,
    )

    print(f"Normal TC: {tc_normal['tc_total']:.2f} bps")
    print(f"  Linear: {tc_normal['tc_linear']:.2f} bps")
    print(f"  Quadratic: {tc_normal['tc_quadratic']:.2f} bps")
    print(f"  Impact: {tc_normal['tc_impact']:.2f} bps")

    # Stress test: Liquidity collapse
    normal_tc, stressed_tc = TransactionCostModel.stress_test_liquidity_collapse(
        delta_w, lambda_1, lambda_2, volatilities, daily_volumes, portfolio_value,
    )

    print(f"\nLiquidity Collapse Stress:")
    print(f"  Normal TC: {normal_tc['tc_total']:.2f} bps")
    print(f"  Stressed TC: {stressed_tc['tc_total']:.2f} bps")
    print(f"  Increase: {(stressed_tc['tc_total'] - normal_tc['tc_total']):.2f} bps")

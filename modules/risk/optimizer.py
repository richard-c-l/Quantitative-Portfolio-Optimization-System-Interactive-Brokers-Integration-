import numpy as np
import pandas as pd
import cvxpy as cp
from sklearn.covariance import LedoitWolf
from config.settings import Settings
from typing import Optional
import logging
from modules.utils.exceptions import DataIntegrityError

logger = logging.getLogger(__name__)


class InstitutionalOptimizer:
    """
    Single-pass convex portfolio optimiser — Phase 3.

    Every allocation decision — position sizing, risk budgeting, turnover
    control, beta targeting, sector balance, and liquidity capacity — is
    resolved in one CVXPY solve.  The solver output IS the final portfolio;
    no post-hoc clipping, rescaling, or trade filtering is applied.

    Objective (concave => DCP-compliant maximisation):

        maximise   w^T mu
                 - gamma         * ||L^T w||_2^2          (risk)
                 - kappa_linear  * ||w - w_prev||_1        (linear TC)
                 - kappa_impact  * sum(|w_i - w_prev_i|^1.5)  (market impact)
                 - lambda_sector * ||M w - b_sector||_2^2  (sector penalty)
                 - lambda_beta   * (beta^T w - 1)^2        (beta penalty)

    Hard constraints (all affine — no post-hoc clipping):

        w >= 0                                  long-only
        w_i <= w_max           forall i         position cap
        1^T w <= 1                              budget
        |Dw_i| * AUM <= pct * ADV_i  forall i   liquidity / capacity

    DCP proof
    ---------
    - w^T mu                            : affine
    - ||L^T w||_2^2                     : convex (sum_squares of affine)
    - ||w - w_prev||_1                  : convex (norm of affine)
    - sum(|w_i - w_prev_i|^1.5)        : convex (power(abs(affine), 1.5))
    - ||M w - b||_2^2                   : convex (sum_squares of affine)
    - (beta^T w - 1)^2                  : convex (square of affine)
    - Maximise(affine - convex_terms)   : concave => DCP-compliant
    - All constraints are affine        : DCP-compliant
    """

    # ── Tuneable Defaults ─────────────────────────────────────────────
    DEFAULT_GAMMA = 1.0           # risk aversion
    DEFAULT_KAPPA_LINEAR = 0.003  # linear TC penalty
    DEFAULT_KAPPA_IMPACT = 0.002  # power-law market impact penalty
    DEFAULT_IMPACT_POWER = 1.5    # market impact exponent
    DEFAULT_LAMBDA_SECTOR = 5.0   # soft sector penalty
    DEFAULT_LAMBDA_BETA = 10.0    # soft beta penalty
    DEFAULT_MAX_WEIGHT = 0.05     # per-asset cap
    DEFAULT_N_FACTORS = 5         # statistical factors for covariance
    DEFAULT_PARTICIPATION = 0.05  # max 5% of ADV per rebalance
    DEFAULT_AUM = 25_000.0        # default AUM for capacity constraint

    # ── Solver Configuration ──────────────────────────────────────────
    _SCS_MAX_ITERS = 10_000
    _SCS_EPS_TIGHT = 1e-9
    _SCS_EPS_LOOSE = 1e-7

    # ==================================================================
    #  HELPERS
    # ==================================================================

    @staticmethod
    def _compute_betas(
        returns: pd.DataFrame,
        market_returns: pd.Series,
        window: int = 252,
    ) -> pd.Series:
        """
        Trailing-window OLS betas vs the market benchmark.

            beta_i = Cov(r_i, r_m) / Var(r_m)

        Clipped to [0.1, 3.0]; NaN filled to 1.0.
        """
        common_idx = returns.index.intersection(market_returns.index)
        if len(common_idx) < 63:
            logger.warning(
                "Beta estimation: %d obs (<63); defaulting all betas to 1.0",
                len(common_idx),
            )
            return pd.Series(1.0, index=returns.columns)

        common_idx = common_idx[-window:]
        R = returns.loc[common_idx]
        Rm = market_returns.loc[common_idx]

        var_m = Rm.var()
        if var_m < 1e-12:
            return pd.Series(1.0, index=returns.columns)

        R_dm = R.subtract(R.mean())
        Rm_dm = Rm - Rm.mean()
        cov_im = R_dm.multiply(Rm_dm, axis=0).mean()
        return (cov_im / var_m).clip(lower=0.1, upper=3.0).fillna(1.0)

    @staticmethod
    def _benchmark_sector_weights(
        tickers: list,
        sector_map: dict,
    ) -> dict:
        """Equal-weight benchmark sector allocations for the universe."""
        n = len(tickers)
        counts = {}
        for t in tickers:
            s = sector_map.get(str(t), "Other")
            counts[s] = counts.get(s, 0) + 1
        return {s: c / n for s, c in counts.items()}

    @staticmethod
    def _estimate_covariance(
        returns: pd.DataFrame,
        n_factors: int = 5,
    ) -> np.ndarray:
        """
        LW shrinkage -> eigendecompose -> low-rank systematic
        + diagonal idiosyncratic.  Returns N x N PD matrix.
        """
        R = returns.fillna(0).values
        T, N = R.shape

        lw = LedoitWolf().fit(R)
        Sigma_lw = lw.covariance_

        evals, evecs = np.linalg.eigh(Sigma_lw)
        evals = evals[::-1]
        evecs = evecs[:, ::-1]

        k = min(n_factors, N)
        B = evecs[:, :k]
        Sigma_sys = B @ np.diag(evals[:k]) @ B.T

        idio = np.maximum(np.diag(Sigma_lw) - np.diag(Sigma_sys), 1e-10)
        Sigma = Sigma_sys + np.diag(idio)

        Sigma = (Sigma + Sigma.T) / 2
        if np.linalg.eigvalsh(Sigma).min() < 1e-10:
            Sigma += np.eye(N) * 1e-10

        logger.info(
            "Covariance: N=%d, k=%d, LW_shrinkage=%.4f, explained=%.1f%%",
            N, k, lw.shrinkage_,
            100 * evals[:k].sum() / max(evals.sum(), 1e-12),
        )
        return Sigma

    @staticmethod
    def _safe_cholesky(Sigma: np.ndarray) -> np.ndarray:
        """
        Cholesky with progressive ridge regularisation.
        Returns lower-triangular L such that Sigma = L L^T.

        The Cholesky form lets us express w^T Sigma w = ||L^T w||_2^2
        which CVXPY recognises as convex without a PSD check on Sigma.
        """
        Sigma = (Sigma + Sigma.T) / 2
        N = Sigma.shape[0]
        for ridge in (0.0, 1e-10, 1e-8, 1e-6):
            try:
                return np.linalg.cholesky(Sigma + ridge * np.eye(N))
            except np.linalg.LinAlgError:
                continue
        # Eigenvalue floor as last resort
        vals, vecs = np.linalg.eigh(Sigma)
        vals = np.maximum(vals, 1e-6)
        fixed = vecs @ np.diag(vals) @ vecs.T
        return np.linalg.cholesky((fixed + fixed.T) / 2)

    @staticmethod
    def _build_sector_matrix(
        tickers: list,
        sector_map: dict,
        bench_sw: dict,
    ) -> tuple:
        """
        Build the sector deviation matrix M and target vector b such that
        the sector penalty is  lambda * ||M @ w - b||_2^2.

        M is (n_sectors x n_assets), b is (n_sectors,).
        Row s of M is the indicator mask for sector s;
        b[s] is the benchmark weight for sector s.
        """
        ticker_sectors = [sector_map.get(str(t), "Other") for t in tickers]
        sectors = sorted(bench_sw.keys())
        n_sectors = len(sectors)
        n = len(tickers)

        M = np.zeros((n_sectors, n), dtype=np.float64)
        b = np.zeros(n_sectors, dtype=np.float64)

        for row, sector in enumerate(sectors):
            for col, ts in enumerate(ticker_sectors):
                if ts == sector:
                    M[row, col] = 1.0
            b[row] = bench_sw[sector]

        return M, b, sectors

    @staticmethod
    def _attempt_solve(
        prob: cp.Problem,
        max_iters: int,
        eps: float,
    ) -> str:
        """Single CVXPY solve attempt.  Returns problem status string."""
        try:
            prob.solve(
                solver=cp.SCS,
                max_iters=max_iters,
                eps=eps,
                verbose=False,
                warm_start=True,
            )
        except cp.SolverError as e:
            logger.warning("SCS solver error: %s", e)
            return "solver_error"
        return prob.status

    @staticmethod
    def _log_diagnostics(
        w: np.ndarray,
        mu: np.ndarray,
        Sigma: np.ndarray,
        beta: np.ndarray,
        M_sector: np.ndarray,
        b_sector: np.ndarray,
        sector_names: list,
        gamma: float,
        kappa_linear: float,
        kappa_impact: float,
        w_prev: Optional[np.ndarray],
        status: str,
        obj_value: float,
    ) -> None:
        """Post-solve portfolio diagnostics."""
        port_ret = float(mu @ w)
        port_risk = float(gamma * w @ Sigma @ w)
        port_beta = float(beta @ w)
        total_w = float(w.sum())
        n_active = int(np.sum(w > 1e-6))

        turnover = float(np.abs(w - w_prev).sum()) if w_prev is not None else 0.0
        linear_cost = kappa_linear * turnover
        dw = np.abs(w - w_prev) if w_prev is not None else np.zeros_like(w)
        impact_cost = kappa_impact * float(np.sum(np.power(dw, 1.5)))

        sector_dev = M_sector @ w - b_sector
        max_sector_dev = float(np.max(np.abs(sector_dev)))
        rms_sector_dev = float(np.sqrt(np.mean(sector_dev ** 2)))

        logger.info(
            "Optimizer [%s] obj=%.8f\n"
            "  E[R]=%.8f  Risk=%.8f  LinearTC=%.8f  ImpactTC=%.8f\n"
            "  Beta=%.4f  Sum(w)=%.4f  Active=%d/%d\n"
            "  Turnover=%.4f  MaxSectorDev=%.4f  RmsSectorDev=%.4f",
            status, obj_value,
            port_ret, port_risk, linear_cost, impact_cost,
            port_beta, total_w, n_active, len(w),
            turnover, max_sector_dev, rms_sector_dev,
        )

        # Additional solver diagnostics
        logger.info(
            f"Solver status: {status}, "
            f"objective_value={obj_value:.6f}"
        )

    # ==================================================================
    #  PUBLIC INTERFACE
    # ==================================================================

    @staticmethod
    def optimize(
        mu: pd.Series,
        returns: pd.DataFrame,
        market_returns: pd.Series,
        Sigma: np.ndarray = None,
        w_prev: pd.Series = None,
        sector_map: dict = None,
        adv: pd.Series = None,
        aum: float = None,
        gamma: float = None,
        kappa_linear: float = None,
        kappa_impact: float = None,
        lambda_sector: float = None,
        lambda_beta: float = None,
        max_weight: float = None,
        participation_limit: float = None,
        n_factors: int = None,
    ) -> pd.Series:
        """
        Solve the unified convex programme.

        Parameters
        ----------
        mu : pd.Series
            Expected returns per asset (ticker-indexed).
        returns : pd.DataFrame
            Daily return matrix (dates x tickers).
        market_returns : pd.Series
            Benchmark daily returns for beta computation.
        Sigma : np.ndarray, optional
            Pre-computed N x N PSD covariance.
        w_prev : pd.Series, optional
            Previous-period weights.  When *None* the turnover and
            impact penalties are omitted and capacity constraints
            are inactive.
        sector_map : dict, optional
            Ticker -> sector.  Defaults to Settings.SECTOR_MAP.
        adv : pd.Series, optional
            Average daily volume in dollars per asset (ticker-indexed).
            When provided, activates the capacity constraint:
                |Dw_i| * AUM  <=  participation_limit * ADV_i
        aum : float, optional
            Portfolio AUM in dollars.  Defaults to DEFAULT_AUM.
        gamma : float
            Risk-aversion (default 1.0).
        kappa_linear : float
            Linear TC penalty coefficient (default 0.003).
        kappa_impact : float
            Power-law market impact coefficient (default 0.002).
        lambda_sector : float
            Quadratic sector deviation penalty (default 5.0).
        lambda_beta : float
            Quadratic beta deviation penalty (default 10.0).
        max_weight : float
            Per-asset hard cap (default 0.05).
        participation_limit : float
            Max fraction of ADV consumed per rebalance (default 0.05).
        n_factors : int
            Statistical factors for covariance (default 5).

        Returns
        -------
        pd.Series
            Optimal weights.  All bounds are enforced within the CVXPY
            problem — no post-hoc clipping is applied.
        """
        cls = InstitutionalOptimizer

        # ── Apply defaults ────────────────────────────────────────
        gamma = gamma if gamma is not None else cls.DEFAULT_GAMMA
        kappa_linear = kappa_linear if kappa_linear is not None else cls.DEFAULT_KAPPA_LINEAR
        kappa_impact = kappa_impact if kappa_impact is not None else cls.DEFAULT_KAPPA_IMPACT
        lambda_sector = lambda_sector if lambda_sector is not None else cls.DEFAULT_LAMBDA_SECTOR
        lambda_beta = lambda_beta if lambda_beta is not None else cls.DEFAULT_LAMBDA_BETA
        max_weight = max_weight if max_weight is not None else cls.DEFAULT_MAX_WEIGHT
        participation_limit = (
            participation_limit if participation_limit is not None
            else cls.DEFAULT_PARTICIPATION
        )
        aum = aum if aum is not None else cls.DEFAULT_AUM
        n_factors = n_factors if n_factors is not None else cls.DEFAULT_N_FACTORS
        sector_map = sector_map if sector_map is not None else Settings.SECTOR_MAP

        tickers = mu.index.tolist()
        n = len(tickers)
        mu_vals = mu.values.astype(np.float64)

        # ── Covariance -> Cholesky ────────────────────────────────
        if Sigma is None:
            ret_aligned = returns.reindex(columns=tickers).fillna(0)
            Sigma = cls._estimate_covariance(ret_aligned, n_factors)

        L = cls._safe_cholesky(Sigma)

        # ── Betas ─────────────────────────────────────────────────
        beta_vec = (
            cls._compute_betas(returns, market_returns)
            .reindex(tickers)
            .fillna(1.0)
            .values
            .astype(np.float64)
        )

        # ── Sector deviation matrix & benchmark weights ───────────
        bench_sw = cls._benchmark_sector_weights(tickers, sector_map)
        M_sector, b_sector, sector_names = cls._build_sector_matrix(
            tickers, sector_map, bench_sw,
        )

        # ── Previous weights ──────────────────────────────────────
        if w_prev is not None:
            w_prev_vals = (
                w_prev.reindex(tickers).fillna(0.0).values.astype(np.float64)
            )
        else:
            w_prev_vals = None

        # ── ADV-based capacity upper bounds on |Δw| ───────────────
        # |Δw_i| * AUM <= participation_limit * ADV_i
        # => |Δw_i| <= participation_limit * ADV_i / AUM
        capacity_bounds = None
        if adv is not None and w_prev_vals is not None:
            adv_aligned = adv.reindex(tickers).fillna(0.0).values.astype(np.float64)
            # Guard: where ADV is zero/missing, set generous bound (no constraint)
            with np.errstate(divide="ignore", invalid="ignore"):
                raw_bounds = participation_limit * adv_aligned / aum
            raw_bounds = np.where(
                np.isfinite(raw_bounds) & (adv_aligned > 0),
                raw_bounds,
                max_weight,  # effectively unconstrained for illiquid names
            )
            capacity_bounds = np.clip(raw_bounds, 1e-6, 1.0)

        # ==============================================================
        #  BUILD CVXPY PROBLEM
        # ==============================================================

        w = cp.Variable(n, nonneg=True, name="w")

        # ── Term 1: expected return (affine) ──────────────────────
        ret_term = mu_vals @ w

        # ── Term 2: risk penalty via Cholesky ─────────────────────
        #   w^T Sigma w = ||L^T w||_2^2   (convex: sum_squares of affine)
        risk_term = gamma * cp.sum_squares(L.T @ w)

        # ── Term 3+4: transaction cost  (linear + power-law impact) ──
        #
        #   Linear:  kappa_linear * ||w - w_prev||_1
        #            convex (norm of affine)
        #
        #   Impact:  kappa_impact * sum_i( |w_i - w_prev_i|^1.5 )
        #            convex (power(abs(affine), 1.5), exponent in (1,inf))
        #
        #   Combined models:  Cost_i = c1*|Δw_i| + c2*|Δw_i|^1.5
        #   The power-law term captures the concavity of market-impact
        #   (Kyle 1985, Almgren-Chriss 2001): large trades move the
        #   market super-linearly.
        if w_prev_vals is not None:
            dw_abs = cp.abs(w - w_prev_vals)
            tc_linear = kappa_linear * cp.norm1(w - w_prev_vals)
            tc_impact = kappa_impact * cp.sum(cp.power(dw_abs, 1.5))
        else:
            tc_linear = 0.0
            tc_impact = 0.0

        # ── Term 5: soft sector penalty ───────────────────────────
        #   -lambda_sector * ||M @ w - b||_2^2
        #   Quadratic penalty on sector weight deviations from benchmark.
        #   Replaces hard ±delta bands: the optimizer can violate sector
        #   targets when alpha is sufficiently strong, paying a smooth
        #   quadratic cost rather than hitting an infeasible wall.
        sector_penalty = lambda_sector * cp.sum_squares(M_sector @ w - b_sector)

        # ── Term 6: soft beta penalty ─────────────────────────────
        #   -lambda_beta * (beta^T w - 1)^2
        #   Replaces the hard beta=1 equality and 3-level cascade.
        #   The optimizer continuously trades off alpha capture vs
        #   beta deviation, avoiding infeasibility from conflicting
        #   constraints.
        beta_penalty = lambda_beta * cp.square(beta_vec @ w - 1.0)

        # ── Assemble objective (maximise concave) ─────────────────
        objective = cp.Maximize(
            ret_term
            - risk_term
            - tc_linear
            - tc_impact
            - sector_penalty
            - beta_penalty
        )

        # ── Hard constraints (all affine — no post-hoc clipping) ──
        constraints = [
            w <= max_weight,          # position cap  (w >= 0 via nonneg=True)
            cp.sum(w) <= 1.0,         # budget
        ]

        # ── Capacity constraint: |Δw_i| <= capacity_bound_i ───────
        #   Equivalent to:  -cap_i <= w_i - w_prev_i <= cap_i
        #   Both are affine inequalities => DCP-compliant.
        if capacity_bounds is not None:
            constraints.append(w - w_prev_vals <= capacity_bounds)
            constraints.append(w_prev_vals - w <= capacity_bounds)

        # ==============================================================
        #  SOLVE  (two-pass: tight then loose tolerance)
        # ==============================================================

        prob = cp.Problem(objective, constraints)

        status = cls._attempt_solve(prob, cls._SCS_MAX_ITERS, cls._SCS_EPS_TIGHT)

        # STRICT VALIDATION: Reject OPTIMAL_INACCURATE if constraints critical
        if status == cp.OPTIMAL_INACCURATE:
            logger.warning("First pass returned OPTIMAL_INACCURATE (tight tolerance failed)")

            # Check if constraint violations acceptable
            if w.value is not None:
                weight_sum = np.sum(np.maximum(w.value, 0.0))
                if abs(weight_sum - 1.0) > 0.01:  # 1% budget violation threshold
                    logger.warning(
                        f"Budget constraint violated by {abs(weight_sum - 1.0):.2%}, "
                        "attempting loose tolerance solve"
                    )
                    status = cls._attempt_solve(prob, cls._SCS_MAX_ITERS, cls._SCS_EPS_LOOSE)
                else:
                    logger.info("OPTIMAL_INACCURATE accepted (constraints satisfied)")
            else:
                # w.value is None → retry
                status = cls._attempt_solve(prob, cls._SCS_MAX_ITERS, cls._SCS_EPS_LOOSE)

        elif status == cp.OPTIMAL:
            logger.info("Optimization converged to OPTIMAL status")
        else:
            # Infeasible, unbounded, or solver error → retry with loose tolerance
            logger.warning(f"First pass failed with status={status}, retrying with loose tolerance")
            status = cls._attempt_solve(prob, cls._SCS_MAX_ITERS, cls._SCS_EPS_LOOSE)

        if status in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE) and w.value is not None:
            w_out = np.maximum(w.value, 0.0)  # clamp numerical noise only

            # POST-SOLVE CONSTRAINT VALIDATION
            violations = []

            # Budget constraint
            weight_sum = np.sum(w_out)
            if abs(weight_sum - 1.0) > 1e-4:
                violations.append(
                    f"Budget violation: Σw = {weight_sum:.6f} (expected 1.0)"
                )

            # Position caps
            max_weight_actual = np.max(w_out)
            if max_weight_actual > max_weight + 1e-4:
                violations.append(
                    f"Position cap violation: max(w) = {max_weight_actual:.4f} > {max_weight}"
                )

            # Non-negativity
            min_weight = np.min(w_out)
            if min_weight < -1e-6:
                violations.append(
                    f"Non-negativity violation: min(w) = {min_weight:.6f}"
                )

            # Objective value validity
            if not np.isfinite(prob.value):
                violations.append(
                    f"Objective value not finite: {prob.value}"
                )

            if violations:
                logger.critical(
                    f"Optimizer constraint violations detected:\n" +
                    "\n".join(f"  - {v}" for v in violations)
                )
                # Fallback on violations
                logger.critical("Using equal-weight fallback due to constraint violations")
                return pd.Series(1.0 / n, index=tickers)

            # Validation passed
            cls._log_diagnostics(
                w_out, mu_vals, Sigma, beta_vec,
                M_sector, b_sector, sector_names,
                gamma, kappa_linear, kappa_impact, w_prev_vals,
                status, prob.value,
            )
            return pd.Series(w_out, index=tickers)

        # ── Fallback: equal weight ────────────────────────────────
        logger.critical(
            "All solver attempts failed (status=%s). "
            "Returning equal-weight portfolio.",
            status,
        )
        return pd.Series(1.0 / n, index=tickers)


# ======================================================================
# RegimeAwareOptimizer — Phase 2
#
# Upgrades over InstitutionalOptimizer (Phase 3):
#   1. Asset-specific market impact with effective ADV
#   2. Dynamic beta penalty + macro-regime beta target
#   3. Nested walk-forward hyperparameter CV + vol-scaled γ
# ======================================================================

class RegimeAwareOptimizer:
    """
    Regime-aware portfolio optimizer with non-uniform liquidity modelling,
    macro-adaptive beta targeting, and volatility-scaled risk aversion.

    Upgrades over ``InstitutionalOptimizer``:

    1. **Asset-Specific Market Impact**

       Per-asset impact coefficients from the Almgren-Chriss model::

           κ_i = c_base · σ_i · √(AUM / ADV_eff_i)

       where ``ADV_eff_i = ADV_i · exp(−k · σ_market)`` captures
       liquidity evaporation during stress (higher market vol →
       smaller effective ADV → costlier to trade).

       DCP: ``Σ_i κ_i · |Δw_i|^{1.5}`` — convex (constant × power
       of abs of affine, exponent in (1, ∞)).

    2. **Dynamic Beta & Sector Penalties**

       - λ_beta calibrated so marginal alpha ≈ marginal beta cost
         at the target deviation δ::

             λ_beta = median(|μ|) / (2 · δ · median(|β|))

       - Target beta adapts to the macro regime::

             β_target = f(regime_scale)   [0.3, 1.2] → [0.65, 1.15]

       - Sector penalty retained as soft quadratic (Phase 3).

    3. **Nested Walk-Forward Hyperparameters**

       - Risk scales inversely with market vol::

             γ_t = γ_base · (target_vol / σ_market_t)

       - Nested time-series CV calibrates (γ_base, κ_base) by
         grid-searching candidate values and evaluating OOS Sharpe
         on monthly hold-out periods.

    DCP Proof
    ---------
    - ``w^T μ``                                    : affine
    - ``γ · ||L^T w||₂²``                         : convex (sum_squares)
    - ``κ_lin · ||w − w_prev||₁``                 : convex (norm of affine)
    - ``Σ_i κ_i · |w_i − w_prev_i|^{1.5}``       : convex (multiply(const, power(abs, 1.5)))
    - ``λ_sec · ||Mw − b||₂²``                    : convex (sum_squares)
    - ``λ_beta · (β^T w − β_target)²``            : convex (square of affine)
    - Maximise(affine − convex_terms)              : concave → DCP OK
    - All constraints are affine                   : DCP OK
    """

    # ── Tuneable Defaults ────────────────────────────────────────────
    DEFAULT_GAMMA_BASE = 1.0           # base risk aversion (before vol-scaling)
    DEFAULT_KAPPA_LINEAR = 0.003       # linear TC penalty
    DEFAULT_IMPACT_BASE = 0.01         # base market impact coefficient c
    DEFAULT_LAMBDA_SECTOR = 5.0        # soft sector penalty
    DEFAULT_MAX_WEIGHT = 0.05          # per-asset cap
    DEFAULT_N_FACTORS = 5              # statistical factors for covariance
    DEFAULT_PARTICIPATION = 0.05       # max % of ADV per rebalance
    DEFAULT_AUM = 25_000.0             # portfolio AUM ($)

    # ── Component 1: Market Impact ───────────────────────────────────
    DEFAULT_LIQUIDITY_DECAY = 2.0      # k in ADV_eff = ADV · exp(−k · σ_mkt)

    # ── Component 2: Dynamic Beta ────────────────────────────────────
    DEFAULT_BETA_TOLERANCE = 0.10      # δ for λ_beta calibration
    BETA_TARGET_FLOOR = 0.65           # min β_target (defensive regime)
    BETA_TARGET_CEIL = 1.15            # max β_target (aggressive regime)
    REGIME_FLOOR = 0.30                # Settings.MACRO_EXPOSURE_MIN
    REGIME_CEIL = 1.20                 # Settings.MACRO_EXPOSURE_MAX

    # ── Component 3: Vol-Scaled Gamma ────────────────────────────────
    DEFAULT_TARGET_VOL = 0.15          # annualised target portfolio vol

    # ── Nested CV ────────────────────────────────────────────────────
    GAMMA_GRID = [0.3, 0.5, 1.0, 2.0, 5.0]
    KAPPA_GRID = [0.001, 0.003, 0.005, 0.01]
    CV_MIN_TRAIN_MONTHS = 12

    # ── Solver Configuration ─────────────────────────────────────────
    _SCS_MAX_ITERS = 10_000
    _SCS_EPS_TIGHT = 1e-9
    _SCS_EPS_LOOSE = 1e-7

    # ==================================================================
    #  COMPONENT 1: Asset-Specific Market Impact
    # ==================================================================

    @staticmethod
    def _market_vol_annualized(
        market_returns: pd.Series,
        as_of: pd.Timestamp = None,
        window: int = 63,
    ) -> float:
        """
        Trailing annualised market volatility.

        Parameters
        ----------
        market_returns : pd.Series
            Daily benchmark returns.
        as_of : pd.Timestamp, optional
            Compute vol up to this date (for walk-forward safety).
        window : int
            Lookback in trading days (default 63 ≈ 3 months).

        Returns
        -------
        float
            Annualised volatility.
        """
        if as_of is not None:
            mr = market_returns.loc[market_returns.index <= as_of]
        else:
            mr = market_returns
        n = min(window, len(mr))
        if n < 5:
            return 0.15  # fallback
        return float(mr.iloc[-n:].std() * np.sqrt(252))

    @staticmethod
    def _effective_adv(
        adv: pd.Series,
        tickers: list,
        sigma_mkt_ann: float,
        liquidity_decay: float,
    ) -> np.ndarray:
        """
        Effective ADV with volatility-based liquidity decay.

            ADV_eff_i = ADV_i · exp(−k · σ_market_ann)

        During high-vol regimes, effective ADV shrinks — modelling
        the empirical observation that liquidity evaporates during
        market stress (bid-ask spreads widen, depth thins).

        Returns
        -------
        np.ndarray
            Effective ADV per asset (floored at $1).
        """
        adv_vals = adv.reindex(tickers).fillna(0.0).values.astype(np.float64)
        decay = np.exp(-liquidity_decay * sigma_mkt_ann)
        return np.maximum(adv_vals * decay, 1.0)

    @staticmethod
    def _asset_impact_coefficients(
        returns: pd.DataFrame,
        tickers: list,
        adv_eff: np.ndarray,
        aum: float,
        impact_base: float,
    ) -> np.ndarray:
        """
        Per-asset market impact coefficients from Almgren-Chriss.

        The total cost of trading asset i in weight-space units::

            Cost_i / AUM = c · σ_i · √(AUM / ADV_eff_i) · |Δw_i|^{1.5}

        So the per-asset coefficient is::

            κ_i = c_base · σ_i · √(AUM / ADV_eff_i)

        Returns
        -------
        np.ndarray
            Impact coefficients (one per asset).
        """
        vol_window = min(63, len(returns))
        asset_vol = returns.iloc[-vol_window:].std()
        asset_vol.index = asset_vol.index.astype(str)
        vol_med = float(asset_vol.median())
        sigma_i = asset_vol.reindex(tickers).fillna(vol_med).values

        with np.errstate(divide="ignore", invalid="ignore"):
            coeffs = impact_base * sigma_i * np.sqrt(aum / adv_eff)

        fallback = impact_base * vol_med
        coeffs = np.where(np.isfinite(coeffs), coeffs, fallback)
        return np.maximum(coeffs, 1e-10)

    # ==================================================================
    #  COMPONENT 2: Dynamic Beta & Sector Penalties
    # ==================================================================

    @staticmethod
    def _beta_target_from_regime(regime_scale: float) -> float:
        """
        Map macro regime exposure to target portfolio beta.

            regime_scale ∈ [0.3, 1.2]  →  β_target ∈ [0.65, 1.15]

        Defensive regimes (low scale) target lower beta, reducing
        systematic drawdown risk.  Aggressive regimes target higher
        beta, capturing the equity risk premium.
        """
        cls = RegimeAwareOptimizer
        t = (regime_scale - cls.REGIME_FLOOR) / (cls.REGIME_CEIL - cls.REGIME_FLOOR)
        t = float(np.clip(t, 0.0, 1.0))
        return cls.BETA_TARGET_FLOOR + t * (cls.BETA_TARGET_CEIL - cls.BETA_TARGET_FLOOR)

    @staticmethod
    def _calibrate_lambda_beta(
        mu: np.ndarray,
        beta_vec: np.ndarray,
        beta_tolerance: float,
    ) -> float:
        """
        Dynamic λ_beta: marginal alpha gain ≈ marginal beta penalty.

        At the optimum, the first-order condition for the beta penalty::

            ∂(λ · (β^T w − β_t)²) / ∂w_i = 2λ · (β^T w − β_t) · β_i

        Setting marginal beta cost equal to the typical alpha signal
        at the target deviation δ::

            λ_beta = median(|μ|) / (2 · δ · median(|β|))

        Returns
        -------
        float
            Calibrated λ_beta (floored at 0.1).
        """
        med_mu = float(np.median(np.abs(mu)))
        med_beta = float(np.median(np.abs(beta_vec)))

        if med_beta < 1e-10 or beta_tolerance < 1e-10 or med_mu < 1e-14:
            return 1.0  # safe default when alpha is negligible

        lam = med_mu / (2.0 * beta_tolerance * med_beta)
        return max(float(lam), 1e-3)

    # ==================================================================
    #  COMPONENT 3: Vol-Scaled Risk Aversion
    # ==================================================================

    @staticmethod
    def _vol_scaled_gamma(
        gamma_base: float,
        target_vol: float,
        sigma_mkt_ann: float,
    ) -> float:
        """
        Risk aversion scaled inversely with market volatility.

            γ_t = γ_base · (target_vol / σ_market_t)

        When market vol rises above target, γ decreases.  Since the
        covariance matrix Σ inflates proportionally, the effective
        risk budget (portfolio tracking error) stays approximately
        constant at ``target_vol``.

        Returns
        -------
        float
            Scaled risk aversion (floored at 0.01).
        """
        if sigma_mkt_ann < 1e-10:
            return gamma_base
        return max(float(gamma_base * target_vol / sigma_mkt_ann), 0.01)

    # ==================================================================
    #  NESTED WALK-FORWARD HYPERPARAMETER CALIBRATION
    # ==================================================================

    @classmethod
    def calibrate_hyperparameters(
        cls,
        returns: pd.DataFrame,
        market_returns: pd.Series,
        mu_snapshots: dict,
        Sigma: np.ndarray = None,
        sector_map: dict = None,
        adv: pd.Series = None,
        aum: float = None,
        target_vol: float = None,
        gamma_grid: list = None,
        kappa_grid: list = None,
        min_train_months: int = None,
    ) -> dict:
        """
        Nested time-series cross-validation for (γ_base, κ_base).

        For each candidate pair in the grid:

        1. At each monthly rebalance date t (after a minimum training
           burn-in), compute ``γ_t = γ_base · target_vol / σ_mkt(t)``.
        2. Optimise the portfolio using data up to date t only.
        3. Hold for one month, record realised portfolio return.
        4. Compute the annualised Sharpe ratio from all OOS returns.
        5. Select the (γ_base, κ_base) with highest Sharpe.

        Parameters
        ----------
        returns : pd.DataFrame
            Daily returns (dates × tickers).
        market_returns : pd.Series
            Daily benchmark returns.
        mu_snapshots : dict
            ``{pd.Timestamp: pd.Series}`` — pre-computed expected
            returns at each monthly rebalance date.  The caller is
            responsible for ensuring no look-ahead bias.
        Sigma : np.ndarray, optional
            Pre-computed covariance matrix (reused across all
            evaluations for speed; if None, recomputed per date).
        sector_map, adv, aum, target_vol : optional
            Passed through to the optimizer.
        gamma_grid, kappa_grid : list, optional
            Candidate values to evaluate.
        min_train_months : int, optional
            Minimum months before first OOS evaluation.

        Returns
        -------
        dict
            ``gamma_base``  — best γ_base
            ``kappa_base``  — best κ_base
            ``sharpe``      — OOS annualised Sharpe of best pair
            ``all_results`` — full grid results
        """
        target_vol = target_vol if target_vol is not None else cls.DEFAULT_TARGET_VOL
        gamma_grid = gamma_grid if gamma_grid is not None else cls.GAMMA_GRID
        kappa_grid = kappa_grid if kappa_grid is not None else cls.KAPPA_GRID
        min_train = (
            min_train_months if min_train_months is not None
            else cls.CV_MIN_TRAIN_MONTHS
        )
        aum = aum if aum is not None else cls.DEFAULT_AUM
        sector_map = sector_map if sector_map is not None else Settings.SECTOR_MAP

        dates = sorted(mu_snapshots.keys())
        if len(dates) < min_train + 2:
            logger.warning(
                "CV: insufficient snapshots (%d < %d+2), returning defaults",
                len(dates), min_train,
            )
            return {
                "gamma_base": cls.DEFAULT_GAMMA_BASE,
                "kappa_base": cls.DEFAULT_KAPPA_LINEAR,
                "sharpe": 0.0,
                "all_results": {},
            }

        all_results = {}
        best_sharpe = -np.inf
        best_pair = (cls.DEFAULT_GAMMA_BASE, cls.DEFAULT_KAPPA_LINEAR)

        for gb in gamma_grid:
            for kb in kappa_grid:
                oos_returns = []
                w_prev_cv = None

                for i in range(min_train, len(dates) - 1):
                    date_i = dates[i]
                    date_next = dates[i + 1]
                    mu_i = mu_snapshots[date_i]

                    # Vol-scaled gamma (using data up to date_i only)
                    sigma_mkt = cls._market_vol_annualized(
                        market_returns, as_of=date_i,
                    )
                    gamma_t = cls._vol_scaled_gamma(gb, target_vol, sigma_mkt)

                    try:
                        w_cv = cls.optimize(
                            mu=mu_i,
                            returns=returns.loc[returns.index <= date_i],
                            market_returns=market_returns.loc[
                                market_returns.index <= date_i
                            ],
                            Sigma=Sigma,
                            w_prev=w_prev_cv,
                            sector_map=sector_map,
                            adv=adv,
                            aum=aum,
                            gamma=gamma_t,
                            kappa_linear=kb,
                        )
                    except Exception:
                        continue

                    # OOS realised return over (date_i, date_next]
                    mask = (
                        (returns.index > date_i)
                        & (returns.index <= date_next)
                    )
                    oos_chunk = returns.loc[mask]
                    if oos_chunk.empty:
                        continue

                    period_ret = (1 + oos_chunk).prod() - 1
                    port_ret = float(
                        (w_cv * period_ret.reindex(w_cv.index).fillna(0)).sum()
                    )
                    oos_returns.append(port_ret)
                    w_prev_cv = w_cv

                if len(oos_returns) >= 3:
                    arr = np.array(oos_returns)
                    sharpe_ann = float(
                        np.mean(arr) / max(np.std(arr, ddof=1), 1e-10)
                        * np.sqrt(12)
                    )
                else:
                    sharpe_ann = -999.0

                all_results[(gb, kb)] = {
                    "sharpe": sharpe_ann,
                    "n_periods": len(oos_returns),
                    "mean_return": (
                        float(np.mean(oos_returns)) if oos_returns else 0.0
                    ),
                }
                if sharpe_ann > best_sharpe:
                    best_sharpe = sharpe_ann
                    best_pair = (gb, kb)

        logger.info(
            "CV calibration: best (γ_base=%.3f, κ_base=%.4f) → "
            "Sharpe=%.3f from %d OOS periods",
            best_pair[0], best_pair[1], best_sharpe,
            all_results.get(best_pair, {}).get("n_periods", 0),
        )

        return {
            "gamma_base": best_pair[0],
            "kappa_base": best_pair[1],
            "sharpe": best_sharpe,
            "all_results": all_results,
        }

    # ==================================================================
    #  POST-SOLVE DIAGNOSTICS
    # ==================================================================

    @staticmethod
    def _log_diagnostics(
        w: np.ndarray,
        mu: np.ndarray,
        Sigma: np.ndarray,
        beta_vec: np.ndarray,
        beta_target: float,
        M_sector: np.ndarray,
        b_sector: np.ndarray,
        sector_names: list,
        gamma: float,
        kappa_linear: float,
        impact_coeffs: np.ndarray,
        w_prev: Optional[np.ndarray],
        sigma_mkt: float,
        lambda_beta: float,
        status: str,
        obj_value: float,
    ) -> None:
        """Post-solve portfolio diagnostics with regime-aware metrics."""
        port_ret = float(mu @ w)
        port_risk = float(gamma * w @ Sigma @ w)
        port_beta = float(beta_vec @ w)
        total_w = float(w.sum())
        n_active = int(np.sum(w > 1e-6))

        if w_prev is not None:
            dw = np.abs(w - w_prev)
            turnover = float(dw.sum())
            linear_cost = kappa_linear * turnover
            impact_cost = float(np.sum(impact_coeffs * np.power(dw, 1.5)))
        else:
            turnover = linear_cost = impact_cost = 0.0

        sector_dev = M_sector @ w - b_sector
        rms_sector = float(np.sqrt(np.mean(sector_dev ** 2)))

        logger.info(
            "RegimeOptimizer [%s] obj=%.8f\n"
            "  E[R]=%.8f  Risk=%.8f  TC_lin=%.8f  TC_impact=%.8f\n"
            "  Beta=%.4f (target=%.4f)  lambda_beta=%.2f  "
            "Sum(w)=%.4f  Active=%d/%d\n"
            "  Turnover=%.4f  RmsSectorDev=%.4f  "
            "sigma_mkt=%.4f  gamma_eff=%.4f",
            status, obj_value,
            port_ret, port_risk, linear_cost, impact_cost,
            port_beta, beta_target, lambda_beta, total_w,
            n_active, len(w),
            turnover, rms_sector, sigma_mkt, gamma,
        )

    # ==================================================================
    #  PUBLIC INTERFACE
    # ==================================================================

    @staticmethod
    def optimize(
        mu: pd.Series,
        returns: pd.DataFrame,
        market_returns: pd.Series,
        regime_scale: float = 1.0,
        Sigma: np.ndarray = None,
        w_prev: pd.Series = None,
        sector_map: dict = None,
        adv: pd.Series = None,
        aum: float = None,
        gamma: float = None,
        gamma_base: float = None,
        kappa_linear: float = None,
        impact_base: float = None,
        lambda_sector: float = None,
        beta_tolerance: float = None,
        max_weight: float = None,
        participation_limit: float = None,
        target_vol: float = None,
        liquidity_decay: float = None,
        n_factors: int = None,
    ) -> pd.Series:
        """
        Solve the regime-aware convex programme.

        Parameters
        ----------
        mu : pd.Series
            Expected returns per asset (ticker-indexed).
        returns : pd.DataFrame
            Daily return matrix (dates × tickers).
        market_returns : pd.Series
            Benchmark daily returns for beta computation.
        regime_scale : float
            Macro regime exposure scale ∈ [0.3, 1.2] from
            ``RegimeEngine.exposure()``.  Controls β_target.
        Sigma : np.ndarray, optional
            Pre-computed N×N PSD covariance matrix.
        w_prev : pd.Series, optional
            Previous-period weights.  When *None*, turnover, impact,
            and capacity constraints are inactive.
        sector_map : dict, optional
            Ticker → sector.  Defaults to ``Settings.SECTOR_MAP``.
        adv : pd.Series, optional
            Average daily volume ($) per asset.  When provided,
            enables asset-specific impact coefficients and capacity
            constraints with effective-ADV liquidity decay.
        aum : float, optional
            Portfolio AUM in dollars.
        gamma : float, optional
            Direct risk aversion override (bypasses vol-scaling).
            Use this when calling from ``calibrate_hyperparameters``
            where γ_t is pre-computed.
        gamma_base : float, optional
            Base risk aversion.  Vol-scaled internally:
            ``γ_t = γ_base · target_vol / σ_market``.
            Ignored when ``gamma`` is provided.
        kappa_linear : float, optional
            Linear TC penalty coefficient.
        impact_base : float, optional
            Base market impact coefficient c in the Almgren-Chriss
            model.
        lambda_sector : float, optional
            Quadratic sector deviation penalty.
        beta_tolerance : float, optional
            Acceptable beta deviation δ for λ_beta calibration.
        max_weight : float, optional
            Per-asset hard cap.
        participation_limit : float, optional
            Max fraction of ADV consumed per rebalance.
        target_vol : float, optional
            Annualised target portfolio vol for γ scaling.
        liquidity_decay : float, optional
            k in ``ADV_eff = ADV · exp(−k · σ_market)``.
        n_factors : int, optional
            Statistical factors for covariance decomposition.

        Returns
        -------
        pd.Series
            Optimal weights.  All bounds enforced within the CVXPY
            problem — no post-hoc clipping is applied.
        """
        cls = RegimeAwareOptimizer

        # ── Apply defaults ──────────────────────────────────────
        gamma_base = (
            gamma_base if gamma_base is not None else cls.DEFAULT_GAMMA_BASE
        )
        kappa_linear = (
            kappa_linear if kappa_linear is not None
            else cls.DEFAULT_KAPPA_LINEAR
        )
        impact_base = (
            impact_base if impact_base is not None
            else cls.DEFAULT_IMPACT_BASE
        )
        lambda_sector = (
            lambda_sector if lambda_sector is not None
            else cls.DEFAULT_LAMBDA_SECTOR
        )
        beta_tolerance = (
            beta_tolerance if beta_tolerance is not None
            else cls.DEFAULT_BETA_TOLERANCE
        )
        max_weight = (
            max_weight if max_weight is not None else cls.DEFAULT_MAX_WEIGHT
        )
        participation_limit = (
            participation_limit if participation_limit is not None
            else cls.DEFAULT_PARTICIPATION
        )
        aum = aum if aum is not None else cls.DEFAULT_AUM
        target_vol = (
            target_vol if target_vol is not None
            else cls.DEFAULT_TARGET_VOL
        )
        liquidity_decay = (
            liquidity_decay if liquidity_decay is not None
            else cls.DEFAULT_LIQUIDITY_DECAY
        )
        n_factors = (
            n_factors if n_factors is not None else cls.DEFAULT_N_FACTORS
        )
        sector_map = (
            sector_map if sector_map is not None else Settings.SECTOR_MAP
        )

        tickers = mu.index.tolist()
        n = len(tickers)
        mu_vals = mu.values.astype(np.float64)

        # ── Market volatility (annualised) ──────────────────────
        sigma_mkt_ann = cls._market_vol_annualized(market_returns)

        # ── Component 3: Vol-scaled risk aversion ───────────────
        if gamma is not None:
            gamma_t = gamma  # direct override (used by CV)
        else:
            gamma_t = cls._vol_scaled_gamma(
                gamma_base, target_vol, sigma_mkt_ann,
            )

        # ── Covariance → Cholesky ───────────────────────────────
        if Sigma is None:
            ret_aligned = returns.reindex(columns=tickers).fillna(0)
            Sigma = InstitutionalOptimizer._estimate_covariance(
                ret_aligned, n_factors,
            )
        L = InstitutionalOptimizer._safe_cholesky(Sigma)

        # ── Betas ───────────────────────────────────────────────
        beta_vec = (
            InstitutionalOptimizer._compute_betas(returns, market_returns)
            .reindex(tickers)
            .fillna(1.0)
            .values
            .astype(np.float64)
        )

        # ── Component 2: Dynamic beta target + λ_beta ──────────
        beta_target = cls._beta_target_from_regime(regime_scale)
        lambda_beta = cls._calibrate_lambda_beta(
            mu_vals, beta_vec, beta_tolerance,
        )

        # ── Sector deviation matrix ─────────────────────────────
        bench_sw = InstitutionalOptimizer._benchmark_sector_weights(
            tickers, sector_map,
        )
        M_sector, b_sector, sector_names = (
            InstitutionalOptimizer._build_sector_matrix(
                tickers, sector_map, bench_sw,
            )
        )

        # ── Previous weights ────────────────────────────────────
        if w_prev is not None:
            if isinstance(w_prev, pd.Series):
                w_prev_vals = (
                    w_prev.reindex(tickers)
                    .fillna(0.0)
                    .values
                    .astype(np.float64)
                )
            else:
                w_prev_vals = np.asarray(w_prev, dtype=np.float64)
        else:
            w_prev_vals = None

        # ── Component 1: Asset-specific impact coefficients ─────
        if adv is not None:
            adv_eff = cls._effective_adv(
                adv, tickers, sigma_mkt_ann, liquidity_decay,
            )
            impact_coeffs = cls._asset_impact_coefficients(
                returns, tickers, adv_eff, aum, impact_base,
            )
        else:
            # Uniform impact when ADV unavailable
            impact_coeffs = np.full(n, impact_base)

        # ── ADV-based capacity bounds on |Δw| ───────────────────
        capacity_bounds = None
        if adv is not None and w_prev_vals is not None:
            adv_eff_cap = cls._effective_adv(
                adv, tickers, sigma_mkt_ann, liquidity_decay,
            )
            with np.errstate(divide="ignore", invalid="ignore"):
                raw_bounds = participation_limit * adv_eff_cap / aum
            raw_bounds = np.where(
                np.isfinite(raw_bounds) & (adv_eff_cap > 1.0),
                raw_bounds,
                max_weight,
            )
            capacity_bounds = np.clip(raw_bounds, 1e-6, 1.0)

        # ==============================================================
        #  BUILD CVXPY PROBLEM
        # ==============================================================

        w = cp.Variable(n, nonneg=True, name="w")

        # ── Term 1: expected return (affine) ────────────────────
        ret_term = mu_vals @ w

        # ── Term 2: risk penalty via Cholesky ───────────────────
        #   γ · ||L^T w||₂²   (convex: sum_squares of affine)
        risk_term = gamma_t * cp.sum_squares(L.T @ w)

        # ── Term 3+4: transaction costs ─────────────────────────
        #   Linear:  κ_lin · ||w − w_prev||₁    (convex)
        #   Impact:  Σ_i κ_i · |Δw_i|^{1.5}     (convex, asset-specific)
        if w_prev_vals is not None:
            dw_abs = cp.abs(w - w_prev_vals)
            tc_linear = kappa_linear * cp.norm1(w - w_prev_vals)
            tc_impact = cp.sum(
                cp.multiply(impact_coeffs, cp.power(dw_abs, 1.5))
            )
        else:
            tc_linear = 0.0
            tc_impact = 0.0

        # ── Term 5: soft sector penalty ─────────────────────────
        sector_penalty = lambda_sector * cp.sum_squares(
            M_sector @ w - b_sector
        )

        # ── Term 6: dynamic beta penalty ────────────────────────
        #   λ_beta · (β^T w − β_target)²
        #   Both λ_beta and β_target are regime-adaptive.
        beta_penalty = lambda_beta * cp.square(
            beta_vec @ w - beta_target
        )

        # ── Objective (maximise concave) ────────────────────────
        objective = cp.Maximize(
            ret_term
            - risk_term
            - tc_linear
            - tc_impact
            - sector_penalty
            - beta_penalty
        )

        # ── Hard constraints (all affine) ───────────────────────
        constraints = [
            w <= max_weight,
            cp.sum(w) <= 1.0,
        ]

        if capacity_bounds is not None:
            constraints.append(w - w_prev_vals <= capacity_bounds)
            constraints.append(w_prev_vals - w <= capacity_bounds)

        # ==============================================================
        #  SOLVE (two-pass: tight then loose tolerance)
        # ==============================================================

        prob = cp.Problem(objective, constraints)

        status = InstitutionalOptimizer._attempt_solve(
            prob, cls._SCS_MAX_ITERS, cls._SCS_EPS_TIGHT,
        )
        if status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
            status = InstitutionalOptimizer._attempt_solve(
                prob, cls._SCS_MAX_ITERS, cls._SCS_EPS_LOOSE,
            )

        if (
            status in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE)
            and w.value is not None
        ):
            w_out = np.maximum(w.value, 0.0)

            cls._log_diagnostics(
                w_out, mu_vals, Sigma, beta_vec, beta_target,
                M_sector, b_sector, sector_names,
                gamma_t, kappa_linear, impact_coeffs,
                w_prev_vals, sigma_mkt_ann, lambda_beta,
                status, prob.value,
            )
            return pd.Series(w_out, index=tickers)

        # ── Fallback: equal weight ──────────────────────────────
        logger.critical(
            "All solver attempts failed (status=%s). "
            "Returning equal-weight portfolio.",
            status,
        )
        return pd.Series(1.0 / n, index=tickers)

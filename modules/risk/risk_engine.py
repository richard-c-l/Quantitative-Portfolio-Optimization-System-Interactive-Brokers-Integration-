import numpy as np
import pandas as pd
import cvxpy as cp
from sklearn.covariance import LedoitWolf
from config.settings import Settings
import logging


class RiskEngine:
    """
    Portfolio optimisation with structured factor-model covariance.

    The covariance matrix is estimated via Ledoit-Wolf shrinkage, then
    decomposed into systematic (low-rank, top-k eigenvectors) and
    idiosyncratic (diagonal residual) components.  The reconstructed
    factor-diagonal matrix is better conditioned for convex optimisation
    and enables clean risk attribution.
    """

    # ------------------------------------------------------------------
    # Structured Covariance Estimation
    # ------------------------------------------------------------------

    @staticmethod
    def _structured_covariance(
        returns: pd.DataFrame,
        n_factors: int = 5,
    ) -> dict:
        """
        Ledoit-Wolf shrinkage covariance with systematic / idiosyncratic
        decomposition.

        Steps
        -----
        1. Apply Ledoit-Wolf shrinkage to the full T x N return matrix.
        2. Eigendecompose the shrunk covariance.
        3. Partition into:
           - **Systematic** — rank-k reconstruction from the top-k
             eigenvectors (captures market, sector, and style factors).
           - **Idiosyncratic** — diagonal matrix of per-asset residual
             variance (firm-specific risk).
        4. Reconstruct as Σ = Σ_sys + D, guaranteeing positive
           definiteness and numerical stability for the SCS solver.

        Parameters
        ----------
        returns : pd.DataFrame
            Daily returns (dates x tickers).
        n_factors : int
            Number of systematic factors to retain.

        Returns
        -------
        dict
            covariance            : N x N PD matrix for the optimiser
            systematic            : N x N low-rank systematic component
            idiosyncratic         : N x N diagonal idiosyncratic component
            factor_loadings       : N x k loading matrix
            shrinkage_intensity   : LW shrinkage coefficient (0 = sample, 1 = target)
            explained_variance_ratio : variance captured by top-k factors
        """
        R = returns.fillna(0).values
        T, N = R.shape

        # --- Ledoit-Wolf shrinkage ---
        lw = LedoitWolf().fit(R)
        Sigma_lw = lw.covariance_

        # --- Eigendecomposition (eigh returns ascending order) ---
        eigenvalues, eigenvectors = np.linalg.eigh(Sigma_lw)
        eigenvalues = eigenvalues[::-1]
        eigenvectors = eigenvectors[:, ::-1]

        k = min(n_factors, N)

        # --- Systematic: top-k factor reconstruction ---
        B = eigenvectors[:, :k]              # N x k
        Lambda_k = np.diag(eigenvalues[:k])  # k x k
        Sigma_sys = B @ Lambda_k @ B.T       # N x N

        # --- Idiosyncratic: residual forced to diagonal ---
        residual_diag = np.diag(Sigma_lw) - np.diag(Sigma_sys)
        idio_var = np.maximum(residual_diag, 1e-10)
        Sigma_idio = np.diag(idio_var)

        # --- Reconstruct ---
        Sigma = Sigma_sys + Sigma_idio

        # Guarantee positive-definiteness
        min_eig = np.linalg.eigvalsh(Sigma).min()
        if min_eig < 1e-10:
            Sigma += np.eye(N) * (1e-10 - min_eig)

        total_var = eigenvalues.sum()
        explained = eigenvalues[:k].sum() / total_var if total_var > 0 else 0.0

        logging.info(
            f"RiskModel: {k} factors explain {explained:.1%} of variance, "
            f"LW shrinkage={lw.shrinkage_:.3f}, "
            f"condition={eigenvalues[0] / max(eigenvalues[-1], 1e-12):.0f}"
        )

        return {
            "covariance": Sigma,
            "systematic": Sigma_sys,
            "idiosyncratic": Sigma_idio,
            "factor_loadings": B,
            "shrinkage_intensity": lw.shrinkage_,
            "explained_variance_ratio": explained,
        }

    # ------------------------------------------------------------------
    # Portfolio Optimisation
    # ------------------------------------------------------------------

    @staticmethod
    def optimize(
        alpha: pd.Series,
        returns: pd.DataFrame,
        scale: float,
        max_weight: float,
        prev_weights: pd.Series = None,
        portfolio_value: float = None,
        current_cash: float = None,
        n_factors: int = 5,
    ) -> pd.Series:
        """
        Cash-aware convex portfolio optimisation.

        The ``alpha`` vector is used directly in the objective — callers
        should pre-scale it via ``InstitutionalReturnsModel.expected_returns``
        when IC-scaled expected returns are available.  Raw alpha scores
        are still accepted for backward compatibility (the ``scale``
        parameter absorbs the magnitude difference).

        Covariance is estimated via the structured Ledoit-Wolf factor
        model (see ``_structured_covariance``).
        """
        n = len(alpha)
        w = cp.Variable(n)

        # Expected return: alpha used directly (no internal ranking)
        expected = alpha.values @ w

        # Structured factor covariance
        risk_decomp = RiskEngine._structured_covariance(returns, n_factors)
        cov = risk_decomp["covariance"]
        risk = cp.quad_form(w, cov)

        # Turnover penalty
        turnover_penalty_coeff = 0.002
        turnover_penalty = (
            turnover_penalty_coeff * cp.sum_squares(w - prev_weights.values)
            if prev_weights is not None
            else 0
        )

        objective = cp.Maximize(scale * expected - risk - turnover_penalty)

        deployable_ratio = 1.0 - Settings.CASH_BUFFER_PCT
        if portfolio_value and current_cash:
            deployable_ratio = min(
                deployable_ratio,
                (portfolio_value - current_cash * Settings.CASH_BUFFER_PCT)
                / portfolio_value,
            )

        constraints = [
            cp.sum(w) <= deployable_ratio,
            w >= 0,
            w <= max_weight,
        ]

        prob = cp.Problem(objective, constraints)

        try:
            prob.solve(solver=cp.SCS, verbose=False, warm_start=True)
            if prob.status != cp.OPTIMAL:
                logging.warning(
                    f"Optimization status: {prob.status}. Using equal weights."
                )
                return pd.Series(1 / n, index=alpha.index)

            w_solved = w.value
            if w_solved is None or np.abs(np.sum(w_solved) - deployable_ratio) > 0.1:
                logging.critical(
                    "Constraint violation >10% – using equal weights fallback"
                )
                return pd.Series(1 / n, index=alpha.index)
        except Exception as e:
            logging.critical(
                f"Optimization failed: {e}. Using equal weights fallback."
            )
            return pd.Series(1 / n, index=alpha.index)

        w_value = np.clip(w.value, 0, max_weight)

        if w_value.sum() > deployable_ratio:
            w_value *= deployable_ratio / w_value.sum()

        logging.info(
            f"Exposure: {np.sum(w_value):.3f}, objective: {prob.value:.3f}, "
            f"factors_explained: {risk_decomp['explained_variance_ratio']:.1%}"
        )

        return pd.Series(w_value, index=alpha.index)

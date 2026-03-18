"""
Signal Orthogonalization — Phase 6 Factor Defense

Resolves the circularity where momentum is used as both an alpha signal
and a risk factor. Projects alpha signals onto the risk factor space and
extracts orthogonalized residuals for clean signal generation.

Key Insight
-----------
When momentum is both:
  1. An alpha predictor (short-term 6-1, 12-1)
  2. A risk factor (covariance estimation)

...then momentum crashes affect BOTH the signal and the risk model
simultaneously, causing the optimizer to underestimate correlation risk
during regime shifts.

Solution: Orthogonalize alpha momentum against risk factors (long-term
momentum, volatility, size) so that the residual alpha is independent
of known systematic risk premia.

Classes
-------
SignalOrthogonalizer
    Projects alpha signals onto risk factor exposures and returns
    orthogonalized residuals.

RiskFactorSpace
    Computes independent risk factor exposures (market beta, size,
    long-term momentum, volatility) for orthogonalization.
"""

import numpy as np
import pandas as pd
import logging
from typing import Optional, Tuple

logger = logging.getLogger(__name__)


# ======================================================================
# RiskFactorSpace
# ======================================================================

class RiskFactorSpace:
    """
    Compute risk factor exposures that are INDEPENDENT of alpha signals.

    Risk factors for orthogonalization:
      - Market Beta (252-day trailing vs SPY)
      - Size (log market cap proxy via trailing volatility)
      - Long-term Momentum (252-day cumulative return, skip 21)
      - Volatility (63-day realized volatility)

    These factors capture systematic risk premia that should NOT be
    confused with alpha.  Alpha momentum (6-1, 12-1) will be projected
    onto this space and the residual used as the clean signal.
    """

    DEFAULT_BETA_WINDOW: int = 252
    DEFAULT_LONGMOM_WINDOW: int = 252
    DEFAULT_LONGMOM_SKIP: int = 21
    DEFAULT_VOL_WINDOW: int = 63

    @staticmethod
    def compute_exposures(
        returns: pd.DataFrame,
        market_returns: pd.Series,
        prices: Optional[pd.DataFrame] = None,
    ) -> pd.DataFrame:
        """
        Compute risk factor exposures for all tickers.

        Parameters
        ----------
        returns : pd.DataFrame
            Daily returns (dates × tickers).
        market_returns : pd.Series
            Benchmark (SPY) daily returns.
        prices : pd.DataFrame, optional
            Daily prices for long-term momentum calculation.

        Returns
        -------
        pd.DataFrame
            Risk factor exposures (tickers × factors).
            Factors: ['MktBeta', 'Size', 'LongMom', 'Vol']
        """
        cls = RiskFactorSpace
        tickers = returns.columns.tolist()

        exposures = {}

        # -- 1. Market Beta (252-day trailing) --
        common_idx = returns.index.intersection(market_returns.index)
        window = min(cls.DEFAULT_BETA_WINDOW, len(common_idx))

        if window >= 63:
            common_idx = common_idx[-window:]
            R = returns.loc[common_idx]
            Rm = market_returns.loc[common_idx]
            var_m = Rm.var()

            if var_m > 1e-12:
                R_dm = R.subtract(R.mean())
                Rm_dm = Rm - Rm.mean()
                cov_im = R_dm.multiply(Rm_dm, axis=0).mean()
                raw_beta = (cov_im / var_m).clip(0.1, 3.0).fillna(1.0)
            else:
                raw_beta = pd.Series(1.0, index=tickers)
        else:
            raw_beta = pd.Series(1.0, index=tickers)

        exposures["MktBeta"] = raw_beta.reindex(tickers).fillna(1.0)

        # -- 2. Size (log volatility as market cap proxy) --
        # Smaller stocks → higher volatility → negative size exposure
        # Larger stocks → lower volatility → positive size exposure
        vol_63d = returns.iloc[-cls.DEFAULT_VOL_WINDOW:].std()
        # Log vol, then flip sign so high vol = small cap
        size_proxy = -np.log(vol_63d.clip(1e-6, 1.0))
        exposures["Size"] = size_proxy.reindex(tickers).fillna(0.0)

        # -- 3. Long-term Momentum (252-day, skip 21) --
        skip = cls.DEFAULT_LONGMOM_SKIP
        lookback = cls.DEFAULT_LONGMOM_WINDOW

        if prices is not None and len(prices) > lookback + skip:
            p = prices.reindex(columns=tickers)
            p_end = p.iloc[-skip - 1]
            p_start = p.iloc[-lookback - skip]
            longmom = (p_end / p_start - 1).replace(
                [np.inf, -np.inf], np.nan
            )
            exposures["LongMom"] = longmom.fillna(0.0)
        elif len(returns) >= lookback:
            # Fallback: cumulative return over full window
            longmom_proxy = (1 + returns.iloc[-lookback:]).prod() - 1
            exposures["LongMom"] = longmom_proxy.fillna(0.0)
        else:
            exposures["LongMom"] = pd.Series(0.0, index=tickers)

        # -- 4. Volatility (63-day realized vol) --
        vol_63d = returns.iloc[-cls.DEFAULT_VOL_WINDOW:].std()
        exposures["Vol"] = vol_63d.reindex(tickers).fillna(vol_63d.median())

        B = pd.DataFrame(exposures, index=tickers).fillna(0.0)

        logger.info(
            "RiskFactorSpace: %d assets × %d factors",
            len(tickers), len(B.columns),
        )

        return B


# ======================================================================
# SignalOrthogonalizer
# ======================================================================

class SignalOrthogonalizer:
    """
    Phase 9: Orthogonalize alpha with Ridge regression and basis freeze.

    Upgrades over Phase 6:
      1. **Ridge Regression**: Replaces OLS with Ridge for robustness to
         factor estimation noise. Auto-calibrates λ via cross-validation.

      2. **Basis Freeze**: Risk factor exposures are frozen for 30 days
         (monthly updates) to prevent residual instability from frequent
         basis recalibration.

    Model:
        alpha_i = β_0 + Σ_k β_k * F_ik + ε_i

    Ridge Penalty:
        min || y - Xβ ||² + λ || β ||²

    The residual ε_i is the orthogonalized alpha, independent of
    systematic risk factors, with reduced overfitting from Ridge shrinkage.
    """

    # Basis freeze parameters
    BASIS_FREEZE_DAYS = 30  # Update risk factor basis monthly
    BASIS_CACHE_FILE = "data/historical/orthogonalization_basis.parquet"

    # Ridge regression parameters
    RIDGE_ALPHA_GRID = [0.001, 0.01, 0.1, 1.0, 10.0]  # Grid for CV
    RIDGE_CV_FOLDS = 3  # Cross-validation folds
    RIDGE_DEFAULT_ALPHA = 1.0  # Fallback if CV fails

    @staticmethod
    def orthogonalize(
        raw_alpha: pd.Series,
        risk_exposures: pd.DataFrame,
        use_ridge: bool = True,
        ridge_alpha: Optional[float] = None,
    ) -> Tuple[pd.Series, dict]:
        """
        Orthogonalize alpha against risk factor exposures using Ridge.

        Parameters
        ----------
        raw_alpha : pd.Series
            Raw alpha signal (ticker-indexed).
        risk_exposures : pd.DataFrame
            Risk factor exposures (tickers × factors).
        use_ridge : bool
            If True, use Ridge regression. If False, fallback to OLS.
        ridge_alpha : float, optional
            Ridge penalty parameter. If None, auto-calibrate via CV.

        Returns
        -------
        orthogonal_alpha : pd.Series
            Orthogonalized residual (ticker-indexed).
        diagnostics : dict
            - beta: regression coefficients
            - r_squared: variance explained by risk factors
            - residual_std: std of orthogonalized alpha
            - ridge_alpha: Ridge penalty used
        """
        # Align indices
        common = raw_alpha.index.intersection(risk_exposures.index)
        if len(common) == 0:
            logger.warning("No common assets for orthogonalization")
            return raw_alpha, {"beta": {}, "r_squared": 0.0, "residual_std": 0.0, "ridge_alpha": 0.0}

        y = raw_alpha.loc[common].values
        X = risk_exposures.loc[common].values

        if use_ridge:
            # Phase 9: Ridge regression
            from sklearn.linear_model import Ridge, RidgeCV

            if ridge_alpha is None:
                # Auto-calibrate via cross-validation
                try:
                    ridge_cv = RidgeCV(
                        alphas=SignalOrthogonalizer.RIDGE_ALPHA_GRID,
                        cv=SignalOrthogonalizer.RIDGE_CV_FOLDS,
                        fit_intercept=True,
                    )
                    ridge_cv.fit(X, y)
                    ridge_alpha = ridge_cv.alpha_
                    logger.debug("Ridge CV selected α=%.4f", ridge_alpha)
                except Exception as e:
                    logger.warning("Ridge CV failed: %s, using default α", e)
                    ridge_alpha = SignalOrthogonalizer.RIDGE_DEFAULT_ALPHA

            # Fit Ridge model
            ridge = Ridge(alpha=ridge_alpha, fit_intercept=True)
            ridge.fit(X, y)

            # Predictions and residuals
            y_pred = ridge.predict(X)
            residuals = y - y_pred

            # Coefficients (intercept + betas)
            beta = np.concatenate([[ridge.intercept_], ridge.coef_])

        else:
            # Fallback to OLS (Phase 6)
            X_with_intercept = np.column_stack([np.ones(len(X)), X])

            try:
                XtX = X_with_intercept.T @ X_with_intercept
                Xty = X_with_intercept.T @ y
                beta = np.linalg.solve(XtX, Xty)
            except np.linalg.LinAlgError:
                logger.warning("Singular matrix — using pseudo-inverse")
                beta = np.linalg.lstsq(X_with_intercept, y, rcond=None)[0]

            y_pred = X_with_intercept @ beta
            residuals = y - y_pred
            ridge_alpha = 0.0  # OLS has no penalty

        # R²
        ss_tot = np.sum((y - y.mean()) ** 2)
        ss_res = np.sum(residuals ** 2)
        r_squared = 1 - ss_res / max(ss_tot, 1e-12)

        # Orthogonalized alpha
        orthogonal_alpha = pd.Series(residuals, index=common)

        # Diagnostics
        factor_names = ["Intercept"] + risk_exposures.columns.tolist()
        beta_dict = {name: float(b) for name, b in zip(factor_names, beta)}

        diagnostics = {
            "beta": beta_dict,
            "r_squared": float(r_squared),
            "residual_std": float(np.std(residuals)),
            "ridge_alpha": float(ridge_alpha),
        }

        logger.info(
            "Orthogonalization: R²=%.3f  residual_std=%.4f  ridge_α=%.4f",
            r_squared, diagnostics["residual_std"], ridge_alpha,
        )

        return orthogonal_alpha, diagnostics

    @staticmethod
    def _load_cached_basis() -> Optional[Tuple[pd.DataFrame, str]]:
        """
        Load cached risk factor basis from disk.

        Returns
        -------
        tuple or None
            (risk_exposures, timestamp) if cache exists and is recent,
            None if cache is stale or doesn't exist.
        """
        import os
        from datetime import datetime, timedelta

        if not os.path.exists(SignalOrthogonalizer.BASIS_CACHE_FILE):
            return None

        try:
            cache = pd.read_parquet(SignalOrthogonalizer.BASIS_CACHE_FILE)

            # Check timestamp
            if "timestamp" not in cache.columns:
                return None

            timestamp = cache["timestamp"].iloc[0]
            timestamp_dt = pd.to_datetime(timestamp)
            now = pd.Timestamp.now()

            days_old = (now - timestamp_dt).days

            if days_old > SignalOrthogonalizer.BASIS_FREEZE_DAYS:
                logger.info("Basis cache stale (%d days old), recomputing", days_old)
                return None

            # Extract exposures (drop timestamp column)
            exposures = cache.drop(columns=["timestamp"])

            logger.info("Loaded cached basis (%d days old)", days_old)
            return exposures, timestamp

        except Exception as e:
            logger.warning("Failed to load basis cache: %s", e)
            return None

    @staticmethod
    def _save_basis_cache(risk_exposures: pd.DataFrame):
        """
        Save risk factor basis to disk with timestamp.

        Parameters
        ----------
        risk_exposures : pd.DataFrame
            Risk factor exposures (tickers × factors).
        """
        import os
        from datetime import datetime

        timestamp = datetime.now().isoformat()

        # Add timestamp column
        cache = risk_exposures.copy()
        cache["timestamp"] = timestamp

        os.makedirs(os.path.dirname(SignalOrthogonalizer.BASIS_CACHE_FILE) or ".", exist_ok=True)
        cache.to_parquet(SignalOrthogonalizer.BASIS_CACHE_FILE)

        logger.info("Saved basis cache with timestamp %s", timestamp)

    @staticmethod
    def orthogonalize_pipeline(
        raw_alpha: pd.Series,
        returns: pd.DataFrame,
        market_returns: pd.Series,
        prices: Optional[pd.DataFrame] = None,
        use_basis_freeze: bool = True,
    ) -> Tuple[pd.Series, dict]:
        """
        Phase 9: Full orthogonalization pipeline with basis freeze.

        Parameters
        ----------
        raw_alpha : pd.Series
            Raw alpha signal.
        returns : pd.DataFrame
            Daily returns (dates × tickers).
        market_returns : pd.Series
            Benchmark returns.
        prices : pd.DataFrame, optional
            Prices for long-term momentum.
        use_basis_freeze : bool
            If True, use cached risk factor basis (updated monthly).
            If False, recompute basis on every call.

        Returns
        -------
        orthogonal_alpha : pd.Series
            Orthogonalized alpha residual.
        diagnostics : dict
            Regression diagnostics from orthogonalization.
            Added key: "basis_age_days" (days since basis last computed).
        """
        basis_age_days = None

        # Step 1: Compute or load risk factor exposures
        if use_basis_freeze:
            cached = SignalOrthogonalizer._load_cached_basis()
            if cached is not None:
                risk_exposures, timestamp = cached
                # Calculate age
                timestamp_dt = pd.to_datetime(timestamp)
                basis_age_days = (pd.Timestamp.now() - timestamp_dt).days
                logger.info("Using cached basis (%d days old)", basis_age_days)
            else:
                # Cache miss: recompute and save
                risk_exposures = RiskFactorSpace.compute_exposures(
                    returns, market_returns, prices,
                )
                SignalOrthogonalizer._save_basis_cache(risk_exposures)
                basis_age_days = 0
                logger.info("Recomputed and cached risk factor basis")
        else:
            # Always recompute (no freeze)
            risk_exposures = RiskFactorSpace.compute_exposures(
                returns, market_returns, prices,
            )
            basis_age_days = 0

        # Step 2: Orthogonalize using Ridge regression
        orthogonal_alpha, diagnostics = SignalOrthogonalizer.orthogonalize(
            raw_alpha, risk_exposures, use_ridge=True,
        )

        # Add basis age to diagnostics
        diagnostics["basis_age_days"] = basis_age_days

        return orthogonal_alpha, diagnostics

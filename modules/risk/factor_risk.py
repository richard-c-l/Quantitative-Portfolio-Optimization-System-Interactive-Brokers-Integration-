"""
Structural Factor Risk Model and Nonlinear Stress Testing — Phase 4

Replaces the PCA-based risk decomposition with an explicit structural
factor model (R = BF + ε) and upgrades stress testing from linear
beta-scaling to covariance stressing and historical scenario replay.

Classes
-------
StructuralRiskModel
    Explicit factor model with Beta, Momentum, Value, and Sector
    exposures.  Covariance decomposed as Σ = B Σ_F B^T + Σ_ε with
    Ledoit-Wolf shrinkage on the idiosyncratic residual covariance.

StressTestSuite
    Nonlinear market shock via covariance stressing (ρ→0.8, σ→2σ)
    and historical scenario replay (2008 Lehman, 2020 COVID,
    2022 Inflation) projected through the structural factor model.
"""

import numpy as np
import pandas as pd
from scipy.stats import norm, multivariate_t, multivariate_normal, kurtosis as sp_kurtosis
from sklearn.covariance import LedoitWolf
from typing import Optional, Dict, List, Tuple
from config.settings import Settings
import logging
from modules.utils.exceptions import DataIntegrityError

logger = logging.getLogger(__name__)


# ======================================================================
# StructuralRiskModel
# ======================================================================

class StructuralRiskModel:
    """
    Structural factor risk model:  R = B F + ε

    Factor exposures (B):
        - Intercept      (constant 1)
        - Market Beta    (trailing OLS beta vs benchmark, z-scored)
        - Momentum       (12-1 skip-month return, z-scored)
        - Value          (earnings yield, z-scored; zero if unavailable)
        - Sector dummies (K-1 indicators; one reference sector dropped)

    Factor returns (F):
        Estimated via cross-sectional OLS at each date t:
            f_t = (B^T B)^{-1} B^T R_t

    Covariance:
        Σ = B Σ_F B^T  +  Σ_ε

        Σ_F : K × K sample covariance of the factor return series
        Σ_ε : N × N Ledoit-Wolf shrinkage applied to the residual
               covariance (not forced diagonal — LW regularises the
               full residual cross-covariance for robustness)
    """

    DEFAULT_BETA_WINDOW: int = 252
    DEFAULT_MOM_LOOKBACK: int = 252
    DEFAULT_MOM_SKIP: int = 21

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _zscore(series: pd.Series) -> pd.Series:
        """Cross-sectional z-score.  Returns zeros when std ≈ 0."""
        s = series.fillna(0.0)
        mu = s.mean()
        sigma = s.std()
        if sigma < 1e-10:
            return pd.Series(0.0, index=series.index)
        return (s - mu) / sigma

    # ------------------------------------------------------------------
    # Factor Exposure Matrix
    # ------------------------------------------------------------------

    @staticmethod
    def compute_exposures_orthogonal(
        returns: pd.DataFrame,
        market_returns: pd.Series,
        sector_map: Optional[dict] = None,
    ) -> Tuple[pd.DataFrame, str]:
        """
        Build ORTHOGONAL factor exposure matrix (Phase 6).

        Includes ONLY factors independent of alpha signals:
          - Intercept
          - Market Beta
          - Sector Dummies

        Excludes Momentum and Value to avoid circularity with alpha.

        Parameters
        ----------
        returns : pd.DataFrame
            Daily returns (dates × tickers).
        market_returns : pd.Series
            Benchmark (SPY) daily returns.
        sector_map : dict, optional
            Ticker → sector.  Defaults to Settings.SECTOR_MAP.

        Returns
        -------
        B : pd.DataFrame
            Exposure matrix (tickers × factors).
        reference_sector : str
            Sector used as reference (excluded from dummies).
        """
        cls = StructuralRiskModel
        sector_map = sector_map or Settings.SECTOR_MAP
        tickers = returns.columns.tolist()

        exposures = {}

        # -- 1. Intercept --
        exposures["Intercept"] = pd.Series(1.0, index=tickers)

        # -- 2. Market Beta (z-scored) --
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

        exposures["MktBeta"] = cls._zscore(
            raw_beta.reindex(tickers).fillna(1.0)
        )

        # -- 3. Sector dummies (K-1, drop reference) --
        ticker_sectors = [
            sector_map.get(str(t), "Other") for t in tickers
        ]
        all_sectors = sorted(set(ticker_sectors))
        reference_sector = all_sectors[0]

        for s in all_sectors:
            if s == reference_sector:
                continue
            exposures[f"Sector_{s}"] = pd.Series(
                [1.0 if ts == s else 0.0 for ts in ticker_sectors],
                index=tickers,
            )

        B = pd.DataFrame(exposures, index=tickers).fillna(0.0)

        logger.info(
            "Orthogonal factor exposures (Phase 6): %d assets × %d factors "
            "(reference_sector=%s) [NO momentum/value]",
            len(tickers), len(B.columns), reference_sector,
        )
        return B, reference_sector

    @staticmethod
    def compute_exposures(
        returns: pd.DataFrame,
        market_returns: pd.Series,
        prices: Optional[pd.DataFrame] = None,
        pe_ratios: Optional[pd.Series] = None,
        sector_map: Optional[dict] = None,
    ) -> Tuple[pd.DataFrame, str]:
        """
        Build the N × K factor exposure matrix B.

        Style factors are z-scored cross-sectionally so that a
        one-unit exposure corresponds to one cross-sectional standard
        deviation.  Sector dummies are raw 0/1 indicators.

        Parameters
        ----------
        returns : pd.DataFrame
            Daily returns (dates × tickers).
        market_returns : pd.Series
            Benchmark (e.g. SPY) daily returns.
        prices : pd.DataFrame, optional
            Daily prices for momentum calculation.  When *None*,
            trailing 6-month cumulative returns are used as proxy.
        pe_ratios : pd.Series, optional
            PE ratios (ticker-indexed).  When *None* the Value
            factor exposure is set to zero for all assets.
        sector_map : dict, optional
            Ticker → sector.  Defaults to ``Settings.SECTOR_MAP``.

        Returns
        -------
        B : pd.DataFrame
            Exposure matrix (tickers × factors).
        reference_sector : str
            Sector used as reference (excluded from dummies).
        """
        cls = StructuralRiskModel
        sector_map = sector_map or Settings.SECTOR_MAP
        tickers = returns.columns.tolist()

        exposures = {}

        # -- 1. Intercept --
        exposures["Intercept"] = pd.Series(1.0, index=tickers)

        # -- 2. Market Beta (z-scored) --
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

        exposures["MktBeta"] = cls._zscore(
            raw_beta.reindex(tickers).fillna(1.0)
        )

        # VALIDATION: Check beta distribution
        beta_raw_values = raw_beta.reindex(tickers).fillna(1.0)
        if np.all(beta_raw_values == 1.0):
            logger.error(
                "All betas defaulted to 1.0 (regression failed for all assets)"
            )
            raise DataIntegrityError("Beta regression failed: all betas at default value")

        logger.info(
            f"Beta distribution: mean={beta_raw_values.mean():.2f}, "
            f"std={beta_raw_values.std():.2f}, "
            f"range=[{beta_raw_values.min():.2f}, {beta_raw_values.max():.2f}]"
        )

        # -- 3. Momentum — 12-1 skip-month (z-scored) --
        skip = cls.DEFAULT_MOM_SKIP
        lookback = cls.DEFAULT_MOM_LOOKBACK
        if prices is not None and len(prices) > lookback + skip:
            p = prices.reindex(columns=tickers)
            p_end = p.iloc[-skip - 1]
            p_start = p.iloc[-lookback - skip]
            mom = (p_end / p_start - 1).replace(
                [np.inf, -np.inf], np.nan
            )
            exposures["Momentum"] = cls._zscore(mom)
        elif len(returns) >= 126:
            mom_proxy = (1 + returns.iloc[-126:]).prod() - 1
            exposures["Momentum"] = cls._zscore(mom_proxy)
        else:
            exposures["Momentum"] = pd.Series(0.0, index=tickers)

        # -- 4. Value — earnings yield (z-scored) --
        if pe_ratios is not None:
            pe = pe_ratios.reindex(tickers)
            ey = 1.0 / pe.where(pe > 0, np.nan)
            exposures["Value"] = cls._zscore(ey.fillna(0.0))
        else:
            exposures["Value"] = pd.Series(0.0, index=tickers)

        # -- 5. Sector dummies (K-1, drop reference) --
        ticker_sectors = [
            sector_map.get(str(t), "Other") for t in tickers
        ]
        all_sectors = sorted(set(ticker_sectors))
        reference_sector = all_sectors[0]

        for s in all_sectors:
            if s == reference_sector:
                continue
            exposures[f"Sector_{s}"] = pd.Series(
                [1.0 if ts == s else 0.0 for ts in ticker_sectors],
                index=tickers,
            )

        B = pd.DataFrame(exposures, index=tickers).fillna(0.0)

        logger.info(
            "Factor exposures: %d assets × %d factors "
            "(reference_sector=%s)",
            len(tickers), len(B.columns), reference_sector,
        )
        return B, reference_sector

    # ------------------------------------------------------------------
    # Factor Return Estimation (Cross-Sectional OLS)
    # ------------------------------------------------------------------

    @staticmethod
    def estimate_factor_returns(
        returns: pd.DataFrame,
        B: pd.DataFrame,
        window: Optional[int] = None,
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Estimate factor returns via cross-sectional OLS at each date.

            R_t = B f_t + ε_t   =>   f_t = (B^T B)^{-1} B^T R_t

        Parameters
        ----------
        returns : pd.DataFrame   (dates × tickers)
        B : pd.DataFrame         (tickers × factors)
        window : int, optional   Trailing window; default = all dates.

        Returns
        -------
        factor_returns : pd.DataFrame   (dates × factors)
        residuals : pd.DataFrame        (dates × tickers)
        """
        common = B.index.intersection(returns.columns)
        B_vals = B.loc[common].values.astype(np.float64)
        R_aligned = returns[common.tolist()]

        if window is not None:
            R_aligned = R_aligned.iloc[-window:]

        # OLS projection: f = (B^T B)^{-1} B^T R  at each date
        try:
            proj = np.linalg.solve(
                B_vals.T @ B_vals, B_vals.T
            )  # K × N
        except np.linalg.LinAlgError:
            proj = np.linalg.pinv(B_vals)  # K × N fallback

        R_vals = R_aligned.fillna(0.0).values  # T × N
        F_vals = R_vals @ proj.T               # T × K
        E_vals = R_vals - F_vals @ B_vals.T    # T × N

        factor_returns = pd.DataFrame(
            F_vals, index=R_aligned.index, columns=B.columns,
        )
        residuals = pd.DataFrame(
            E_vals, index=R_aligned.index, columns=common,
        )

        logger.info(
            "Factor returns estimated: %d dates × %d factors",
            len(factor_returns), len(B.columns),
        )
        return factor_returns, residuals

    # ------------------------------------------------------------------
    # Full Model Estimation
    # ------------------------------------------------------------------

    @staticmethod
    def estimate(
        returns: pd.DataFrame,
        market_returns: pd.Series,
        prices: Optional[pd.DataFrame] = None,
        pe_ratios: Optional[pd.Series] = None,
        sector_map: Optional[dict] = None,
        window: Optional[int] = None,
    ) -> dict:
        """
        Full structural risk model estimation.

        1. Compute factor exposures B.
        2. Estimate factor returns F via cross-sectional OLS.
        3. Factor covariance: Σ_F = Cov(F).
        4. Idiosyncratic covariance: Σ_ε = LedoitWolf(ε) — full
           shrinkage on the residual cross-covariance, not just
           the diagonal.
        5. Reconstruct: Σ = B Σ_F B^T + Σ_ε.

        Returns
        -------
        dict
            covariance       : N×N PSD full covariance
            factor_cov       : K×K factor covariance
            idio_cov         : N×N LW-shrunk residual covariance
            systematic_cov   : N×N systematic component (B Σ_F B^T)
            exposures        : pd.DataFrame — B
            factor_returns   : pd.DataFrame — F
            residuals        : pd.DataFrame — ε
            reference_sector : str
            tickers          : list
            risk_decomp      : dict with variance attribution
        """
        cls = StructuralRiskModel

        # Step 1 — Exposures
        B, ref_sector = cls.compute_exposures(
            returns, market_returns, prices, pe_ratios, sector_map,
        )

        # Step 2 — Factor returns & residuals
        F, eps = cls.estimate_factor_returns(returns, B, window)

        # Step 3 — Factor covariance (K × K)
        F_vals = F.fillna(0.0).values
        Sigma_F = np.cov(F_vals, rowvar=False)
        if Sigma_F.ndim == 0:
            Sigma_F = np.array([[float(Sigma_F)]])

        # Step 4 — Idiosyncratic covariance with LW shrinkage (N × N)
        eps_vals = eps.fillna(0.0).values
        if eps_vals.shape[0] > eps_vals.shape[1]:
            lw = LedoitWolf().fit(eps_vals)
            Sigma_eps = lw.covariance_
            lw_shrinkage = lw.shrinkage_
        else:
            # T < N: LW may struggle; use heavy shrinkage
            Sigma_eps = np.diag(np.var(eps_vals, axis=0))
            lw_shrinkage = 1.0
            logger.warning(
                "T (%d) < N (%d): using diagonal idiosyncratic covariance",
                eps_vals.shape[0], eps_vals.shape[1],
            )

        logger.info(
            "Idiosyncratic LW shrinkage: %.4f", lw_shrinkage,
        )

        # Step 5 — Reconstruct
        common = B.index.intersection(eps.columns)
        B_aligned = B.loc[common].values.astype(np.float64)

        Sigma_sys = B_aligned @ Sigma_F @ B_aligned.T  # N × N
        Sigma_full = Sigma_sys + Sigma_eps

        # Symmetrise and ensure PD
        Sigma_full = (Sigma_full + Sigma_full.T) / 2
        min_eig = np.linalg.eigvalsh(Sigma_full).min()
        if min_eig < 1e-10:
            Sigma_full += np.eye(len(common)) * (1e-10 - min_eig)

        # Variance attribution
        total_var = np.trace(Sigma_full)
        sys_var = np.trace(Sigma_sys)
        idio_var = np.trace(Sigma_eps)

        logger.info(
            "Structural model: systematic=%.1f%%  idiosyncratic=%.1f%%  "
            "factors=%d  LW=%.4f",
            100 * sys_var / max(total_var, 1e-12),
            100 * idio_var / max(total_var, 1e-12),
            len(B.columns), lw_shrinkage,
        )

        return {
            "covariance": Sigma_full,
            "factor_cov": Sigma_F,
            "idio_cov": Sigma_eps,
            "systematic_cov": Sigma_sys,
            "exposures": B.loc[common],
            "factor_returns": F,
            "residuals": eps,
            "reference_sector": ref_sector,
            "tickers": common.tolist(),
            "risk_decomp": {
                "systematic_pct": float(sys_var / max(total_var, 1e-12)),
                "idiosyncratic_pct": float(idio_var / max(total_var, 1e-12)),
                "n_factors": len(B.columns),
                "lw_shrinkage": lw_shrinkage,
            },
        }

    # ------------------------------------------------------------------
    # Cholesky (for CVXPY integration)
    # ------------------------------------------------------------------

    @staticmethod
    def safe_cholesky(Sigma: np.ndarray) -> np.ndarray:
        """
        Cholesky with progressive ridge regularisation.
        Returns lower-triangular L such that Σ = L L^T.
        """
        Sigma = (Sigma + Sigma.T) / 2
        N = Sigma.shape[0]
        for ridge in (0.0, 1e-10, 1e-8, 1e-6):
            try:
                return np.linalg.cholesky(Sigma + ridge * np.eye(N))
            except np.linalg.LinAlgError:
                continue
        vals, vecs = np.linalg.eigh(Sigma)
        vals = np.maximum(vals, 1e-6)
        fixed = vecs @ np.diag(vals) @ vecs.T
        return np.linalg.cholesky((fixed + fixed.T) / 2)


# ======================================================================
# StressTestSuite
# ======================================================================

class StressTestSuite:
    """
    Nonlinear stress testing and historical scenario replay.

    Replaces linear beta-scaling with two complementary approaches:

    1. **Covariance stressing** — increases all pairwise correlations
       to a stressed level and amplifies volatilities.  The stressed
       covariance produces VaR, CVaR, and expected maximum drawdown
       estimates that capture the nonlinear risk amplification during
       crises (correlation spikes + vol explosions).

    2. **Historical scenario replay** — projects canonical factor
       return vectors from past crises (2008 Lehman, 2020 COVID,
       2022 Inflation) through the structural factor model:
           R_portfolio = w^T (B @ f_scenario)
       giving asset-level P&L attribution via interpretable factor
       contributions.
    """

    # ------------------------------------------------------------------
    # Historical Scenario Factor Returns
    #
    # Calibrated from market data and academic literature.
    #
    #   intercept     : market-wide return (average-exposure asset
    #                   in the reference sector)
    #   MktBeta       : high-beta vs low-beta spread per z-score
    #   Momentum      : high-momentum vs low-momentum spread per z-score
    #   Value         : high-value vs low-value spread per z-score
    #   sector_excess : sector-specific excess return beyond the
    #                   market-wide intercept (absolute, not relative
    #                   to reference; code handles the conversion)
    # ------------------------------------------------------------------

    SCENARIOS: Dict[str, dict] = {
        "2008_lehman": {
            "label": "Lehman Brothers Collapse (Sep-Oct 2008)",
            "period": ("2008-09-15", "2008-10-31"),
            "intercept": -0.28,
            "MktBeta": -0.12,
            "Momentum": -0.18,
            "Value": 0.04,
            "sector_excess": {
                "Finance": -0.22, "Payments": -0.10,
                "Fintech": -0.15, "Energy": -0.08,
                "Industrials": -0.06, "Auto": -0.15,
                "Tech": -0.03, "Semi": -0.05,
                "Consumer": -0.02, "Healthcare": 0.04,
                "Communications": 0.02, "Entertainment": -0.05,
                "Quantum": -0.10, "AI": -0.10,
                "Aerospace": -0.08,
            },
        },
        "2020_covid": {
            "label": "COVID-19 Crash (Feb-Mar 2020)",
            "period": ("2020-02-20", "2020-03-23"),
            "intercept": -0.34,
            "MktBeta": -0.08,
            "Momentum": -0.06,
            "Value": -0.12,
            "sector_excess": {
                "Energy": -0.18, "Entertainment": -0.12,
                "Industrials": -0.08, "Auto": -0.10,
                "Finance": -0.06, "Consumer": -0.04,
                "Fintech": -0.08, "Aerospace": -0.10,
                "Quantum": -0.15, "AI": -0.05,
                "Tech": 0.06, "Semi": 0.04,
                "Healthcare": 0.08, "Communications": 0.02,
                "Payments": 0.03,
            },
        },
        "2022_inflation": {
            "label": "Inflation Shock / Rate Hiking (Jun-Sep 2022)",
            "period": ("2022-06-01", "2022-09-30"),
            "intercept": -0.18,
            "MktBeta": -0.04,
            "Momentum": -0.06,
            "Value": 0.08,
            "sector_excess": {
                "Energy": 0.15, "Finance": 0.04,
                "Healthcare": 0.02, "Communications": 0.00,
                "Consumer": -0.02, "Industrials": -0.03,
                "Payments": -0.04, "Entertainment": -0.06,
                "Aerospace": -0.06, "Auto": -0.08,
                "Fintech": -0.10, "Tech": -0.10,
                "Semi": -0.12, "AI": -0.15,
                "Quantum": -0.20,
            },
        },
    }

    # ------------------------------------------------------------------
    # Covariance Stressing
    # ------------------------------------------------------------------

    @staticmethod
    def stress_covariance(
        Sigma: np.ndarray,
        stressed_corr: float = 0.8,
        vol_multiplier: float = 2.0,
    ) -> np.ndarray:
        """
        Build a stressed covariance matrix.

        1. Extract per-asset volatilities σ_i = √(Σ_{ii}).
        2. Scale:  σ_i^* = vol_multiplier × σ_i.
        3. Set all pairwise correlations to ``stressed_corr``.
        4. Reconstruct:  Σ^* = diag(σ^*) C^* diag(σ^*)

        The uniform-correlation matrix C^* is PD whenever
        ρ > −1/(n−1), which holds for any ρ ≥ 0.

        Returns
        -------
        np.ndarray   N × N stressed covariance (PD, symmetric)
        """
        n = Sigma.shape[0]

        vols = np.sqrt(np.maximum(np.diag(Sigma), 1e-16))
        stressed_vols = vols * vol_multiplier

        C_stressed = np.full((n, n), stressed_corr)
        np.fill_diagonal(C_stressed, 1.0)

        D = np.diag(stressed_vols)
        Sigma_stressed = D @ C_stressed @ D

        return (Sigma_stressed + Sigma_stressed.T) / 2

    # ------------------------------------------------------------------
    # Nonlinear Market Shock
    # ------------------------------------------------------------------

    @staticmethod
    def market_shock(
        weights: pd.Series,
        Sigma: np.ndarray,
        stressed_corr: float = 0.8,
        vol_multiplier: float = 2.0,
        horizon_days: int = 21,
    ) -> dict:
        """
        Nonlinear market shock using covariance stressing.

        Does NOT use linear beta scaling.  Instead:

        1. Stresses the covariance matrix (ρ→0.8, σ→2σ).
        2. Computes portfolio variance under the stressed covariance.
        3. Derives VaR, CVaR (expected shortfall), and an analytical
           estimate of expected maximum drawdown over the horizon.

        Drawdown estimate uses the Magdon-Ismail (2004) approximation
        for a zero-drift process:
            E[MaxDD_T] ≈ σ √(2 T ln T)

        Returns
        -------
        dict
            stressed_daily_vol, stressed_annual_vol,
            var_95_1d, var_99_1d, cvar_95_1d,
            expected_max_drawdown, horizon_days,
            vol_ratio (stressed / normal),
            marginal_risk (per-asset risk contribution)
        """
        cls = StressTestSuite

        w = weights.values.astype(np.float64)

        # Normal risk
        normal_var = float(w @ Sigma @ w)
        normal_vol = np.sqrt(max(normal_var, 1e-16))

        # Stressed covariance & risk
        Sigma_stressed = cls.stress_covariance(
            Sigma, stressed_corr, vol_multiplier,
        )
        stressed_var = float(w @ Sigma_stressed @ w)
        stressed_daily_vol = np.sqrt(max(stressed_var, 1e-16))
        stressed_annual_vol = stressed_daily_vol * np.sqrt(252)

        # Parametric Gaussian VaR
        var_95 = 1.645 * stressed_daily_vol
        var_99 = 2.326 * stressed_daily_vol

        # CVaR (Expected Shortfall) at 95%:
        #   CVaR_α = σ · φ(Φ⁻¹(α)) / (1 − α)
        cvar_95 = stressed_daily_vol * norm.pdf(norm.ppf(0.95)) / 0.05

        # Expected max drawdown: Magdon-Ismail zero-drift approximation
        T = max(horizon_days, 2)
        e_mdd = stressed_daily_vol * np.sqrt(2 * T * np.log(T))

        vol_ratio = stressed_daily_vol / max(normal_vol, 1e-12)

        # Marginal risk contribution under stress
        mrc = (Sigma_stressed @ w) / max(stressed_daily_vol, 1e-12)

        return {
            "stressed_daily_vol": float(stressed_daily_vol),
            "stressed_annual_vol": float(stressed_annual_vol),
            "var_95_1d": float(var_95),
            "var_99_1d": float(var_99),
            "cvar_95_1d": float(cvar_95),
            "expected_max_drawdown": float(e_mdd),
            "horizon_days": horizon_days,
            "vol_ratio": float(vol_ratio),
            "normal_daily_vol": float(normal_vol),
            "marginal_risk": pd.Series(mrc, index=weights.index),
        }

    # ------------------------------------------------------------------
    # Historical Scenario Replay
    # ------------------------------------------------------------------

    @staticmethod
    def _build_factor_vector(
        scenario: dict,
        B: pd.DataFrame,
        reference_sector: str,
    ) -> np.ndarray:
        """
        Convert a scenario definition into a factor return vector
        aligned with the columns of B.

        The intercept absorbs the market-wide return plus the reference
        sector's excess.  Each sector dummy factor return is expressed
        relative to the reference sector.
        """
        f = np.zeros(len(B.columns))

        sector_excess = scenario.get("sector_excess", {})
        ref_excess = sector_excess.get(reference_sector, 0.0)

        for i, col in enumerate(B.columns):
            if col == "Intercept":
                f[i] = scenario.get("intercept", 0.0) + ref_excess
            elif col in ("MktBeta", "Momentum", "Value"):
                f[i] = scenario.get(col, 0.0)
            elif col.startswith("Sector_"):
                sector_name = col[len("Sector_"):]
                f[i] = sector_excess.get(sector_name, 0.0) - ref_excess

        return f

    @staticmethod
    def replay_scenario(
        weights: pd.Series,
        B: pd.DataFrame,
        reference_sector: str,
        scenario_name: str,
    ) -> dict:
        """
        Replay a historical scenario through the structural factor model.

            asset_return_i  = B_i · f_scenario
            portfolio_return = w^T · asset_returns

        Provides full factor-level P&L attribution: for each factor k,
        the contribution is  Σ_i  w_i · B_{ik} · f_k.

        Parameters
        ----------
        weights : pd.Series         (ticker-indexed)
        B : pd.DataFrame            exposure matrix from StructuralRiskModel
        reference_sector : str       from compute_exposures
        scenario_name : str          key into SCENARIOS

        Returns
        -------
        dict
            scenario_label, period,
            portfolio_return, asset_returns (pd.Series),
            factor_contributions (dict),
            worst_positions, best_positions (lists)
        """
        cls = StressTestSuite

        if scenario_name not in cls.SCENARIOS:
            raise ValueError(
                f"Unknown scenario '{scenario_name}'.  "
                f"Available: {list(cls.SCENARIOS.keys())}"
            )

        scenario = cls.SCENARIOS[scenario_name]

        # Align
        common = weights.index.intersection(B.index)
        w = weights.loc[common].values.astype(np.float64)
        B_aligned = B.loc[common].values.astype(np.float64)

        # Factor return vector
        f = cls._build_factor_vector(scenario, B, reference_sector)

        # Asset returns: R = B @ f
        asset_ret_vals = B_aligned @ f

        # Portfolio return
        port_return = float(w @ asset_ret_vals)

        # Factor-level P&L attribution
        factor_contributions: Dict[str, float] = {}
        for j, col in enumerate(B.columns):
            factor_contributions[col] = float(
                w @ (B_aligned[:, j] * f[j])
            )

        asset_returns = pd.Series(asset_ret_vals, index=common)

        # Position-level P&L
        position_pnl = pd.Series(w * asset_ret_vals, index=common)
        worst5 = position_pnl.nsmallest(5)
        best5 = position_pnl.nlargest(5)

        return {
            "scenario_label": scenario.get("label", scenario_name),
            "period": scenario.get("period", ("", "")),
            "portfolio_return": port_return,
            "asset_returns": asset_returns,
            "factor_contributions": factor_contributions,
            "worst_positions": [
                (t, f"{v * 100:+.2f}%") for t, v in worst5.items()
            ],
            "best_positions": [
                (t, f"{v * 100:+.2f}%") for t, v in best5.items()
            ],
        }

    # ------------------------------------------------------------------
    # Full Suite
    # ------------------------------------------------------------------

    @staticmethod
    def full_suite(
        weights: pd.Series,
        Sigma: np.ndarray,
        B: pd.DataFrame,
        reference_sector: str,
        stressed_corr: float = 0.8,
        vol_multiplier: float = 2.0,
        horizon_days: int = 21,
    ) -> dict:
        """
        Run the complete stress test suite.

        1. Covariance-stressed market shock (nonlinear).
        2. All three historical scenario replays.

        Returns
        -------
        dict
            market_shock : dict  — covariance-stressed risk metrics
            scenarios    : dict  — {name: scenario result dict}
        """
        cls = StressTestSuite

        ms = cls.market_shock(
            weights, Sigma,
            stressed_corr=stressed_corr,
            vol_multiplier=vol_multiplier,
            horizon_days=horizon_days,
        )

        scenarios: Dict[str, dict] = {}
        for name in cls.SCENARIOS:
            scenarios[name] = cls.replay_scenario(
                weights, B, reference_sector, name,
            )

        return {
            "market_shock": ms,
            "scenarios": scenarios,
        }


# ======================================================================
# StableRiskEngine — Phase 3
#
# Upgrades over StructuralRiskModel (Phase 4):
#   1. Ridge regression for factor return estimation
#   2. Strictly diagonal residual covariance
# ======================================================================

class StableRiskEngine:
    """
    Stabilised structural factor risk model: R = B F + ε.

    Upgrades over ``StructuralRiskModel``:

    1. **Ridge Factor Estimation**

       Replace OLS with Ridge regression for cross-sectional factor
       return estimation::

           f_t = (B^T B + λ I)^{-1} B^T R_t

       The regularisation term λ I stabilises the matrix inversion when
       factor exposures are near-collinear — a common occurrence when
       sector dummies are correlated with style factors (e.g., all
       Finance names having similar betas).

       λ is set adaptively: ``λ = ridge_alpha · trace(B^T B) / K``,
       scaling with the data magnitude so the regularisation is
       dimensionless.

    2. **Strictly Diagonal Residual Covariance**

       Force ``Σ_ε = diag(σ_i²)`` instead of applying Ledoit-Wolf
       to the full residual cross-covariance.

       Rationale: the factor model is designed to capture ALL
       cross-sectional dependence through the factors.  Any residual
       cross-correlation indicates either missing factors or model
       misspecification — not genuine idiosyncratic structure.
       Allowing non-diagonal Σ_ε via LW shrinkage contradicts the
       model's structural assumption and can introduce spurious
       risk linkages between unrelated names.

       The diagonal form also guarantees PD Σ_ε and avoids the
       T < N singularity problem entirely.

    Interface
    ---------
    Drop-in replacement for ``StructuralRiskModel.estimate()``.
    Same input/output contract.
    """

    DEFAULT_RIDGE_ALPHA: float = 0.01   # λ = alpha * trace(B^TB) / K

    # ------------------------------------------------------------------
    # Ridge-Regularised Factor Return Estimation
    # ------------------------------------------------------------------

    @staticmethod
    def estimate_factor_returns(
        returns: pd.DataFrame,
        B: pd.DataFrame,
        window: Optional[int] = None,
        ridge_alpha: Optional[float] = None,
    ) -> Tuple[pd.DataFrame, pd.DataFrame, dict]:
        """
        Estimate factor returns via Ridge cross-sectional regression.

            f_t = (B^T B + λ I)^{-1} B^T R_t

        Parameters
        ----------
        returns : pd.DataFrame   (dates × tickers)
        B : pd.DataFrame         (tickers × factors)
        window : int, optional   Trailing window; default = all dates.
        ridge_alpha : float      Regularisation strength (default 0.01).

        Returns
        -------
        factor_returns : pd.DataFrame   (dates × factors)
        residuals : pd.DataFrame        (dates × tickers)
        ridge_info : dict               Diagnostics (λ, condition numbers)
        """
        cls = StableRiskEngine
        ridge_alpha = (
            ridge_alpha if ridge_alpha is not None
            else cls.DEFAULT_RIDGE_ALPHA
        )

        common = B.index.intersection(returns.columns)
        B_vals = B.loc[common].values.astype(np.float64)
        R_aligned = returns[common.tolist()]

        if window is not None:
            R_aligned = R_aligned.iloc[-window:]

        K = B_vals.shape[1]
        BtB = B_vals.T @ B_vals

        # Scale-adaptive ridge: λ ∝ mean diagonal of B^T B
        ridge_lambda = ridge_alpha * np.trace(BtB) / K

        # Condition number diagnostics
        cond_ols = float(np.linalg.cond(BtB))
        cond_ridge = float(np.linalg.cond(BtB + ridge_lambda * np.eye(K)))

        # Ridge projection: (B^T B + λI)^{-1} B^T
        proj = np.linalg.solve(
            BtB + ridge_lambda * np.eye(K), B_vals.T,
        )  # K × N

        R_vals = R_aligned.fillna(0.0).values  # T × N
        F_vals = R_vals @ proj.T               # T × K
        E_vals = R_vals - F_vals @ B_vals.T    # T × N

        factor_returns = pd.DataFrame(
            F_vals, index=R_aligned.index, columns=B.columns,
        )
        residuals = pd.DataFrame(
            E_vals, index=R_aligned.index, columns=common,
        )

        ridge_info = {
            "ridge_lambda": ridge_lambda,
            "ridge_alpha": ridge_alpha,
            "cond_ols": cond_ols,
            "cond_ridge": cond_ridge,
            "cond_improvement": cond_ols / max(cond_ridge, 1e-12),
        }

        logger.info(
            "Ridge factor returns: %d dates × %d factors  "
            "λ=%.6f  cond(B^TB): %.0f → %.0f (%.1fx improvement)",
            len(factor_returns), K, ridge_lambda,
            cond_ols, cond_ridge, ridge_info["cond_improvement"],
        )
        return factor_returns, residuals, ridge_info

    # ------------------------------------------------------------------
    # Full Model Estimation
    # ------------------------------------------------------------------

    @staticmethod
    def estimate(
        returns: pd.DataFrame,
        market_returns: pd.Series,
        prices: Optional[pd.DataFrame] = None,
        pe_ratios: Optional[pd.Series] = None,
        sector_map: Optional[dict] = None,
        window: Optional[int] = None,
        ridge_alpha: Optional[float] = None,
    ) -> dict:
        """
        Full stable risk model estimation.

        1. Compute factor exposures B (delegates to StructuralRiskModel).
        2. Estimate factor returns F via Ridge regression.
        3. Factor covariance: Σ_F = Cov(F).
        4. **Strictly diagonal** idiosyncratic: Σ_ε = diag(σ_i²).
        5. Reconstruct: Σ = B Σ_F B^T + Σ_ε.

        Returns
        -------
        dict
            Same contract as ``StructuralRiskModel.estimate()`` plus
            ``ridge_info`` diagnostics and ``idio_type = "diagonal"``.
        """
        cls = StableRiskEngine

        # Step 1 — Exposures (reuse Phase 4 logic)
        B, ref_sector = StructuralRiskModel.compute_exposures(
            returns, market_returns, prices, pe_ratios, sector_map,
        )

        # Step 2 — Ridge factor returns
        F, eps, ridge_info = cls.estimate_factor_returns(
            returns, B, window, ridge_alpha,
        )

        # Step 3 — Factor covariance (K × K)
        F_vals = F.fillna(0.0).values
        Sigma_F = np.cov(F_vals, rowvar=False)
        if Sigma_F.ndim == 0:
            Sigma_F = np.array([[float(Sigma_F)]])

        # Step 4 — Strictly diagonal idiosyncratic covariance
        # No LW shrinkage — by design, all cross-sectional dependence
        # is captured by the factor model.  Residuals are per-asset
        # noise with variance σ_i² estimated from the time series.
        eps_vals = eps.fillna(0.0).values
        idio_var = np.var(eps_vals, axis=0, ddof=1)
        idio_var = np.maximum(idio_var, 1e-10)  # floor
        Sigma_eps = np.diag(idio_var)

        # Step 5 — Reconstruct
        common = B.index.intersection(eps.columns)
        B_aligned = B.loc[common].values.astype(np.float64)

        Sigma_sys = B_aligned @ Sigma_F @ B_aligned.T  # N × N
        Sigma_full = Sigma_sys + Sigma_eps

        # Symmetrise and ensure PD
        Sigma_full = (Sigma_full + Sigma_full.T) / 2

        # VALIDATION: Check determinant before PD guarantee
        det = np.linalg.det(Sigma_full)
        if abs(det) < 1e-20:
            logger.error(
                f"Covariance matrix near-singular: det={det:.2e} "
                "(degenerate risk model)"
            )
            raise DataIntegrityError(
                f"Covariance determinant too low: {det:.2e} (singular matrix)"
            )

        logger.debug(f"Covariance determinant: {det:.4e}")

        min_eig = np.linalg.eigvalsh(Sigma_full).min()
        if min_eig < 1e-10:
            Sigma_full += np.eye(len(common)) * (1e-10 - min_eig)

        # Variance attribution
        total_var = np.trace(Sigma_full)
        sys_var = np.trace(Sigma_sys)
        idio_var_total = np.trace(Sigma_eps)
        cond_sigma = float(np.linalg.cond(Sigma_full))

        # Verify diagonal structure
        off_diag_norm = np.linalg.norm(
            Sigma_eps - np.diag(np.diag(Sigma_eps))
        )

        logger.info(
            "StableRiskEngine: systematic=%.1f%%  idiosyncratic=%.1f%%  "
            "factors=%d  cond(Sigma)=%.0f  "
            "Sigma_eps=diagonal (off_diag=%.2e)",
            100 * sys_var / max(total_var, 1e-12),
            100 * idio_var_total / max(total_var, 1e-12),
            len(B.columns), cond_sigma, off_diag_norm,
        )

        return {
            "covariance": Sigma_full,
            "factor_cov": Sigma_F,
            "idio_cov": Sigma_eps,
            "systematic_cov": Sigma_sys,
            "exposures": B.loc[common],
            "factor_returns": F,
            "residuals": eps,
            "reference_sector": ref_sector,
            "tickers": common.tolist(),
            "ridge_info": ridge_info,
            "risk_decomp": {
                "systematic_pct": float(
                    sys_var / max(total_var, 1e-12)
                ),
                "idiosyncratic_pct": float(
                    idio_var_total / max(total_var, 1e-12)
                ),
                "n_factors": len(B.columns),
                "condition_number": cond_sigma,
                "idio_type": "diagonal",
            },
        }

    @staticmethod
    def validate_covariance(Sigma: np.ndarray, tickers: list, context: str = "") -> None:
        """
        Validate covariance matrix is PSD with non-zero diagonal.

        Phase 8+ Remediation: Covariance integrity gate to prevent optimizer failures.

        Parameters
        ----------
        Sigma : np.ndarray
            N x N covariance matrix
        tickers : list
            Asset identifiers
        context : str
            Description for error messages

        Raises
        ------
        DataIntegrityError
            If covariance fails validation checks
        """
        n = len(tickers)

        # Check shape
        if Sigma.shape != (n, n):
            raise DataIntegrityError(
                f"{context}: Covariance shape mismatch: {Sigma.shape} != ({n}, {n})"
            )

        # Check symmetry
        if not np.allclose(Sigma, Sigma.T, atol=1e-8):
            max_asym = np.abs(Sigma - Sigma.T).max()
            raise DataIntegrityError(
                f"{context}: Covariance not symmetric (max asymmetry: {max_asym:.2e})"
            )

        # Check diagonal elements
        diag_elements = np.diag(Sigma)
        zero_diag = np.where(diag_elements < 1e-14)[0]
        if len(zero_diag) > 0:
            raise DataIntegrityError(
                f"{context}: Zero diagonal elements detected: "
                f"{[tickers[i] for i in zero_diag[:5]]}"
            )

        # Check positive semi-definite
        min_eig = np.linalg.eigvalsh(Sigma).min()
        if min_eig < -1e-8:
            raise DataIntegrityError(
                f"{context}: Covariance not PSD (min eigenvalue: {min_eig:.2e})"
            )

        # Warn if nearly singular
        cond_number = np.linalg.cond(Sigma)
        if cond_number > 1e10:
            logger.warning(
                f"{context}: Covariance ill-conditioned (cond={cond_number:.2e})"
            )

        # Log diagnostics
        trace = np.trace(Sigma)
        logger.info(
            f"{context}: Covariance valid: "
            f"trace={trace:.4f}, min_eig={min_eig:.2e}, cond={cond_number:.2e}"
        )

    @staticmethod
    def estimate_orthogonal(
        returns: pd.DataFrame,
        market_returns: pd.Series,
        sector_map: Optional[dict] = None,
        window: Optional[int] = None,
        ridge_alpha: Optional[float] = None,
    ) -> dict:
        """
        Phase 6 orthogonal risk model estimation.

        Uses ONLY factors independent of alpha signals:
          - Intercept + Market Beta + Sector Dummies

        Excludes Momentum and Value to avoid circularity with alpha.

        Parameters
        ----------
        returns : pd.DataFrame
            Daily returns (dates × tickers).
        market_returns : pd.Series
            Benchmark returns.
        sector_map : dict, optional
            Ticker → sector mapping.
        window : int, optional
            Trailing window for factor estimation.
        ridge_alpha : float, optional
            Ridge regularization parameter.

        Returns
        -------
        dict
            Same contract as ``estimate()`` with orthogonal factors only.
        """
        cls = StableRiskEngine

        # Step 1 — Orthogonal Exposures (no momentum/value)
        B, ref_sector = StructuralRiskModel.compute_exposures_orthogonal(
            returns, market_returns, sector_map,
        )

        # Step 2 — Ridge factor returns
        F, eps, ridge_info = cls.estimate_factor_returns(
            returns, B, window, ridge_alpha,
        )

        # Step 3 — Factor covariance (K × K)
        F_vals = F.fillna(0.0).values
        Sigma_F = np.cov(F_vals, rowvar=False)
        if Sigma_F.ndim == 0:
            Sigma_F = np.array([[float(Sigma_F)]])

        # Step 4 — Strictly diagonal idiosyncratic covariance
        eps_vals = eps.fillna(0.0).values
        idio_var = np.var(eps_vals, axis=0, ddof=1)
        idio_var = np.maximum(idio_var, 1e-10)
        Sigma_eps = np.diag(idio_var)

        # Step 5 — Reconstruct
        common = B.index.intersection(eps.columns)
        B_aligned = B.loc[common].values.astype(np.float64)

        Sigma_sys = B_aligned @ Sigma_F @ B_aligned.T
        Sigma_full = Sigma_sys + Sigma_eps

        # Symmetrise and ensure PD
        Sigma_full = (Sigma_full + Sigma_full.T) / 2
        min_eig = np.linalg.eigvalsh(Sigma_full).min()
        if min_eig < 1e-10:
            Sigma_full += np.eye(len(common)) * (1e-10 - min_eig)

        # Variance attribution
        total_var = np.trace(Sigma_full)
        sys_var = np.trace(Sigma_sys)
        idio_var_total = np.trace(Sigma_eps)
        cond_sigma = float(np.linalg.cond(Sigma_full))

        logger.info(
            "StableRiskEngine (orthogonal): systematic=%.1f%%  "
            "idiosyncratic=%.1f%%  factors=%d  cond(Sigma)=%.0f "
            "[Phase 6: NO momentum/value]",
            100 * sys_var / max(total_var, 1e-12),
            100 * idio_var_total / max(total_var, 1e-12),
            len(B.columns), cond_sigma,
        )

        return {
            "covariance": Sigma_full,
            "factor_cov": Sigma_F,
            "idio_cov": Sigma_eps,
            "systematic_cov": Sigma_sys,
            "exposures": B.loc[common],
            "factor_returns": F,
            "residuals": eps,
            "reference_sector": ref_sector,
            "tickers": common.tolist(),
            "ridge_info": ridge_info,
            "risk_decomp": {
                "systematic_pct": float(
                    sys_var / max(total_var, 1e-12)
                ),
                "idiosyncratic_pct": float(
                    idio_var_total / max(total_var, 1e-12)
                ),
                "n_factors": len(B.columns),
                "condition_number": cond_sigma,
                "idio_type": "diagonal",
                "orthogonal": True,
            },
        }

    # ------------------------------------------------------------------
    # Cholesky (for CVXPY integration)
    # ------------------------------------------------------------------

    safe_cholesky = staticmethod(StructuralRiskModel.safe_cholesky)


# ======================================================================
# TailRiskDiagnostics — Phase 3
#
# Fat-tail stress testing via multivariate t-distribution simulation.
# ======================================================================

class TailRiskDiagnostics:
    """
    Non-parametric fat-tail stress testing via Monte Carlo simulation.

    Replaces parametric Gaussian assumptions with a multivariate
    t-distribution fit that captures:

    - **Heavy tails**: kurtosis > 3 (joint extreme events are more
      likely than under a Gaussian)
    - **Tail dependence**: large simultaneous losses across assets
      during crises
    - **CVaR (Expected Shortfall)**: a coherent risk measure that
      answers "given we're in the worst α% of outcomes, what's the
      expected loss?"

    Workflow
    --------
    1. ``fit_multivariate_t`` — Estimate degrees of freedom (df) from
       excess kurtosis, location from mean, and shape from scaled
       sample covariance.
    2. ``simulate_portfolio`` — Draw 10,000 × horizon_days samples from
       the fitted multivariate t, compound daily returns, compute
       portfolio P&L for each path.
    3. ``compute_risk_measures`` — Extract VaR, CVaR, and tail
       statistics from the simulated distribution.
    4. ``full_diagnostics`` — Run all of the above with a Gaussian
       comparison to quantify the fat-tail penalty.
    """

    DEFAULT_N_SIMS: int = 10_000
    DEFAULT_HORIZON: int = 21       # trading days (~1 month)
    DEFAULT_CONFIDENCE: float = 0.95
    DF_FLOOR: float = 3.0           # min degrees of freedom
    DF_CEIL: float = 100.0          # max (≈ normal)

    @staticmethod
    def verify_portfolio_risk(
        weights: pd.Series,
        cov: np.ndarray,
        beta: pd.Series,
        epsilon: float = 1e-6
    ) -> None:
        """
        Verify portfolio risk metrics for degenerate cases.

        Parameters
        ----------
        weights : pd.Series
            Portfolio weights
        cov : np.ndarray
            Covariance matrix
        beta : pd.Series
            Asset betas
        epsilon : float, optional
            Minimum threshold for risk metrics

        Raises
        ------
        DataIntegrityError
            If portfolio has near-zero risk measures
        """
        # Calculate portfolio volatility
        vol = np.sqrt(weights @ cov @ weights) * np.sqrt(252)  # Annualized
        if vol < epsilon:
            raise DataIntegrityError(f"Zero portfolio vol: {vol:.2e}")

        # Calculate portfolio beta
        port_beta = (weights * beta).sum()
        if abs(port_beta) < epsilon:
            raise DataIntegrityError(f"Zero portfolio beta: {port_beta:.2e}")

        # Log diagnostics
        logging.info(
            f"Portfolio risk verified:\n"
            f"- Annualized vol: {vol:.2%}\n"
            f"- Portfolio beta: {port_beta:.2f}"
        )

    @staticmethod
    def validate_risk_pipeline(
        returns: pd.DataFrame,
        cov: np.ndarray,
        beta: pd.Series,
        benchmark: pd.Series
    ) -> None:
        """
        Validate the complete risk model pipeline including returns, covariance, and beta.

        Parameters
        ----------
        returns : pd.DataFrame
            Asset returns matrix
        cov : np.ndarray
            Covariance matrix
        beta : pd.Series
            Asset betas
        benchmark : pd.Series
            Market benchmark returns

        Raises
        ------
        DataIntegrityError
            If any component fails validation
        """
        # Returns validation
        if returns.empty or returns.isnull().all().all():
            raise DataIntegrityError("Empty or all-NaN returns")

        # Covariance validation
        if not np.allclose(cov, cov.T):
            raise DataIntegrityError("Non-symmetric covariance")

        if not np.all(np.diag(cov) > 0):
            raise DataIntegrityError("Non-positive variance")

        eig_vals = np.linalg.eigvals(cov)
        if np.any(eig_vals < -1e-10):
            raise DataIntegrityError("Non-PSD covariance")

        # Beta validation
        if np.allclose(beta, 0):
            raise DataIntegrityError("Zero beta vector")

        # Calculate beta R²
        bench_var = benchmark.var()
        if bench_var < 1e-10:
            raise DataIntegrityError("Near-zero benchmark variance")

        cov_with_market = returns.corrwith(benchmark) * \
            np.sqrt(returns.var()) * np.sqrt(bench_var)
        beta_r2 = (cov_with_market ** 2).mean() / bench_var

        if beta_r2 < 0.3:  # Minimum explanatory power
            raise DataIntegrityError(f"Poor beta fit: R²={beta_r2:.2f}")

        # Log diagnostics
        logging.info(
            f"Risk pipeline validated:\n"
            f"- Covariance: {cov.shape[0]} x {cov.shape[1]}, "
            f"min_eig={np.min(eig_vals):.2e}\n"
            f"- Beta R²: {beta_r2:.3f}\n"
            f"- Returns: {len(returns)} obs x {len(returns.columns)} assets"
        )

    # ------------------------------------------------------------------
    # Multivariate t-Distribution Fitting
    # ------------------------------------------------------------------

    @staticmethod
    def fit_multivariate_t(
        returns: pd.DataFrame,
        Sigma: Optional[np.ndarray] = None,
        window: Optional[int] = None,
    ) -> dict:
        """
        Fit a multivariate t-distribution to historical returns.

        Estimation
        ----------
        1. **Location** μ = sample mean of daily returns.
        2. **Degrees of freedom** via method-of-moments from excess
           kurtosis.  For a t-distribution with df > 4::

               excess_kurtosis = 6 / (df − 4)
               ⟹  df = 4 + 6 / excess_kurtosis

           The median excess kurtosis across assets is used for
           robustness.  Clipped to [DF_FLOOR, DF_CEIL].
        3. **Shape matrix** Σ_shape = Cov · (df−2)/df.
           For a multivariate t, Cov = Σ_shape · df/(df−2), so
           this ensures the fitted distribution matches the observed
           covariance.

        Parameters
        ----------
        returns : pd.DataFrame
            Daily returns (dates × tickers).
        Sigma : np.ndarray, optional
            Pre-computed covariance (e.g., from StableRiskEngine).
            If None, uses Ledoit-Wolf on the returns.
        window : int, optional
            Trailing window for estimation.

        Returns
        -------
        dict
            ``loc`` (N,), ``shape`` (N×N), ``df`` (float),
            ``covariance`` (N×N), ``tickers`` (list),
            ``kurtosis_stats`` (dict)
        """
        cls = TailRiskDiagnostics

        R = returns.copy()
        if window is not None:
            R = R.iloc[-window:]
        R = R.fillna(0.0)

        tickers = R.columns.tolist()
        R_vals = R.values

        # Location: sample mean
        loc = R_vals.mean(axis=0)

        # Degrees of freedom from excess kurtosis
        # scipy kurtosis with fisher=True gives excess kurtosis
        ek_per_asset = sp_kurtosis(R_vals, axis=0, fisher=True)
        ek_median = float(np.median(ek_per_asset))

        if ek_median > 0.1:
            df = 4.0 + 6.0 / ek_median
        else:
            # Sub-Gaussian or near-Gaussian: use large df
            df = cls.DF_CEIL

        df = float(np.clip(df, cls.DF_FLOOR, cls.DF_CEIL))

        # Covariance
        if Sigma is not None:
            cov_matrix = Sigma.copy()
        elif R_vals.shape[0] > R_vals.shape[1]:
            lw = LedoitWolf().fit(R_vals)
            cov_matrix = lw.covariance_
        else:
            cov_matrix = np.cov(R_vals, rowvar=False)

        # Ensure PSD
        cov_matrix = (cov_matrix + cov_matrix.T) / 2
        min_eig = np.linalg.eigvalsh(cov_matrix).min()
        if min_eig < 1e-10:
            cov_matrix += np.eye(len(tickers)) * (1e-10 - min_eig)

        # Shape matrix: Cov(X) = shape * df/(df-2) for df > 2
        # => shape = Cov * (df-2)/df
        if df > 2:
            shape = cov_matrix * (df - 2.0) / df
        else:
            shape = cov_matrix.copy()

        logger.info(
            "Multivariate t fit: df=%.2f  median_excess_kurtosis=%.3f  "
            "N=%d  T=%d",
            df, ek_median, len(tickers), len(R),
        )

        return {
            "loc": loc,
            "shape": shape,
            "df": df,
            "covariance": cov_matrix,
            "tickers": tickers,
            "kurtosis_stats": {
                "median_excess": ek_median,
                "min_excess": float(np.min(ek_per_asset)),
                "max_excess": float(np.max(ek_per_asset)),
                "per_asset": dict(zip(tickers, ek_per_asset.tolist())),
            },
        }

    # ------------------------------------------------------------------
    # Monte Carlo Simulation
    # ------------------------------------------------------------------

    @staticmethod
    def simulate_portfolio(
        weights: pd.Series,
        fit: dict,
        n_sims: int = None,
        horizon_days: int = None,
        seed: Optional[int] = None,
    ) -> dict:
        """
        Monte Carlo simulation of portfolio returns under the fitted
        multivariate t-distribution.

        For each of ``n_sims`` paths:

        1. Sample ``horizon_days`` daily return vectors from the
           multivariate t.
        2. Compute daily portfolio returns: r_t = w^T · r_assets_t.
        3. Compound over the horizon:
           R_path = ∏(1 + r_t) − 1.

        Also simulates from a Gaussian with the same covariance for
        direct tail comparison.

        Returns
        -------
        dict
            ``portfolio_returns_t``  : (n_sims,) t-distribution paths
            ``portfolio_returns_n``  : (n_sims,) Gaussian paths
            ``daily_returns_t``      : (n_sims, horizon) t daily
            ``n_sims``, ``horizon_days``, ``df``
        """
        cls = TailRiskDiagnostics
        n_sims = n_sims or cls.DEFAULT_N_SIMS
        horizon_days = horizon_days or cls.DEFAULT_HORIZON

        loc = fit["loc"]
        shape = fit["shape"]
        df = fit["df"]
        cov = fit["covariance"]
        tickers = fit["tickers"]

        # Align weights
        w = weights.reindex(tickers).fillna(0.0).values.astype(np.float64)

        total_samples = n_sims * horizon_days

        # --- t-distribution paths ---
        rv_t = multivariate_t(loc=loc, shape=shape, df=df)
        samples_t = rv_t.rvs(
            size=total_samples,
            random_state=seed,
        )  # (n_sims * horizon, N)
        samples_t = samples_t.reshape(n_sims, horizon_days, -1)

        # Daily portfolio returns then compound
        port_daily_t = samples_t @ w          # (n_sims, horizon)
        port_cum_t = np.prod(1 + port_daily_t, axis=1) - 1  # (n_sims,)

        # --- Gaussian paths (same covariance, for comparison) ---
        rv_n = multivariate_normal(mean=loc, cov=cov)
        rng = np.random.default_rng(seed)
        samples_n = rv_n.rvs(
            size=total_samples,
            random_state=rng,
        )
        samples_n = samples_n.reshape(n_sims, horizon_days, -1)

        port_daily_n = samples_n @ w
        port_cum_n = np.prod(1 + port_daily_n, axis=1) - 1

        logger.info(
            "Simulation: %d paths × %d days, df=%.1f  "
            "t_mean=%.6f  normal_mean=%.6f",
            n_sims, horizon_days, df,
            port_cum_t.mean(), port_cum_n.mean(),
        )

        return {
            "portfolio_returns_t": port_cum_t,
            "portfolio_returns_n": port_cum_n,
            "daily_returns_t": port_daily_t,
            "n_sims": n_sims,
            "horizon_days": horizon_days,
            "df": df,
        }

    # ------------------------------------------------------------------
    # Risk Measures: VaR and CVaR
    # ------------------------------------------------------------------

    @staticmethod
    def compute_risk_measures(
        portfolio_returns: np.ndarray,
        confidence: float = None,
    ) -> dict:
        """
        Compute Value-at-Risk and Conditional Value-at-Risk from
        simulated portfolio returns.

        VaR_α
            The α-quantile loss: ``VaR = −Percentile(R, (1−α)·100)``.

        CVaR_α (Expected Shortfall)
            The expected loss given that we're in the worst (1−α)
            fraction of outcomes::

                CVaR = −E[R | R ≤ −VaR]

            CVaR is a *coherent* risk measure (unlike VaR):
            it satisfies sub-additivity and captures tail severity,
            not just tail probability.

        Parameters
        ----------
        portfolio_returns : np.ndarray
            Simulated portfolio returns (n_sims,).
        confidence : float
            Confidence level (default 0.95).

        Returns
        -------
        dict
            var, cvar, max_loss, median_return, mean_return,
            loss_probability, skewness, kurtosis
        """
        cls = TailRiskDiagnostics
        confidence = confidence or cls.DEFAULT_CONFIDENCE
        alpha_pct = (1.0 - confidence) * 100  # e.g., 5th percentile

        R = portfolio_returns.copy()
        n = len(R)

        # VaR: negative of the (1-α) quantile
        var_threshold = np.percentile(R, alpha_pct)
        var = -var_threshold

        # CVaR: mean of returns at or below the VaR threshold
        tail_mask = R <= var_threshold
        n_tail = tail_mask.sum()
        if n_tail > 0:
            cvar = -float(np.mean(R[tail_mask]))
        else:
            cvar = var  # degenerate case

        return {
            "var": float(var),
            "cvar": float(cvar),
            "max_loss": float(-np.min(R)),
            "median_return": float(np.median(R)),
            "mean_return": float(np.mean(R)),
            "loss_probability": float(np.mean(R < 0)),
            "skewness": float(
                np.mean(((R - R.mean()) / max(R.std(), 1e-12)) ** 3)
            ),
            "kurtosis": float(
                np.mean(((R - R.mean()) / max(R.std(), 1e-12)) ** 4)
            ),
            "confidence": confidence,
            "n_tail_obs": int(n_tail),
        }

    # ------------------------------------------------------------------
    # Full Diagnostics Suite
    # ------------------------------------------------------------------

    @classmethod
    def full_diagnostics(
        cls,
        weights: pd.Series,
        returns: pd.DataFrame,
        Sigma: Optional[np.ndarray] = None,
        n_sims: int = None,
        horizon_days: int = None,
        confidence: float = None,
        seed: Optional[int] = None,
    ) -> dict:
        """
        Complete tail risk diagnostics with t vs Gaussian comparison.

        Pipeline
        --------
        1. Fit multivariate t-distribution to historical returns.
        2. Simulate 10,000 paths over the horizon (both t and Gaussian).
        3. Compute VaR and CVaR for both distributions.
        4. Report the fat-tail penalty: how much worse is CVaR under
           the t-distribution vs Gaussian?

        Parameters
        ----------
        weights : pd.Series
            Portfolio weights (ticker-indexed).
        returns : pd.DataFrame
            Daily returns (dates × tickers).
        Sigma : np.ndarray, optional
            Pre-computed covariance (e.g., from StableRiskEngine).
        n_sims : int
            Number of Monte Carlo paths (default 10,000).
        horizon_days : int
            Holding period in trading days (default 21).
        confidence : float
            Confidence level for VaR/CVaR (default 0.95).
        seed : int, optional
            Random seed for reproducibility.

        Returns
        -------
        dict
            ``fit``          — multivariate t fit parameters
            ``t_risk``       — VaR/CVaR under t-distribution
            ``normal_risk``  — VaR/CVaR under Gaussian
            ``tail_penalty`` — dict comparing t vs normal
            ``simulation``   — raw simulation data
        """
        n_sims = n_sims or cls.DEFAULT_N_SIMS
        horizon_days = horizon_days or cls.DEFAULT_HORIZON
        confidence = confidence or cls.DEFAULT_CONFIDENCE

        # Step 1 — Fit
        fit = cls.fit_multivariate_t(returns, Sigma=Sigma)

        # Step 2 — Simulate
        sim = cls.simulate_portfolio(
            weights, fit,
            n_sims=n_sims,
            horizon_days=horizon_days,
            seed=seed,
        )

        # Step 3 — Risk measures
        t_risk = cls.compute_risk_measures(
            sim["portfolio_returns_t"], confidence,
        )
        normal_risk = cls.compute_risk_measures(
            sim["portfolio_returns_n"], confidence,
        )

        # Step 4 — Tail penalty
        var_penalty = (
            (t_risk["var"] / max(normal_risk["var"], 1e-12) - 1.0) * 100
        )
        cvar_penalty = (
            (t_risk["cvar"] / max(normal_risk["cvar"], 1e-12) - 1.0) * 100
        )
        max_loss_penalty = (
            (t_risk["max_loss"] / max(normal_risk["max_loss"], 1e-12) - 1.0)
            * 100
        )

        tail_penalty = {
            "var_penalty_pct": float(var_penalty),
            "cvar_penalty_pct": float(cvar_penalty),
            "max_loss_penalty_pct": float(max_loss_penalty),
            "df": fit["df"],
            "interpretation": (
                f"The t-distribution (df={fit['df']:.1f}) produces "
                f"{cvar_penalty:+.1f}% higher CVaR than Gaussian, "
                f"reflecting fat-tail risk not captured by normal "
                f"assumptions."
            ),
        }

        logger.info(
            "Tail risk: df=%.1f  VaR_t=%.4f  VaR_n=%.4f  "
            "CVaR_t=%.4f  CVaR_n=%.4f  "
            "tail_penalty=%.1f%%",
            fit["df"],
            t_risk["var"], normal_risk["var"],
            t_risk["cvar"], normal_risk["cvar"],
            cvar_penalty,
        )

        return {
            "fit": fit,
            "t_risk": t_risk,
            "normal_risk": normal_risk,
            "tail_penalty": tail_penalty,
            "simulation": sim,
        }

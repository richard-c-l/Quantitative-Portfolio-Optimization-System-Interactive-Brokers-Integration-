"""
Factor Blender — Phase 6 Alpha Diversification

Extends the alpha model beyond Momentum + Value to include Quality
and Low Volatility factors for drawdown convexity.

Goal: Achieve better risk-adjusted returns by blending factors that
behave differently across market regimes:
  - Momentum → trending markets
  - Value → mean-reversion / recovery
  - Quality → stable earnings growth
  - Low Vol → defensive positioning during volatility spikes

Factor Weights
--------------
Optimized for drawdown convexity (minimizing max drawdown per unit Sharpe):
  - Momentum: 40% (12-1 + 6-1, weighted 60/40)
  - Value: 20% (PE rank)
  - Quality: 25% (ROE proxy + earnings stability)
  - Low Vol: 15% (inverted volatility rank)

Classes
-------
FactorBlender
    Multi-factor alpha generation with sector-neutral winsorization
    and EMA smoothing.

QualityFactor
    Earnings quality signal from PE ratios and price stability.

LowVolatilityFactor
    Defensive signal from realized volatility rank.
"""

import numpy as np
import pandas as pd
import logging
from typing import Optional

from modules.alpha.alpha_engine import AlphaEngine

logger = logging.getLogger(__name__)


# ======================================================================
# QualityFactor
# ======================================================================

class QualityFactor:
    """
    Multi-Metric Quality Composite (Phase 9 Enhanced).

    Institutional-grade quality signal combining:
      1. ROE (Return on Equity) — profitability
      2. Gross Profitability (Revenue - COGS) / Assets — operating efficiency
      3. Accruals — earnings quality (low accruals = high quality)
      4. Earnings Revisions — analyst sentiment momentum
      5. Debt-to-Equity — financial health (low leverage = stability)
      6. Earnings Yield (1/PE) — valuation-adjusted profitability
      7. Return Stability — low volatility of returns

    Falls back gracefully when data unavailable: uses earnings yield + stability.

    References:
    - Novy-Marx (2013): "The Other Side of Value: Gross Profitability Premium"
    - Sloan (1996): "Do Stock Prices Fully Reflect Information in Accruals?"
    - Asness, Frazzini, Pedersen (2019): "Quality Minus Junk"
    """

    DEFAULT_STABILITY_WINDOW: int = 63

    @staticmethod
    def compute(
        returns: pd.DataFrame,
        pe_ratios: Optional[pd.Series] = None,
        roe: Optional[pd.Series] = None,
        gross_profitability: Optional[pd.Series] = None,
        accruals: Optional[pd.Series] = None,
        earnings_revisions: Optional[pd.Series] = None,
        debt_to_equity: Optional[pd.Series] = None,
        stability_window: Optional[int] = None,
    ) -> pd.Series:
        """
        Compute multi-metric quality signal.

        Parameters
        ----------
        returns : pd.DataFrame
            Daily returns (dates × tickers).
        pe_ratios : pd.Series, optional
            PE ratios (ticker-indexed).
        roe : pd.Series, optional
            Return on Equity (ticker-indexed).
        gross_profitability : pd.Series, optional
            (Revenue - COGS) / Assets (ticker-indexed).
        accruals : pd.Series, optional
            Total accruals / Total assets (ticker-indexed). Lower = better.
        earnings_revisions : pd.Series, optional
            Earnings revision score (ticker-indexed). Higher = positive revisions.
        debt_to_equity : pd.Series, optional
            Total debt / Total equity (ticker-indexed). Lower = better.
        stability_window : int, optional
            Trailing window for return stability calculation.

        Returns
        -------
        pd.Series
            Quality signal (ticker-indexed), z-scored.
        """
        window = stability_window or QualityFactor.DEFAULT_STABILITY_WINDOW
        tickers = returns.columns.tolist()

        components = []
        weights = []

        # Component 1: ROE (higher = better)
        if roe is not None:
            roe_aligned = roe.reindex(tickers).fillna(roe.median())
            components.append(roe_aligned)
            weights.append(0.20)
            logger.info("Quality: ROE mean=%.4f", roe_aligned.mean())

        # Component 2: Gross Profitability (higher = better)
        if gross_profitability is not None:
            gp_aligned = gross_profitability.reindex(tickers).fillna(gross_profitability.median())
            components.append(gp_aligned)
            weights.append(0.20)
            logger.info("Quality: GP mean=%.4f", gp_aligned.mean())

        # Component 3: Accruals (lower = better, so invert)
        if accruals is not None:
            acc_aligned = accruals.reindex(tickers).fillna(accruals.median())
            acc_inverted = -acc_aligned  # Invert: low accruals = high quality
            components.append(acc_inverted)
            weights.append(0.15)
            logger.info("Quality: Accruals mean=%.4f (inverted)", acc_aligned.mean())

        # Component 4: Earnings Revisions (higher = better)
        if earnings_revisions is not None:
            rev_aligned = earnings_revisions.reindex(tickers).fillna(0.0)
            components.append(rev_aligned)
            weights.append(0.10)
            logger.info("Quality: EarnRev mean=%.4f", rev_aligned.mean())

        # Component 5: Debt-to-Equity (lower = better, so invert)
        if debt_to_equity is not None:
            de_aligned = debt_to_equity.reindex(tickers).fillna(debt_to_equity.median())
            de_inverted = -de_aligned  # Invert: low leverage = high quality
            components.append(de_inverted)
            weights.append(0.10)
            logger.info("Quality: D/E mean=%.4f (inverted)", de_aligned.mean())

        # Component 6: Earnings Yield (1/PE) — valuation-adjusted profitability
        if pe_ratios is not None:
            pe = pe_ratios.reindex(tickers)
            earnings_yield = 1.0 / pe.where(pe > 0, np.nan)
            earnings_yield = earnings_yield.fillna(earnings_yield.median())
            components.append(earnings_yield)
            weights.append(0.15)
            logger.info("Quality: EY mean=%.4f", earnings_yield.mean())

        # Component 7: Return Stability (inverse of volatility) — always available
        vol = returns.iloc[-window:].std()
        stability = 1.0 / vol.where(vol > 1e-6, 1e-6)
        components.append(stability)
        weights.append(0.10)
        logger.info("Quality: Stability mean=%.4f", stability.mean())

        # Normalize weights if not all components available
        weights = np.array(weights)
        weights = weights / weights.sum()

        # Z-score each component before blending (prevents scale domination)
        components_z = []
        for comp in components:
            comp_z = (comp - comp.mean()) / (comp.std() + 1e-10)
            components_z.append(comp_z)

        # Weighted blend
        quality_raw = sum(w * comp for w, comp in zip(weights, components_z))

        # Final z-score
        quality_z = (quality_raw - quality_raw.mean()) / (quality_raw.std() + 1e-10)

        logger.info("Quality factor: %d components, weights=%s",
                    len(components), np.round(weights, 3))

        return quality_z


# ======================================================================
# LowVolatilityFactor
# ======================================================================

class LowVolatilityFactor:
    """
    Low volatility signal: defensive positioning during market stress.

    Ranks stocks by realized volatility (trailing 63 days) and
    inverts the rank so that low-vol stocks get high signal values.

    Low-vol stocks tend to:
      - Outperform during drawdowns (flight to quality)
      - Underperform during rallies (lower beta)
      - Provide convexity in portfolio construction
    """

    DEFAULT_VOL_WINDOW: int = 63

    @staticmethod
    def compute(
        returns: pd.DataFrame,
        vol_window: Optional[int] = None,
    ) -> pd.Series:
        """
        Compute low volatility signal.

        Parameters
        ----------
        returns : pd.DataFrame
            Daily returns (dates × tickers).
        vol_window : int, optional
            Trailing window for volatility calculation.

        Returns
        -------
        pd.Series
            Low vol signal (ticker-indexed), inverted rank z-scored.
        """
        window = vol_window or LowVolatilityFactor.DEFAULT_VOL_WINDOW

        # Realized volatility
        vol = returns.iloc[-window:].std()

        # Invert: low vol → high signal
        # Use rank so signal is scale-invariant
        low_vol_rank = 1.0 - vol.rank(pct=True, na_option='bottom')

        # Z-score
        low_vol_z = (low_vol_rank - low_vol_rank.mean()) / (low_vol_rank.std() + 1e-10)

        logger.info("Low Vol factor: median_vol=%.4f  IQR=[%.4f, %.4f]",
                    vol.median(), vol.quantile(0.25), vol.quantile(0.75))

        return low_vol_z


# ======================================================================
# FactorBlender
# ======================================================================

class FactorBlender:
    """
    Multi-factor alpha blending with drawdown convexity optimization.

    Factor Weights (optimized for Sharpe / MaxDD):
      - Momentum: 40%
      - Value: 20%
      - Quality: 25%
      - Low Vol: 15%

    Momentum crashes are hedged by Value + Quality.
    Volatility spikes are hedged by Low Vol.

    The blended signal is sector-neutralized and winsorized before
    being passed to the optimizer.
    """

    # Factor weights (sum to 1.0)
    WEIGHT_MOMENTUM: float = 0.40
    WEIGHT_VALUE: float = 0.20
    WEIGHT_QUALITY: float = 0.25
    WEIGHT_LOW_VOL: float = 0.15

    @staticmethod
    def blended_alpha(
        prices: pd.DataFrame,
        returns: pd.DataFrame,
        value_signal: pd.Series,
        pe_ratios: Optional[pd.Series] = None,
    ) -> pd.Series:
        """
        Generate blended multi-factor alpha.

        Parameters
        ----------
        prices : pd.DataFrame
            Daily prices (dates × tickers).
        returns : pd.DataFrame
            Daily returns (dates × tickers).
        value_signal : pd.Series
            Pre-computed value signal (PE-rank-based).
        pe_ratios : pd.Series, optional
            PE ratios for Quality factor.

        Returns
        -------
        pd.Series
            Blended alpha signal (ticker-indexed), sector-neutral,
            winsorized, z-scored.
        """
        tickers = prices.columns.tolist()

        # Factor 1: Momentum (reuse AlphaEngine)
        momentum_signal = AlphaEngine.momentum_signal(prices)
        momentum_signal = momentum_signal.reindex(tickers).fillna(0.0)

        # Factor 2: Value (provided as input)
        value_signal = value_signal.reindex(tickers).fillna(0.0)

        # Factor 3: Quality
        quality_signal = QualityFactor.compute(returns, pe_ratios)
        quality_signal = quality_signal.reindex(tickers).fillna(0.0)

        # Factor 4: Low Volatility
        low_vol_signal = LowVolatilityFactor.compute(returns)
        low_vol_signal = low_vol_signal.reindex(tickers).fillna(0.0)

        # Blend with optimized weights
        blended = (
            FactorBlender.WEIGHT_MOMENTUM * momentum_signal +
            FactorBlender.WEIGHT_VALUE * value_signal +
            FactorBlender.WEIGHT_QUALITY * quality_signal +
            FactorBlender.WEIGHT_LOW_VOL * low_vol_signal
        )

        # Sector-neutral winsorization (reuse AlphaEngine)
        blended_neutral = AlphaEngine.sector_neutral_winsorize(
            blended, z_threshold=2.5,
        )

        # Final z-score
        alpha_z = (blended_neutral - blended_neutral.mean()) / (
            blended_neutral.std() + 1e-10
        )

        logger.info(
            "FactorBlender: Momentum=%.2f%% Value=%.2f%% Quality=%.2f%% LowVol=%.2f%%",
            FactorBlender.WEIGHT_MOMENTUM * 100,
            FactorBlender.WEIGHT_VALUE * 100,
            FactorBlender.WEIGHT_QUALITY * 100,
            FactorBlender.WEIGHT_LOW_VOL * 100,
        )

        return alpha_z


# ======================================================================
# IC-Weighted Dynamic Blender (Phase 9)
# ======================================================================

class ICWeightedBlender:
    """
    Phase 9: Dynamic factor blending with IC-weighted allocation.

    Replaces static weights with adaptive weights based on IC forecasts:
      1. Track historical IC for each factor (Spearman correlation)
      2. Forecast next-period IC using AR(1) with Bayesian shrinkage on φ
      3. Convert IC forecasts to weights (softmax or rank-based)
      4. Blend factors with dynamic weights

    Bayesian Shrinkage on φ:
        φ_shrunk = φ_ar1 * w + 0.0 * (1 - w)
        where w = σ_prior² / (σ_prior² + σ_φ²)

    This prevents over-fitting to IC persistence and reduces weight oscillation.

    References:
    - Grinold & Kahn (2000): Active Portfolio Management (IC forecasting)
    - Bailey & López de Prado (2012): Bayesian Approach to Parameter Estimation
    """

    # IC tracking parameters
    IC_HISTORY_FILE = "data/historical/ic_history.parquet"
    IC_MIN_HISTORY = 12  # Minimum months of IC history for AR(1)
    IC_WINDOW = 60  # Maximum months to keep in memory

    # AR(1) forecasting parameters
    PHI_PRIOR = 0.0  # Prior belief: IC has no persistence (conservative)
    PHI_PRIOR_VAR = 0.25  # Prior variance on φ
    PHI_CLIP = (-0.9, 0.9)  # Enforce stationarity

    # Weight allocation parameters
    WEIGHT_METHOD = "softmax"  # "softmax" or "rank"
    SOFTMAX_TEMPERATURE = 2.0  # Higher = more uniform, lower = winner-take-all
    STATIC_FALLBACK_THRESHOLD = 6  # If IC history < this, use static weights

    # Static fallback weights (from original FactorBlender)
    STATIC_WEIGHTS = {
        "momentum": 0.40,
        "value": 0.20,
        "quality": 0.25,
        "low_vol": 0.15,
    }

    def __init__(self):
        """Initialize IC history storage."""
        self.ic_history = self._load_ic_history()

    def _load_ic_history(self) -> pd.DataFrame:
        """
        Load historical IC tracking from disk.

        Returns
        -------
        pd.DataFrame
            Columns: [timestamp, momentum_ic, value_ic, quality_ic, low_vol_ic]
        """
        import os
        if os.path.exists(self.IC_HISTORY_FILE):
            try:
                df = pd.read_parquet(self.IC_HISTORY_FILE)
                logger.info("Loaded IC history: %d records", len(df))
                return df.tail(self.IC_WINDOW)
            except Exception as e:
                logger.warning("Failed to load IC history: %s", e)
                return pd.DataFrame(columns=["timestamp", "momentum_ic", "value_ic", "quality_ic", "low_vol_ic"])
        else:
            return pd.DataFrame(columns=["timestamp", "momentum_ic", "value_ic", "quality_ic", "low_vol_ic"])

    def _save_ic_history(self):
        """Save IC history to disk."""
        import os
        os.makedirs(os.path.dirname(self.IC_HISTORY_FILE) or ".", exist_ok=True)
        self.ic_history.to_parquet(self.IC_HISTORY_FILE, index=False)
        logger.debug("Saved IC history: %d records", len(self.ic_history))

    def record_factor_ics(
        self,
        factor_signals: dict,
        realized_returns: pd.Series,
        timestamp: Optional[str] = None,
    ):
        """
        Record IC (Spearman correlation) for each factor.

        Parameters
        ----------
        factor_signals : dict
            Factor name → signal (pd.Series, ticker-indexed).
        realized_returns : pd.Series
            Realized forward returns (ticker-indexed).
        timestamp : str, optional
            Timestamp for this record. Defaults to current time.
        """
        from datetime import datetime
        from scipy.stats import spearmanr

        if timestamp is None:
            timestamp = datetime.now().isoformat()

        record = {"timestamp": timestamp}

        for factor_name, signal in factor_signals.items():
            # Align signal and realized returns
            common = signal.index.intersection(realized_returns.index)
            if len(common) < 10:
                record[f"{factor_name}_ic"] = 0.0
                continue

            sig_aligned = signal.loc[common]
            ret_aligned = realized_returns.loc[common]

            # Spearman rank IC
            ic, _ = spearmanr(sig_aligned, ret_aligned)
            record[f"{factor_name}_ic"] = float(ic) if np.isfinite(ic) else 0.0

        # Append to history
        new_row = pd.DataFrame([record])
        self.ic_history = pd.concat([self.ic_history, new_row], ignore_index=True).tail(self.IC_WINDOW)
        self._save_ic_history()

        logger.info(
            "Recorded ICs: Mom=%.3f Val=%.3f Qual=%.3f LowVol=%.3f",
            record.get("momentum_ic", 0.0),
            record.get("value_ic", 0.0),
            record.get("quality_ic", 0.0),
            record.get("low_vol_ic", 0.0),
        )

    @staticmethod
    def _ar1_forecast_with_shrinkage(ic_series: np.ndarray) -> float:
        """
        Forecast next-period IC using AR(1) with Bayesian shrinkage on φ.

        Model: IC_t = μ + φ · (IC_{t-1} - μ) + ε_t
        Shrinkage: φ_shrunk = φ_ar1 * w, where w = σ_prior² / (σ_prior² + σ_φ²)

        Parameters
        ----------
        ic_series : np.ndarray
            Historical IC observations (ordered chronologically).

        Returns
        -------
        float
            Forecasted IC for next period.
        """
        n = len(ic_series)

        if n < 3:
            return float(np.mean(ic_series)) if n > 0 else 0.0

        # AR(1) estimation
        mu = np.mean(ic_series)
        y = ic_series[1:] - mu
        x = ic_series[:-1] - mu

        var_x = np.dot(x, x)
        if var_x < 1e-16:
            return mu

        phi_ar1 = float(np.dot(x, y) / var_x)
        phi_ar1 = np.clip(phi_ar1, *ICWeightedBlender.PHI_CLIP)

        # Estimate φ variance (residual variance / var(x))
        residuals = y - phi_ar1 * x
        sigma_epsilon_sq = np.var(residuals, ddof=1)
        sigma_phi_sq = sigma_epsilon_sq / max(var_x, 1e-12)

        # Bayesian shrinkage toward PHI_PRIOR = 0.0
        w = ICWeightedBlender.PHI_PRIOR_VAR / (ICWeightedBlender.PHI_PRIOR_VAR + sigma_phi_sq)
        phi_shrunk = phi_ar1 * w + ICWeightedBlender.PHI_PRIOR * (1 - w)

        # Forecast
        forecast = mu + phi_shrunk * (ic_series[-1] - mu)

        logger.debug(
            "AR(1) IC forecast: φ_ar1=%.3f  φ_shrunk=%.3f  w=%.3f  forecast=%.3f",
            phi_ar1, phi_shrunk, w, forecast,
        )

        return float(forecast)

    def forecast_factor_ics(self) -> dict:
        """
        Forecast next-period IC for each factor using AR(1) with shrinkage.

        Returns
        -------
        dict
            Factor name → forecasted IC.
        """
        if len(self.ic_history) < self.STATIC_FALLBACK_THRESHOLD:
            logger.warning(
                "Insufficient IC history (%d < %d), using static weights",
                len(self.ic_history), self.STATIC_FALLBACK_THRESHOLD,
            )
            return None

        forecasts = {}
        for factor in ["momentum", "value", "quality", "low_vol"]:
            col = f"{factor}_ic"
            if col not in self.ic_history.columns:
                forecasts[factor] = 0.0
                continue

            ic_series = self.ic_history[col].dropna().values
            if len(ic_series) < 3:
                forecasts[factor] = float(np.mean(ic_series)) if len(ic_series) > 0 else 0.0
            else:
                forecasts[factor] = self._ar1_forecast_with_shrinkage(ic_series)

        logger.info(
            "IC Forecasts: Mom=%.3f Val=%.3f Qual=%.3f LowVol=%.3f",
            forecasts.get("momentum", 0.0),
            forecasts.get("value", 0.0),
            forecasts.get("quality", 0.0),
            forecasts.get("low_vol", 0.0),
        )

        return forecasts

    def compute_dynamic_weights(self, ic_forecasts: dict) -> dict:
        """
        Convert IC forecasts to factor weights.

        Parameters
        ----------
        ic_forecasts : dict
            Factor name → forecasted IC.

        Returns
        -------
        dict
            Factor name → weight (sum to 1.0).
        """
        if ic_forecasts is None:
            return self.STATIC_WEIGHTS

        factors = ["momentum", "value", "quality", "low_vol"]
        ics = np.array([ic_forecasts.get(f, 0.0) for f in factors])

        # Handle all-zero or all-negative IC case
        if np.all(ics <= 0):
            logger.warning("All IC forecasts <= 0, using static weights")
            return self.STATIC_WEIGHTS

        # Shift to positive (softmax requires positive inputs)
        ics_shifted = ics - ics.min() + 1e-6

        if self.WEIGHT_METHOD == "softmax":
            # Softmax allocation (temperature controls concentration)
            exp_ics = np.exp(ics_shifted / self.SOFTMAX_TEMPERATURE)
            weights = exp_ics / exp_ics.sum()
        elif self.WEIGHT_METHOD == "rank":
            # Rank-based allocation
            ranks = np.argsort(np.argsort(ics_shifted)) + 1  # Ranks 1 to N
            weights = ranks / ranks.sum()
        else:
            raise ValueError(f"Unknown weight method: {self.WEIGHT_METHOD}")

        weights_dict = {f: float(w) for f, w in zip(factors, weights)}

        logger.info(
            "Dynamic Weights: Mom=%.2f%% Val=%.2f%% Qual=%.2f%% LowVol=%.2f%%",
            weights_dict["momentum"] * 100,
            weights_dict["value"] * 100,
            weights_dict["quality"] * 100,
            weights_dict["low_vol"] * 100,
        )

        return weights_dict

    def blended_alpha(
        self,
        prices: pd.DataFrame,
        returns: pd.DataFrame,
        value_signal: pd.Series,
        pe_ratios: Optional[pd.Series] = None,
        use_dynamic_weights: bool = True,
    ) -> pd.Series:
        """
        Generate blended alpha with IC-weighted dynamic allocation.

        Parameters
        ----------
        prices : pd.DataFrame
            Daily prices (dates × tickers).
        returns : pd.DataFrame
            Daily returns (dates × tickers).
        value_signal : pd.Series
            Pre-computed value signal.
        pe_ratios : pd.Series, optional
            PE ratios for Quality factor.
        use_dynamic_weights : bool
            If True, use IC-weighted dynamic weights. If False, use static weights.

        Returns
        -------
        pd.Series
            Blended alpha signal (ticker-indexed).
        """
        tickers = prices.columns.tolist()

        # Compute factor signals
        momentum_signal = AlphaEngine.momentum_signal(prices).reindex(tickers).fillna(0.0)
        value_signal = value_signal.reindex(tickers).fillna(0.0)
        quality_signal = QualityFactor.compute(returns, pe_ratios).reindex(tickers).fillna(0.0)
        low_vol_signal = LowVolatilityFactor.compute(returns).reindex(tickers).fillna(0.0)

        # Determine weights
        if use_dynamic_weights:
            ic_forecasts = self.forecast_factor_ics()
            weights = self.compute_dynamic_weights(ic_forecasts)
        else:
            weights = self.STATIC_WEIGHTS
            logger.info("Using static weights (dynamic weights disabled)")

        # Blend with computed weights
        blended = (
            weights["momentum"] * momentum_signal +
            weights["value"] * value_signal +
            weights["quality"] * quality_signal +
            weights["low_vol"] * low_vol_signal
        )

        # Sector-neutral winsorization
        blended_neutral = AlphaEngine.sector_neutral_winsorize(blended, z_threshold=2.5)

        # Final z-score
        alpha_z = (blended_neutral - blended_neutral.mean()) / (blended_neutral.std() + 1e-10)

        return alpha_z

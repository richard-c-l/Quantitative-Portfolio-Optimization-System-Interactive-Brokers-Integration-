"""
Deflated Sharpe Ratio — Phase 8 Multiple Testing Correction

Implements the Deflated Sharpe Ratio (Bailey & López de Prado, 2012) to
correct for multiple testing bias in strategy evaluation.

Problem
-------
When testing N strategies, the probability that at least one has high
Sharpe by chance increases. The observed maximum Sharpe is biased upward.

Solution
--------
The Deflated Sharpe Ratio (DSR) adjusts for:
  1. Number of trials (N strategies tested)
  2. Data snooping bias (repeated testing on same dataset)
  3. Non-normality of returns (skewness, kurtosis)

DSR < 0.05 → Strategy is likely spurious (reject)
DSR > 0.95 → Strategy is robust (accept)

References
----------
Bailey, D. H., & López de Prado, M. (2012). The Sharpe ratio efficient
frontier. Journal of Risk, 15(2), 13-44.

Bailey, D. H., & López de Prado, M. (2014). The deflated Sharpe ratio:
Correcting for selection bias, backtest overfitting, and non-normality.
Journal of Portfolio Management, 40(5), 94-107.
"""

import numpy as np
import pandas as pd
from scipy.stats import norm, skew, kurtosis
from typing import Optional
import logging

logger = logging.getLogger(__name__)


# ======================================================================
# Deflated Sharpe Ratio
# ======================================================================

class DeflatedSharpe:
    """
    Deflated Sharpe Ratio calculation with multiple testing correction.

    Corrects observed Sharpe ratio for:
      - Selection bias (testing N strategies, keeping best)
      - Non-normality (skewness, excess kurtosis)
      - Finite sample bias
    """

    @staticmethod
    def deflated_sharpe_ratio(
        returns: pd.Series,
        benchmark: float = 0.0,
        n_trials: int = 1,
        skewness: Optional[float] = None,
        kurtosis_excess: Optional[float] = None,
    ) -> float:
        """
        Compute Deflated Sharpe Ratio.

        Parameters
        ----------
        returns : pd.Series
            Strategy returns (daily, weekly, or monthly).
        benchmark : float
            Benchmark Sharpe ratio (e.g., 0.0 for absolute, or market Sharpe).
        n_trials : int
            Number of strategies tested (for multiple testing correction).
        skewness : float, optional
            Sample skewness. If None, computed from returns.
        kurtosis_excess : float, optional
            Sample excess kurtosis. If None, computed from returns.

        Returns
        -------
        float
            Deflated Sharpe Ratio (p-value: probability that observed Sharpe
            is due to luck). Values close to 0 indicate spurious strategy.
        """
        if len(returns) < 30:
            logger.warning(
                "Deflated Sharpe Ratio: sample size %d < 30 (unreliable)",
                len(returns),
            )

        # Observed Sharpe ratio
        sr_observed = DeflatedSharpe.sharpe_ratio(returns)

        # Compute skewness and kurtosis if not provided
        if skewness is None:
            skewness = float(skew(returns, nan_policy='omit'))

        if kurtosis_excess is None:
            # scipy.stats.kurtosis returns excess kurtosis by default
            kurtosis_excess = float(kurtosis(returns, nan_policy='omit'))

        # Expected maximum Sharpe under null (no skill)
        n = len(returns)
        sr_max_expected = DeflatedSharpe._expected_max_sharpe(
            n, n_trials, benchmark, skewness, kurtosis_excess,
        )

        # Standard error of Sharpe ratio
        sr_std = DeflatedSharpe._sharpe_std_error(
            n, sr_observed, skewness, kurtosis_excess,
        )

        # Z-score: how many std errors is observed SR above expected max?
        if sr_std < 1e-10:
            logger.warning("Sharpe std error near zero, returning NaN")
            return np.nan

        z_score = (sr_observed - sr_max_expected) / sr_std

        # P-value: probability observed SR is due to luck
        # Higher p-value → more likely to be spurious
        # We want 1 - CDF to get probability of *exceeding* threshold
        dsr = norm.cdf(z_score)

        logger.info(
            "Deflated Sharpe: SR_obs=%.3f  SR_max_expected=%.3f  "
            "SR_std=%.3f  z=%.3f  DSR=%.3f",
            sr_observed, sr_max_expected, sr_std, z_score, dsr,
        )

        return dsr

    @staticmethod
    def sharpe_ratio(returns: pd.Series, annualize: bool = True) -> float:
        """
        Compute Sharpe ratio.

        Parameters
        ----------
        returns : pd.Series
            Strategy returns.
        annualize : bool
            If True, annualize by sqrt(252) for daily returns.

        Returns
        -------
        float
            Sharpe ratio.
        """
        mean_return = returns.mean()
        std_return = returns.std()

        if std_return < 1e-10:
            return 0.0

        sr = mean_return / std_return

        if annualize:
            # Assume daily returns
            sr *= np.sqrt(252)

        return sr

    @staticmethod
    def _expected_max_sharpe(
        n_observations: int,
        n_trials: int,
        benchmark_sr: float,
        skewness: float,
        kurtosis_excess: float,
    ) -> float:
        """
        Expected maximum Sharpe ratio under null hypothesis (no skill).

        Uses approximation from Bailey & López de Prado (2014):

        E[max(SR)] ≈ SR_0 + sqrt(V[SR]) * E[Z_max]

        where Z_max is the expected maximum of N standard normal variables.

        Parameters
        ----------
        n_observations : int
            Sample size (number of observations).
        benchmark_sr : float
            Benchmark Sharpe ratio under null.
        n_trials : int
            Number of trials (strategies tested).
        skewness : float
            Sample skewness.
        kurtosis_excess : float
            Sample excess kurtosis.

        Returns
        -------
        float
            Expected maximum Sharpe ratio.
        """
        # Variance of Sharpe ratio estimator
        # Includes correction for skewness and kurtosis (Job & Prampolini, 2011)
        sr_variance = (
            1.0 / n_observations *
            (1 + 0.5 * benchmark_sr**2 - skewness * benchmark_sr +
             (kurtosis_excess - 1) / 4.0 * benchmark_sr**2)
        )

        sr_std = np.sqrt(sr_variance)

        # Expected maximum of N standard normal variables
        # Approximation: E[max(Z_1, ..., Z_N)] ≈ sqrt(2 * log(N))
        if n_trials > 1:
            z_max_expected = np.sqrt(2 * np.log(n_trials))
        else:
            z_max_expected = 0.0

        sr_max_expected = benchmark_sr + sr_std * z_max_expected

        return sr_max_expected

    @staticmethod
    def _sharpe_std_error(
        n_observations: int,
        sr_observed: float,
        skewness: float,
        kurtosis_excess: float,
    ) -> float:
        """
        Standard error of Sharpe ratio estimator.

        Includes adjustment for non-normality (skewness, kurtosis).

        Parameters
        ----------
        n_observations : int
            Sample size.
        sr_observed : float
            Observed Sharpe ratio.
        skewness : float
            Sample skewness.
        kurtosis_excess : float
            Sample excess kurtosis.

        Returns
        -------
        float
            Standard error of Sharpe ratio.
        """
        sr_variance = (
            1.0 / n_observations *
            (1 + 0.5 * sr_observed**2 - skewness * sr_observed +
             (kurtosis_excess - 1) / 4.0 * sr_observed**2)
        )

        return np.sqrt(sr_variance)


# ======================================================================
# Probabilistic Sharpe Ratio (Related Metric)
# ======================================================================

class ProbabilisticSharpe:
    """
    Probabilistic Sharpe Ratio (PSR): probability that true Sharpe > threshold.

    PSR(SR*) = P(true_SR > SR* | observed_SR)

    where SR* is a target Sharpe (e.g., 0.5, 1.0).

    PSR > 0.95 → 95% confidence that true Sharpe exceeds threshold.
    """

    @staticmethod
    def probabilistic_sharpe_ratio(
        returns: pd.Series,
        threshold_sr: float = 0.0,
        skewness: Optional[float] = None,
        kurtosis_excess: Optional[float] = None,
    ) -> float:
        """
        Compute Probabilistic Sharpe Ratio.

        Parameters
        ----------
        returns : pd.Series
            Strategy returns.
        threshold_sr : float
            Target Sharpe ratio threshold.
        skewness : float, optional
            Sample skewness.
        kurtosis_excess : float, optional
            Sample excess kurtosis.

        Returns
        -------
        float
            PSR: probability that true Sharpe > threshold.
        """
        if len(returns) < 30:
            logger.warning("PSR: sample size %d < 30 (unreliable)", len(returns))

        sr_observed = DeflatedSharpe.sharpe_ratio(returns)

        if skewness is None:
            skewness = float(skew(returns, nan_policy='omit'))

        if kurtosis_excess is None:
            kurtosis_excess = float(kurtosis(returns, nan_policy='omit'))

        n = len(returns)
        sr_std = DeflatedSharpe._sharpe_std_error(
            n, sr_observed, skewness, kurtosis_excess,
        )

        if sr_std < 1e-10:
            return np.nan

        # Z-score
        z = (sr_observed - threshold_sr) / sr_std

        # Probability that true SR > threshold
        psr = norm.cdf(z)

        logger.info(
            "Probabilistic Sharpe Ratio: SR_obs=%.3f  threshold=%.3f  "
            "z=%.3f  PSR=%.3f",
            sr_observed, threshold_sr, z, psr,
        )

        return psr


# ======================================================================
# Min Track Record Length (Related Metric)
# ======================================================================

class MinTrackRecordLength:
    """
    Minimum Track Record Length (MinTRL): how many observations needed to
    achieve statistical significance at given confidence level.

    Useful for determining if backtest is long enough to be meaningful.
    """

    @staticmethod
    def min_track_record_length(
        returns: pd.Series,
        threshold_sr: float = 0.0,
        confidence: float = 0.95,
        skewness: Optional[float] = None,
        kurtosis_excess: Optional[float] = None,
    ) -> int:
        """
        Compute Minimum Track Record Length.

        Parameters
        ----------
        returns : pd.Series
            Strategy returns.
        threshold_sr : float
            Target Sharpe ratio threshold.
        confidence : float
            Desired confidence level (e.g., 0.95 for 95%).
        skewness : float, optional
            Sample skewness.
        kurtosis_excess : float, optional
            Sample excess kurtosis.

        Returns
        -------
        int
            Minimum number of observations required.
        """
        sr_observed = DeflatedSharpe.sharpe_ratio(returns)

        if skewness is None:
            skewness = float(skew(returns, nan_policy='omit'))

        if kurtosis_excess is None:
            kurtosis_excess = float(kurtosis(returns, nan_policy='omit'))

        # Z-score for desired confidence level
        z_alpha = norm.ppf(confidence)

        # Solve for n:
        # PSR = Φ((SR - SR*) / sqrt(V[SR])) = confidence
        # (SR - SR*) / sqrt(V[SR]) = z_alpha
        # V[SR] = (1/n) * (1 + 0.5*SR² - γ*SR + (κ-1)/4*SR²)
        # Solve for n

        numerator = (
            1 + 0.5 * sr_observed**2 - skewness * sr_observed +
            (kurtosis_excess - 1) / 4.0 * sr_observed**2
        )

        denominator = (sr_observed - threshold_sr)**2 / z_alpha**2

        if denominator < 1e-10:
            return np.inf

        min_trl = numerator / denominator

        logger.info(
            "Min Track Record Length: SR_obs=%.3f  threshold=%.3f  "
            "confidence=%.2f  MinTRL=%d",
            sr_observed, threshold_sr, confidence, int(np.ceil(min_trl)),
        )

        return int(np.ceil(min_trl))

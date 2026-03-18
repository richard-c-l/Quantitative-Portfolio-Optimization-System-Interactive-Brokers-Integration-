import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from dataclasses import dataclass, field
from typing import Optional, Dict, List, Tuple, Callable
import logging
from modules.utils.exceptions import DataIntegrityError

logger = logging.getLogger(__name__)


# ======================================================================
# InstitutionalReturnsModel — Phase 2
#
# Changes from Phase 1:
#   1. MIN_PAIRS 4 → 30; weekly → monthly IC aggregation
#   2. Bayesian shrinkage: IC_est = w·IC_sample + (1-w)·IC_prior
#      with w = n/(n+τ)  (conjugate normal-normal posterior mean)
#   3. t-stat gate: reject signal when |t| < 1.5
#   4. Cross-sectional vol: median CS std + EWMA (replaces mean)
#   5. Primary E[R]: Fama-MacBeth Beta_1 * alpha_i
# ======================================================================

class InstitutionalReturnsModel:
    """
    Institutional-grade expected return model with Bayesian IC shrinkage,
    Fama-MacBeth cross-sectional regression, and robust volatility
    estimation.

    Primary model:
        E[R_i] = Beta_1 * alpha_i

    where Beta_1 is the EWMA-smoothed slope from rolling Fama-MacBeth
    cross-sectional regressions of realised returns on lagged alpha.

    Fallback (insufficient regression history):
        E[R_i] = alpha_i * IC_bayesian * cs_vol

    Signal quality gate:
        IC t-statistic must exceed T_STAT_THRESHOLD (1.5) or
        expected returns are zeroed (signal indistinguishable from noise).

    IC estimation:
        - Monthly aggregation (reduced noise vs weekly)
        - Bayesian shrinkage: IC = w * IC_sample + (1-w) * IC_prior
          where w = n / (n + tau),  tau = PRIOR_STRENGTH
        - Spearman rank correlation (robust to outliers)

    Cross-sectional volatility:
        - Median of per-date cross-sectional std (robust to outlier days)
        - Smoothed via EWMA for temporal stability
    """

    # --- IC parameters ---
    IC_FLOOR: float = 0.02
    IC_PRIOR: float = 0.05
    IC_CAP: float = 0.30
    MIN_PAIRS: int = 30
    MIN_ASSETS: int = 5
    T_STAT_THRESHOLD: float = 1.5

    # --- Bayesian shrinkage ---
    # tau: prior pseudo-observations.  With tau=20, the prior carries
    # the same weight as 20 real IC observations.  At n=30 (MIN_PAIRS),
    # the data weight w = 30/50 = 0.60 — still material shrinkage.
    PRIOR_STRENGTH: float = 20.0

    # --- Cross-sectional volatility ---
    CS_VOL_WINDOW: int = 63
    CS_VOL_EWMA_SPAN: int = 21

    # --- Fama-MacBeth regression ---
    FM_MIN_OBS: int = 12
    FM_EWMA_SPAN: int = 12

    # ------------------------------------------------------------------
    # Rolling IC with Bayesian Shrinkage  (Monthly Aggregation)
    # ------------------------------------------------------------------

    @staticmethod
    def rolling_ic(
        alpha_history: pd.DataFrame,
        returns: pd.DataFrame,
        rebalance_freq: str = "ME",
    ) -> Tuple[float, float, bool]:
        """
        Trailing Spearman rank IC with Bayesian shrinkage and t-stat gate.

        Procedure
        ---------
        1. Aggregate daily returns to monthly periods.
        2. Pair each alpha snapshot with the corresponding forward
           monthly return.  Compute Spearman rank IC per pair.
        3. Sample statistics:  IC_sample = mean(ics),
           se = std(ics)/sqrt(n),  t = IC_sample / se.
        4. Bayesian shrinkage (conjugate normal-normal):
              w = n / (n + tau)
              IC_est = w * IC_sample  +  (1 - w) * IC_prior
        5. Clip to [IC_FLOOR, IC_CAP].
        6. Gate: is_significant = (|t| >= T_STAT_THRESHOLD).

        Parameters
        ----------
        alpha_history : pd.DataFrame
            Tickers (index) x snapshots (columns, chronological).
        returns : pd.DataFrame
            Daily returns, dates (index) x tickers (columns).
        rebalance_freq : str
            Pandas offset alias.  Default ``"ME"`` (month-end).

        Returns
        -------
        Tuple[float, float, bool]
            (ic_estimate, t_stat, is_significant)
        """
        cls = InstitutionalReturnsModel

        if alpha_history.empty or alpha_history.shape[1] < 2:
            return cls.IC_PRIOR, 0.0, False

        # --- Monthly return aggregation ---
        period_returns = (1 + returns).resample(rebalance_freq).prod() - 1
        period_returns.columns = period_returns.columns.astype(str)

        n_snaps = alpha_history.shape[1]
        n_periods = len(period_returns)
        n_pairs = min(n_snaps, n_periods)

        if n_pairs < cls.MIN_PAIRS:
            logger.info(
                "IC: insufficient pairs (%d < %d), returning prior %.4f",
                n_pairs, cls.MIN_PAIRS, cls.IC_PRIOR,
            )
            return cls.IC_PRIOR, 0.0, False

        # --- Compute per-pair Spearman rank ICs ---
        ics: List[float] = []
        for i in range(n_pairs):
            alpha_snap = alpha_history.iloc[:, i]
            fwd_ret = period_returns.iloc[-(n_pairs - i)]

            common = alpha_snap.dropna().index.intersection(
                fwd_ret.dropna().index
            )
            if len(common) < cls.MIN_ASSETS:
                continue

            corr, _ = spearmanr(
                alpha_snap.loc[common].values,
                fwd_ret.loc[common].values,
            )
            if not np.isnan(corr):
                ics.append(corr)

        if len(ics) < cls.MIN_PAIRS:
            logger.info(
                "IC: valid observations (%d) < MIN_PAIRS (%d), returning prior",
                len(ics), cls.MIN_PAIRS,
            )
            return cls.IC_PRIOR, 0.0, False

        # --- Sample statistics ---
        ic_arr = np.array(ics)
        n = len(ic_arr)
        ic_sample = float(np.mean(ic_arr))
        ic_std = float(np.std(ic_arr, ddof=1))

        # --- t-statistic: t = IC_mean / (IC_std / sqrt(n)) ---
        if ic_std > 1e-10:
            t_stat = ic_sample / (ic_std / np.sqrt(n))
        else:
            t_stat = 0.0
        is_significant = abs(t_stat) >= cls.T_STAT_THRESHOLD

        # --- Bayesian shrinkage ---
        # Conjugate normal-normal posterior mean:
        #   IC_est = (n / (n + tau)) * IC_sample + (tau / (n + tau)) * IC_prior
        w = n / (n + cls.PRIOR_STRENGTH)
        ic_bayesian = w * ic_sample + (1.0 - w) * cls.IC_PRIOR

        ic_final = float(np.clip(ic_bayesian, cls.IC_FLOOR, cls.IC_CAP))

        logger.info(
            "IC: sample=%.4f  bayesian=%.4f  final=%.4f  "
            "t=%.2f  n=%d  w=%.2f  significant=%s",
            ic_sample, ic_bayesian, ic_final, t_stat, n, w, is_significant,
        )
        return ic_final, float(t_stat), is_significant

    # ------------------------------------------------------------------
    # Median Cross-Sectional Volatility with EWMA
    # ------------------------------------------------------------------

    @staticmethod
    def cross_sectional_volatility(
        returns: pd.DataFrame,
        window: Optional[int] = None,
        ewma_span: Optional[int] = None,
    ) -> float:
        """
        Robust cross-sectional dispersion estimate.

        Procedure
        ---------
        1. For each date in the trailing window, compute the
           cross-sectional standard deviation of asset returns.
        2. Take the rolling **median** (not mean) of the per-date
           std series — robust to single-day volatility spikes.
        3. Apply EWMA smoothing for temporal stability.
        4. Return the most recent smoothed value.
        """
        cls = InstitutionalReturnsModel
        if window is None:
            window = cls.CS_VOL_WINDOW
        if ewma_span is None:
            ewma_span = cls.CS_VOL_EWMA_SPAN

        recent = returns.iloc[-window:]

        # Cross-sectional std at each date
        cs_std = recent.std(axis=1)

        # Rolling median for robustness, then EWMA for smoothness
        med_window = min(5, len(cs_std))
        cs_median = cs_std.rolling(window=med_window, min_periods=1).median()
        cs_smoothed = cs_median.ewm(span=ewma_span, min_periods=1).mean()

        return float(cs_smoothed.iloc[-1])

    # ------------------------------------------------------------------
    # Fama-MacBeth Cross-Sectional Regression  →  Beta_1
    # ------------------------------------------------------------------

    @staticmethod
    def fama_macbeth_beta(
        alpha_history: pd.DataFrame,
        returns: pd.DataFrame,
        rebalance_freq: str = "ME",
    ) -> Optional[float]:
        """
        Rolling Fama-MacBeth cross-sectional regression coefficient.

        At each rebalance date t, run the OLS cross-sectional regression:

            R_{i,t+1} = gamma_0,t  +  gamma_1,t * alpha_{i,t}  +  eps

        Collect the time-series of gamma_1 estimates and return the
        EWMA-smoothed value (most recent).

        Returns None if insufficient observations (< FM_MIN_OBS).
        """
        cls = InstitutionalReturnsModel

        if alpha_history.empty or alpha_history.shape[1] < 2:
            return None

        period_returns = (1 + returns).resample(rebalance_freq).prod() - 1
        period_returns.columns = period_returns.columns.astype(str)

        n_snaps = alpha_history.shape[1]
        n_periods = len(period_returns)
        n_pairs = min(n_snaps, n_periods)

        if n_pairs < cls.FM_MIN_OBS:
            return None

        gammas: List[float] = []
        for i in range(n_pairs):
            alpha_snap = alpha_history.iloc[:, i]
            fwd_ret = period_returns.iloc[-(n_pairs - i)]

            common = alpha_snap.dropna().index.intersection(
                fwd_ret.dropna().index
            )
            if len(common) < cls.MIN_ASSETS:
                continue

            x = alpha_snap.loc[common].values
            y = fwd_ret.loc[common].values

            # OLS:  y = [1, x] @ [beta_0, beta_1]^T
            X = np.column_stack([np.ones(len(x)), x])
            try:
                beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
                gammas.append(beta[1])
            except np.linalg.LinAlgError:
                continue

        if len(gammas) < cls.FM_MIN_OBS:
            return None

        # EWMA smoothing of the gamma_1 time-series
        gamma_series = pd.Series(gammas)
        beta_1 = float(
            gamma_series.ewm(span=cls.FM_EWMA_SPAN, min_periods=1)
            .mean()
            .iloc[-1]
        )

        logger.info(
            "Fama-MacBeth Beta_1=%.6f  from %d regressions  "
            "(raw range [%.6f, %.6f])",
            beta_1, len(gammas), min(gammas), max(gammas),
        )
        return beta_1

    # ------------------------------------------------------------------
    # Expected Returns  (Primary Interface)
    # ------------------------------------------------------------------

    @staticmethod
    def expected_returns(
        alpha: pd.Series,
        alpha_history: pd.DataFrame,
        returns: pd.DataFrame,
    ) -> pd.Series:
        """
        Compute expected returns with a two-tier approach and t-stat gate.

        1. **Gate**: Estimate Bayesian IC and its t-statistic.
           If |t| < 1.5 the signal cannot be distinguished from noise
           at a ~87% confidence level → zero all expected returns.

        2. **Primary**:  E[R_i] = Beta_1 * alpha_i
           where Beta_1 is the EWMA-smoothed Fama-MacBeth
           cross-sectional regression slope.

        3. **Fallback** (insufficient regression history):
           E[R_i] = alpha_i * IC_bayesian * cs_vol

        Parameters
        ----------
        alpha : pd.Series
            Current alpha scores (ticker-indexed).
        alpha_history : pd.DataFrame
            Historical alpha snapshots from AlphaMemory.
        returns : pd.DataFrame
            Daily return matrix (dates x tickers).

        Returns
        -------
        pd.Series
            Expected returns per asset.
        """
        cls = InstitutionalReturnsModel

        # --- Step 1: IC estimation + t-stat gate ---
        ic, t_stat, is_significant = cls.rolling_ic(alpha_history, returns)

        if not is_significant:
            logger.warning(
                "IC t-stat (%.2f) < %.1f — signal rejected, zeroing E[R]",
                t_stat, cls.T_STAT_THRESHOLD,
            )
            return pd.Series(0.0, index=alpha.index)

        # --- Step 2: Try Fama-MacBeth Beta_1 ---
        beta_1 = cls.fama_macbeth_beta(alpha_history, returns)

        if beta_1 is not None:
            er = alpha * beta_1
            logger.info(
                "E[R] via Fama-MacBeth: Beta_1=%.6f  "
                "range=[%.6f, %.6f]  (IC gate: t=%.2f)",
                beta_1, er.min(), er.max(), t_stat,
            )
            return er

        # --- Step 3: Fallback to IC * cs_vol scaling ---
        cs_vol = cls.cross_sectional_volatility(returns)
        er = alpha * ic * cs_vol

        logger.info(
            "E[R] via IC scaling (fallback): IC=%.4f  cs_vol=%.6f  "
            "range=[%.6f, %.6f]",
            ic, cs_vol, er.min(), er.max(),
        )
        return er


# ======================================================================
# WalkForwardEngine — Out-of-Sample Validation
# ======================================================================

@dataclass
class WalkForwardResult:
    """Container for a single walk-forward step."""
    step: int
    train_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp
    ic_estimate: float
    ic_t_stat: float
    ic_significant: bool
    beta_1: Optional[float]
    mu: pd.Series
    realized: pd.Series
    rank_ic_oos: float
    long_short_return: float


class WalkForwardEngine:
    """
    Rolling walk-forward validation framework.

    Ensures **zero look-ahead bias** by strictly partitioning every
    computation into training and testing windows:

        |<--- train_months --->|<- test_months ->|
        ^                      ^                  ^
        train_start         train_end/test_start  test_end

    At each step t the engine:

    1. **TRAIN**  — Uses data [t - train_window, t) to:
       - Compute alpha snapshots at each monthly rebalance date
       - Estimate Bayesian IC + t-stat
       - Estimate Fama-MacBeth Beta_1
       - Derive expected returns mu

    2. **PREDICT** — Forms mu = E[R] using ONLY training-window
       information and the most recent alpha snapshot.

    3. **REALIZE** — Observes actual returns over [t, t + test_months).

    4. **EVALUATE** — Rank IC between mu and realised returns;
       long-short quintile spread.

    Alpha snapshots are pre-computed once per unique month-end date
    and cached to avoid redundant recalculation across overlapping
    training windows.
    """

    def __init__(
        self,
        train_months: int = 12,
        test_months: int = 1,
        min_train_obs: int = 30,
        rebalance_freq: str = "ME",
    ):
        self.train_months = train_months
        self.test_months = test_months
        self.min_train_obs = min_train_obs
        self.rebalance_freq = rebalance_freq
        self.results: List[WalkForwardResult] = []

    # ------------------------------------------------------------------
    # Core walk-forward loop
    # ------------------------------------------------------------------

    def run(
        self,
        prices: pd.DataFrame,
        alpha_fn: Callable[[pd.DataFrame], pd.Series],
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> List[WalkForwardResult]:
        """
        Execute rolling walk-forward validation.

        Parameters
        ----------
        prices : pd.DataFrame
            Full price history, dates (index) x tickers (columns).
            Must span at least ``train_months + test_months``.
        alpha_fn : callable
            ``alpha_fn(prices_subset) -> pd.Series`` of alpha scores.
            Called with ONLY data up to the snapshot date — the engine
            guarantees no future data is passed.
        start_date, end_date : str, optional
            Restrict the test-window range.

        Returns
        -------
        List[WalkForwardResult]
        """
        prices = prices.copy()
        prices.index = pd.to_datetime(prices.index)
        prices = prices.sort_index()
        prices.columns = prices.columns.astype(str)

        # Backward-looking daily returns (no future leakage)
        daily_ret = prices.pct_change(fill_method=None).dropna(how="all")
        daily_ret = daily_ret.loc[~daily_ret.index.duplicated(keep="last")]

        # Monthly rebalance grid
        month_ends = daily_ret.resample(self.rebalance_freq).last().index

        if start_date:
            month_ends = month_ends[month_ends >= pd.Timestamp(start_date)]
        if end_date:
            month_ends = month_ends[month_ends <= pd.Timestamp(end_date)]

        if len(month_ends) < self.train_months + self.test_months + 1:
            logger.warning(
                "Insufficient data for walk-forward: %d month-ends, "
                "need >= %d",
                len(month_ends), self.train_months + self.test_months + 1,
            )
            return []

        # --- Pre-compute alpha at every month-end (cache once) ---
        # This avoids redundant alpha_fn calls across overlapping windows.
        # alpha_fn receives prices[:date] — strictly no future data.
        alpha_cache: Dict[pd.Timestamp, pd.Series] = {}
        min_price_rows = 60  # ~3 months minimum for momentum calc
        for m_end in month_ends:
            sub_prices = prices.loc[prices.index <= m_end]
            if len(sub_prices) < min_price_rows:
                continue
            try:
                snap = alpha_fn(sub_prices)
                snap.index = snap.index.astype(str)
                alpha_cache[m_end] = snap
            except Exception:
                continue

        # --- Walk-forward loop ---
        self.results = []
        model = InstitutionalReturnsModel

        for step_idx, test_start_pos in enumerate(
            range(self.train_months, len(month_ends) - self.test_months)
        ):
            train_end_date = month_ends[test_start_pos - 1]
            test_start_date = month_ends[test_start_pos]
            test_end_pos = min(
                test_start_pos + self.test_months, len(month_ends) - 1
            )
            test_end_date = month_ends[test_end_pos]
            train_start_pos = max(0, test_start_pos - self.train_months)
            train_start_date = month_ends[train_start_pos]

            # --- Assemble training-window alpha history ---
            # Only use cached snapshots with dates in [train_start, train_end]
            train_snapshots: Dict[int, pd.Series] = {}
            snap_idx = 0
            for m_end in month_ends[train_start_pos:test_start_pos]:
                if m_end in alpha_cache:
                    train_snapshots[snap_idx] = alpha_cache[m_end]
                    snap_idx += 1

            if len(train_snapshots) < 2:
                continue

            alpha_history = pd.DataFrame(train_snapshots)

            # Current alpha = most recent snapshot in training window
            alpha_current = alpha_history.iloc[:, -1]

            # Training returns (strictly within training window)
            returns_train = daily_ret.loc[
                (daily_ret.index >= train_start_date)
                & (daily_ret.index <= train_end_date)
            ]
            if len(returns_train) < min_price_rows:
                continue

            # --- Estimate IC (training data only) ---
            ic_est, t_stat, is_sig = model.rolling_ic(
                alpha_history, returns_train, self.rebalance_freq
            )

            # --- Estimate Beta_1 (training data only) ---
            beta_1 = model.fama_macbeth_beta(
                alpha_history, returns_train, self.rebalance_freq
            )

            # --- Predicted expected returns (no test data used) ---
            mu = model.expected_returns(
                alpha_current, alpha_history, returns_train
            )

            # --- OUT-OF-SAMPLE realised returns ---
            returns_oos = daily_ret.loc[
                (daily_ret.index >= test_start_date)
                & (daily_ret.index <= test_end_date)
            ]
            if returns_oos.empty:
                continue

            realized = (1 + returns_oos).prod() - 1
            realized.index = realized.index.astype(str)

            # --- OOS evaluation ---
            common = mu.dropna().index.intersection(realized.dropna().index)
            if len(common) < model.MIN_ASSETS:
                continue

            mu_vals = mu.loc[common].values
            real_vals = realized.loc[common].values

            # Guard against constant input (e.g. all-zero mu from t-stat gate)
            if np.std(mu_vals) < 1e-14 or np.std(real_vals) < 1e-14:
                rank_ic_oos = 0.0
            else:
                rank_ic_oos, _ = spearmanr(mu_vals, real_vals)
                if np.isnan(rank_ic_oos):
                    rank_ic_oos = 0.0

            # Long-short quintile spread
            mu_c = mu.loc[common]
            real_c = realized.loc[common]
            n_q = max(len(common) // 5, 1)
            top_q = mu_c.nlargest(n_q).index
            bot_q = mu_c.nsmallest(n_q).index
            ls_return = float(
                real_c.loc[top_q].mean() - real_c.loc[bot_q].mean()
            )

            result = WalkForwardResult(
                step=step_idx,
                train_end=train_end_date,
                test_start=test_start_date,
                test_end=test_end_date,
                ic_estimate=ic_est,
                ic_t_stat=t_stat,
                ic_significant=is_sig,
                beta_1=beta_1,
                mu=mu,
                realized=realized,
                rank_ic_oos=rank_ic_oos,
                long_short_return=ls_return,
            )
            self.results.append(result)

            logger.info(
                "WF step %d: train<=%s  test=[%s, %s]  "
                "IC_train=%.4f  IC_oos=%.4f  LS=%.4f",
                step_idx, train_end_date.date(), test_start_date.date(),
                test_end_date.date(), ic_est, rank_ic_oos, ls_return,
            )

        logger.info(
            "Walk-forward complete: %d steps evaluated", len(self.results)
        )
        return self.results

    # ------------------------------------------------------------------
    # Summary statistics
    # ------------------------------------------------------------------

    def summary(self) -> Dict[str, float]:
        """
        Aggregate walk-forward diagnostics.

        Returns
        -------
        dict
            mean_ic_oos       — Mean out-of-sample rank IC
            median_ic_oos     — Median out-of-sample rank IC
            ic_hit_rate       — Fraction of steps with IC_oos > 0
            mean_ls_return    — Mean long-short quintile return
            ic_decay          — Mean(IC_train - IC_oos), signal decay
            pct_significant   — Fraction of steps where IC was significant
            cumulative_ls     — Cumulative long-short return (compounded)
            n_steps           — Total walk-forward steps
        """
        if not self.results:
            return {
                "mean_ic_oos": 0.0, "median_ic_oos": 0.0,
                "ic_hit_rate": 0.0, "mean_ls_return": 0.0,
                "ic_decay": 0.0, "pct_significant": 0.0,
                "cumulative_ls": 0.0, "n_steps": 0,
            }

        oos_ics = [r.rank_ic_oos for r in self.results]
        train_ics = [r.ic_estimate for r in self.results]
        ls_rets = [r.long_short_return for r in self.results]
        sig_flags = [r.ic_significant for r in self.results]

        cumulative_ls = float(np.prod([1.0 + r for r in ls_rets]) - 1.0)

        return {
            "mean_ic_oos": float(np.mean(oos_ics)),
            "median_ic_oos": float(np.median(oos_ics)),
            "ic_hit_rate": float(np.mean([ic > 0 for ic in oos_ics])),
            "mean_ls_return": float(np.mean(ls_rets)),
            "ic_decay": float(np.mean(
                [t - o for t, o in zip(train_ics, oos_ics)]
            )),
            "pct_significant": float(np.mean(sig_flags)),
            "cumulative_ls": cumulative_ls,
            "n_steps": len(self.results),
        }

    def to_dataframe(self) -> pd.DataFrame:
        """Convert walk-forward results to a DataFrame for analysis."""
        if not self.results:
            return pd.DataFrame()

        records = []
        for r in self.results:
            records.append({
                "step": r.step,
                "train_end": r.train_end,
                "test_start": r.test_start,
                "test_end": r.test_end,
                "ic_train": r.ic_estimate,
                "ic_t_stat": r.ic_t_stat,
                "ic_significant": r.ic_significant,
                "beta_1": r.beta_1,
                "ic_oos": r.rank_ic_oos,
                "ls_return": r.long_short_return,
            })
        return pd.DataFrame(records)


# ======================================================================
# AdvancedReturnsModel — Phase 5
#
# Upgrades over InstitutionalReturnsModel (Phase 2):
#   1. Heteroskedastic Bayesian IC shrinkage (dynamic σ_IC²)
#   2. Forward-looking IC via AR(1) process
#   3. WLS Fama-MacBeth with measurement error correction
# ======================================================================

class AdvancedReturnsModel:
    """
    Advanced expected return model with institutional-grade inference.

    Upgrades over ``InstitutionalReturnsModel``:

    1. **Heteroskedastic Bayesian IC Shrinkage**

       Dynamic posterior replaces fixed-τ shrinkage::

           w = σ_prior² / (σ_prior² + σ_IC² / n)
           IC_post = w · IC_forecast + (1 − w) · IC_prior

       σ_IC² is the rolling variance of monthly ICs — shrinkage
       automatically increases during periods of IC instability (high
       dispersion → less trust in the data → more weight on prior).

    2. **Forward-Looking IC via AR(1)**

       The IC time series is modelled as::

           IC_t = μ + ϕ · (IC_{t−1} − μ) + ε

       The one-step forecast E[IC_{t+1}] = μ + ϕ · (IC_T − μ) replaces
       backward-looking averages, giving a more responsive and unbiased
       signal estimate.

    3. **Fama-MacBeth Measurement Error Fix**

       WLS replaces OLS with weights w_i = 1 / σ_i² (per-asset return
       volatility), down-weighting noisy assets.

       The errors-in-variables attenuation bias is corrected via the
       reliability ratio::

           ρ = 1 − Var(noise) / Var(alpha)
           γ_corrected = γ_WLS / ρ

       Var(noise) is estimated from the first-differences of consecutive
       alpha snapshots: Var(η) ≈ E[Var_cs(Δalpha)] / 2.

    Interface
    ---------
    Drop-in replacement for ``InstitutionalReturnsModel``.  All public
    methods have identical signatures and return types.
    """

    # --- IC parameters ---
    IC_FLOOR: float = 0.02
    IC_PRIOR: float = 0.05
    IC_CAP: float = 0.30
    MIN_PAIRS: int = 30
    MIN_ASSETS: int = 5
    T_STAT_THRESHOLD: float = 1.5

    # --- Heteroskedastic Bayesian shrinkage ---
    # σ_prior² : prior variance of IC.  Encodes the belief that IC is
    # distributed around IC_PRIOR with this spread.  A value of 0.05²
    # means the prior 95% CI for IC is roughly [−0.05, 0.15].
    SIGMA_PRIOR_SQ: float = 0.05 ** 2  # 0.0025

    # --- AR(1) IC forecasting ---
    AR1_MIN_OBS: int = 12  # minimum ICs to fit AR(1)

    # --- Cross-sectional volatility ---
    CS_VOL_WINDOW: int = 63
    CS_VOL_EWMA_SPAN: int = 21

    # --- Fama-MacBeth regression ---
    FM_MIN_OBS: int = 12
    FM_EWMA_SPAN: int = 12
    RELIABILITY_FLOOR: float = 0.10  # min reliability ratio (prevents blow-up)

    # --- Phase 9: EIV Correction Cap ---
    EIV_AMPLIFICATION_CAP: float = 2.0  # Hard cap to prevent optimizer blowups

    # ------------------------------------------------------------------
    # AR(1) Model for IC Time Series
    # ------------------------------------------------------------------

    @staticmethod
    def _ar1_forecast(ic_series: np.ndarray) -> float:
        """
        Fit AR(1) to the IC time series and return E[IC_{T+1}].

        Model:  IC_t = μ + ϕ · (IC_{t−1} − μ) + ε_t

        Parameters
        ----------
        ic_series : np.ndarray
            Ordered monthly IC observations.

        Returns
        -------
        float
            One-step-ahead forecast.  Falls back to sample mean when
            there are fewer than AR1_MIN_OBS observations.
        """
        cls = AdvancedReturnsModel
        n = len(ic_series)

        if n < cls.AR1_MIN_OBS:
            return float(np.mean(ic_series))

        # Demean for estimation
        mu = np.mean(ic_series)
        y = ic_series[1:] - mu     # IC_t − μ
        x = ic_series[:-1] - mu   # IC_{t−1} − μ

        # OLS: ϕ = Σ x·y / Σ x²
        var_x = np.dot(x, x)
        if var_x < 1e-16:
            return float(mu)

        phi = float(np.dot(x, y) / var_x)
        phi = np.clip(phi, -0.99, 0.99)  # enforce stationarity

        # Forecast: E[IC_{T+1}] = μ + ϕ · (IC_T − μ)
        forecast = mu + phi * (ic_series[-1] - mu)

        logger.debug(
            "AR(1): ϕ=%.4f  μ=%.4f  IC_T=%.4f  forecast=%.4f",
            phi, mu, ic_series[-1], forecast,
        )
        return float(forecast)

    # ------------------------------------------------------------------
    # Measurement Error Variance Estimator
    # ------------------------------------------------------------------

    @staticmethod
    def _estimate_noise_variance(alpha_history: pd.DataFrame) -> float:
        """
        Estimate alpha measurement error variance via first differences.

        Var(η) ≈ E_t[ Var_cs(alpha_t − alpha_{t−1}) ] / 2

        Rationale: if alpha = signal + noise, and the signal is
        autocorrelated while noise is i.i.d., consecutive differences
        double the noise variance while the signal component cancels
        (for slowly evolving signals).
        """
        if alpha_history.shape[1] < 2:
            return 0.0

        diffs = alpha_history.diff(axis=1).iloc[:, 1:]
        # Cross-sectional variance of diffs at each snapshot, then average
        cs_var_diffs = diffs.var(axis=0)
        noise_var = float(cs_var_diffs.mean() / 2.0)
        return max(noise_var, 0.0)

    # ------------------------------------------------------------------
    # 1. Rolling IC with Heteroskedastic Bayesian Shrinkage + AR(1)
    # ------------------------------------------------------------------

    @staticmethod
    def rolling_ic(
        alpha_history: pd.DataFrame,
        returns: pd.DataFrame,
        rebalance_freq: str = "ME",
    ) -> Tuple[float, float, bool]:
        """
        Forward-looking IC with heteroskedastic Bayesian shrinkage.

        Procedure
        ---------
        1. Aggregate daily returns to monthly periods.
        2. Pair each alpha snapshot with the corresponding forward
           monthly return.  Compute Spearman rank IC per pair.
        3. Fit AR(1) to the IC series → one-step forecast IC_forecast.
        4. Heteroskedastic Bayesian shrinkage:
              σ_IC² = Var(IC series)
              w = σ_prior² / (σ_prior² + σ_IC² / n)
              IC_post = w · IC_forecast + (1 − w) · IC_prior
        5. Clip to [IC_FLOOR, IC_CAP].
        6. Gate: is_significant = (|t| >= T_STAT_THRESHOLD).

        Returns
        -------
        Tuple[float, float, bool]
            (ic_estimate, t_stat, is_significant)
        """
        cls = AdvancedReturnsModel

        if alpha_history.empty or alpha_history.shape[1] < 2:
            return cls.IC_PRIOR, 0.0, False

        # VALIDATION: Check returns are valid
        if returns.empty:
            logger.error("Rolling IC: Returns DataFrame is empty")
            return cls.IC_PRIOR, 0.0, False

        returns_stats = {
            "n_obs": len(returns),
            "n_assets": len(returns.columns),
            "mean_return": returns.mean().mean(),
            "mean_vol": returns.std().mean(),
            "pct_nan": returns.isna().sum().sum() / returns.size * 100,
        }
        logger.info(f"Rolling IC input: {returns_stats}")

        # --- Monthly return aggregation ---
        period_returns = (1 + returns).resample(rebalance_freq).prod() - 1
        period_returns.columns = period_returns.columns.astype(str)

        if period_returns.empty:
            logger.error("Rolling IC: Period returns aggregation produced empty DataFrame")
            return cls.IC_PRIOR, 0.0, False

        n_snaps = alpha_history.shape[1]
        n_periods = len(period_returns)
        n_pairs = min(n_snaps, n_periods)

        if n_pairs < cls.MIN_PAIRS:
            logger.info(
                "IC: insufficient pairs (%d < %d), returning prior %.4f",
                n_pairs, cls.MIN_PAIRS, cls.IC_PRIOR,
            )
            return cls.IC_PRIOR, 0.0, False

        # --- Compute per-pair Spearman rank ICs ---
        ics: List[float] = []
        for i in range(n_pairs):
            alpha_snap = alpha_history.iloc[:, i]
            fwd_ret = period_returns.iloc[-(n_pairs - i)]

            common = alpha_snap.dropna().index.intersection(
                fwd_ret.dropna().index
            )
            if len(common) < cls.MIN_ASSETS:
                continue

            corr, _ = spearmanr(
                alpha_snap.loc[common].values,
                fwd_ret.loc[common].values,
            )
            if not np.isnan(corr):
                ics.append(corr)

        if len(ics) < cls.MIN_PAIRS:
            logger.info(
                "IC: valid observations (%d) < MIN_PAIRS (%d), returning prior",
                len(ics), cls.MIN_PAIRS,
            )
            return cls.IC_PRIOR, 0.0, False

        ic_arr = np.array(ics)
        n = len(ic_arr)

        # --- t-statistic (on raw IC series) ---
        ic_mean = float(np.mean(ic_arr))
        ic_std = float(np.std(ic_arr, ddof=1))
        if ic_std > 1e-10:
            t_stat = ic_mean / (ic_std / np.sqrt(n))
        else:
            t_stat = 0.0
        is_significant = abs(t_stat) >= cls.T_STAT_THRESHOLD

        # --- Component 2: AR(1) forward-looking IC ---
        ic_forecast = cls._ar1_forecast(ic_arr)

        # --- Component 1: Heteroskedastic Bayesian shrinkage ---
        # σ_IC² adapts to the observed dispersion of IC measurements.
        # When ICs are volatile, σ_IC² is large → w shrinks → more
        # weight on prior.  When ICs are stable, data dominates.
        sigma_ic_sq = float(np.var(ic_arr, ddof=1))
        sigma_prior_sq = cls.SIGMA_PRIOR_SQ

        # w = σ_prior² / (σ_prior² + σ_IC² / n)
        likelihood_var = sigma_ic_sq / max(n, 1)
        w = sigma_prior_sq / (sigma_prior_sq + likelihood_var)

        ic_post = w * ic_forecast + (1.0 - w) * cls.IC_PRIOR

        ic_final = float(np.clip(ic_post, cls.IC_FLOOR, cls.IC_CAP))

        logger.info(
            "IC Statistics: "
            f"sample_mean={ic_mean:.4f}, "
            f"sample_std={ic_std:.4f}, "
            f"t_stat={t_stat:.2f}, "
            f"n_pairs={n}, "
            f"significant={is_significant}, "
            f"IC_posterior={ic_final:.4f} (after Bayesian shrinkage), "
            f"AR1_phi={phi:.3f} (persistence)"
        )

        if not is_significant:
            logger.warning(
                f"IC failed significance gate: |t|={abs(t_stat):.2f} < {cls.T_STAT_THRESHOLD}"
            )

        return ic_final, float(t_stat), is_significant

    # ------------------------------------------------------------------
    # 2. Median Cross-Sectional Volatility with EWMA
    # ------------------------------------------------------------------

    @staticmethod
    def cross_sectional_volatility(
        returns: pd.DataFrame,
        window: Optional[int] = None,
        ewma_span: Optional[int] = None,
    ) -> float:
        """
        Robust cross-sectional dispersion estimate.

        Identical to ``InstitutionalReturnsModel.cross_sectional_volatility``
        — no changes required for Phase 5.
        """
        cls = AdvancedReturnsModel
        if window is None:
            window = cls.CS_VOL_WINDOW
        if ewma_span is None:
            ewma_span = cls.CS_VOL_EWMA_SPAN

        recent = returns.iloc[-window:]
        cs_std = recent.std(axis=1)
        med_window = min(5, len(cs_std))
        cs_median = cs_std.rolling(window=med_window, min_periods=1).median()
        cs_smoothed = cs_median.ewm(span=ewma_span, min_periods=1).mean()

        return float(cs_smoothed.iloc[-1])

    # ------------------------------------------------------------------
    # 3. WLS Fama-MacBeth with Measurement Error Correction
    # ------------------------------------------------------------------

    @staticmethod
    def fama_macbeth_beta(
        alpha_history: pd.DataFrame,
        returns: pd.DataFrame,
        rebalance_freq: str = "ME",
    ) -> Optional[float]:
        """
        WLS Fama-MacBeth cross-sectional regression with EIV correction.

        At each rebalance date t, run::

            R_{i,t+1} = γ_{0,t} + γ_{1,t} · alpha_{i,t} + ε_{i,t}

        using **Weighted Least Squares** with weights w_i = 1/σ_i²
        (rolling per-asset return volatility).

        The raw γ_1 estimates suffer from errors-in-variables attenuation
        bias because alpha is observed with noise.  Correction::

            ρ = 1 − Var(noise) / Var(alpha)
            γ_corrected = γ_WLS / ρ

        where Var(noise) is estimated via first-differences of
        consecutive alpha snapshots (see ``_estimate_noise_variance``).

        Returns None if insufficient observations (< FM_MIN_OBS).
        """
        cls = AdvancedReturnsModel

        if alpha_history.empty or alpha_history.shape[1] < 2:
            return None

        period_returns = (1 + returns).resample(rebalance_freq).prod() - 1
        period_returns.columns = period_returns.columns.astype(str)

        n_snaps = alpha_history.shape[1]
        n_periods = len(period_returns)
        n_pairs = min(n_snaps, n_periods)

        if n_pairs < cls.FM_MIN_OBS:
            return None

        # --- Per-asset volatility for WLS weights ---
        # Trailing 63-day return std; fallback to median for missing tickers
        vol_window = min(63, len(returns))
        asset_vol = returns.iloc[-vol_window:].std()
        asset_vol.index = asset_vol.index.astype(str)
        vol_median = float(asset_vol.median())
        asset_vol = asset_vol.reindex(
            alpha_history.index.astype(str)
        ).fillna(vol_median)

        # --- Measurement error variance from alpha diffs ---
        noise_var = cls._estimate_noise_variance(alpha_history)

        gammas_raw: List[float] = []
        gammas_corrected: List[float] = []

        for i in range(n_pairs):
            alpha_snap = alpha_history.iloc[:, i]
            fwd_ret = period_returns.iloc[-(n_pairs - i)]

            common = alpha_snap.dropna().index.intersection(
                fwd_ret.dropna().index
            )
            if len(common) < cls.MIN_ASSETS:
                continue

            x = alpha_snap.loc[common].values
            y = fwd_ret.loc[common].values

            # --- WLS weights: w_i = 1/σ_i² ---
            sigma_i = asset_vol.reindex(common).values
            sigma_i = np.maximum(sigma_i, 1e-8)
            wls_w = 1.0 / (sigma_i ** 2)
            wls_w = wls_w / wls_w.sum()  # normalise for stability

            # WLS: β = (X'WX)^{-1} X'Wy
            X = np.column_stack([np.ones(len(x)), x])
            W = np.diag(wls_w)
            try:
                XtW = X.T @ W
                beta = np.linalg.solve(XtW @ X, XtW @ y)
                gamma_raw = beta[1]
            except np.linalg.LinAlgError:
                continue

            gammas_raw.append(gamma_raw)

            # --- Component 3: Reliability ratio EIV correction ---
            var_alpha = np.var(x, ddof=1)
            rho = max(
                1.0 - noise_var / max(var_alpha, 1e-12),
                cls.RELIABILITY_FLOOR,
            )

            # Phase 9: Apply 2.0x hard cap on amplification to prevent optimizer blowups
            amplification = 1.0 / rho
            if amplification > cls.EIV_AMPLIFICATION_CAP:
                amplification = cls.EIV_AMPLIFICATION_CAP
                gamma_corrected = gamma_raw * amplification
            else:
                gamma_corrected = gamma_raw / rho

            gammas_corrected.append(gamma_corrected)

        if len(gammas_corrected) < cls.FM_MIN_OBS:
            return None

        # EWMA smoothing of corrected gamma series
        gamma_series = pd.Series(gammas_corrected)
        beta_1 = float(
            gamma_series.ewm(span=cls.FM_EWMA_SPAN, min_periods=1)
            .mean()
            .iloc[-1]
        )

        # Raw (uncorrected) for logging comparison
        gamma_raw_series = pd.Series(gammas_raw)
        beta_1_raw = float(
            gamma_raw_series.ewm(span=cls.FM_EWMA_SPAN, min_periods=1)
            .mean()
            .iloc[-1]
        )

        logger.info(
            "Fama-MacBeth WLS: beta1_raw=%.6f  beta1_corrected=%.6f  "
            "noise_var=%.8f  reliability_avg=%.3f  from %d regressions  "
            "(corrected range [%.6f, %.6f])",
            beta_1_raw, beta_1, noise_var,
            np.mean([r / max(c, 1e-12) for r, c in
                     zip(gammas_raw, gammas_corrected)]),
            len(gammas_corrected),
            min(gammas_corrected), max(gammas_corrected),
        )
        return beta_1

    # ------------------------------------------------------------------
    # Expected Returns (Primary Interface)
    # ------------------------------------------------------------------

    @staticmethod
    def expected_returns(
        alpha: pd.Series,
        alpha_history: pd.DataFrame,
        returns: pd.DataFrame,
    ) -> pd.Series:
        """
        Compute expected returns with all Phase 5 enhancements.

        1. **Gate**: Estimate forward-looking Bayesian IC and its
           t-statistic.  If |t| < T_STAT_THRESHOLD, signal is
           indistinguishable from noise → zero all expected returns.

        2. **Primary**: E[R_i] = β₁_corrected · alpha_i
           where β₁ is the EWMA-smoothed, EIV-corrected, WLS
           Fama-MacBeth cross-sectional regression slope.

        3. **Fallback** (insufficient regression history):
           E[R_i] = alpha_i · IC_post · cs_vol

        Parameters
        ----------
        alpha : pd.Series
            Current alpha scores (ticker-indexed).
        alpha_history : pd.DataFrame
            Historical alpha snapshots from AlphaMemory.
        returns : pd.DataFrame
            Daily return matrix (dates x tickers).

        Returns
        -------
        pd.Series
            Expected returns per asset.
        """
        cls = AdvancedReturnsModel

        # --- Step 1: IC estimation + t-stat gate ---
        ic, t_stat, is_significant = cls.rolling_ic(alpha_history, returns)

        if not is_significant:
            logger.warning(
                "IC t-stat (%.2f) < %.1f — signal rejected, zeroing E[R]",
                t_stat, cls.T_STAT_THRESHOLD,
            )
            return pd.Series(0.0, index=alpha.index)

        # --- Step 2: Try WLS Fama-MacBeth with EIV correction ---
        beta_1 = cls.fama_macbeth_beta(alpha_history, returns)

        if beta_1 is not None:
            er = alpha * beta_1
            logger.info(
                "E[R] via WLS Fama-MacBeth (EIV): beta1=%.6f  "
                "range=[%.6f, %.6f]  (IC gate: t=%.2f)",
                beta_1, er.min(), er.max(), t_stat,
            )
            # VALIDATION: Check μ vector validity
            cls._validate_mu(er, "Fama-MacBeth")
            return er

        # --- Step 3: Fallback to IC * cs_vol scaling ---
        cs_vol = cls.cross_sectional_volatility(returns)
        er = alpha * ic * cs_vol

        logger.info(
            "E[R] via IC scaling (fallback): IC=%.4f  cs_vol=%.6f  "
            "range=[%.6f, %.6f]",
            ic, cs_vol, er.min(), er.max(),
        )
        # VALIDATION: Check μ vector validity
        cls._validate_mu(er, "IC scaling")
        return er

    @staticmethod
    def _validate_mu(mu: pd.Series, context: str) -> None:
        """
        Validate expected returns vector for integrity.

        Phase 8+ Remediation: Prevents μ vector collapse that causes optimizer failures.

        Parameters
        ----------
        mu : pd.Series
            Expected returns vector
        context : str
            Description of computation method (for logging)

        Raises
        ------
        DataIntegrityError
            If μ vector fails validation checks
        """
        # Check if empty
        if mu.empty:
            logger.error(f"Expected returns ({context}): μ vector is empty")
            raise DataIntegrityError(f"Expected returns ({context}): μ vector is empty")

        # Compute statistics
        mu_stats = {
            "mean": float(mu.mean()),
            "std": float(mu.std()),
            "min": float(mu.min()),
            "max": float(mu.max()),
            "pct_nonzero": float((mu.abs() > 1e-8).sum() / len(mu) * 100),
            "decile_spread": float(mu.quantile(0.9) - mu.quantile(0.1)),
        }

        logger.info(f"Expected returns μ ({context}): {mu_stats}")

        # Hard fail if μ entirely zero
        if mu_stats["pct_nonzero"] < 5.0:  # Less than 5% non-zero
            logger.error(
                f"Expected returns collapse ({context}): only {mu_stats['pct_nonzero']:.1f}% non-zero"
            )
            raise DataIntegrityError(
                f"Expected returns vector collapsed (< 5% non-zero elements) in {context}"
            )

        # Warn if low spread
        if mu_stats["decile_spread"] < 1e-4:
            logger.warning(
                f"Low expected return spread ({context}): {mu_stats['decile_spread']:.4f} "
                "(signal may be weak)"
            )

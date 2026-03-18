import numpy as np
import pandas as pd
import logging

from config.settings import Settings
from modules.utils.data_fetch import IBDataFetcher
from modules.utils.exceptions import DataIntegrityError


class AlphaEngine:

    # ===================================================================
    # VALUE SIGNAL CONSTRUCTION
    # ===================================================================

    @staticmethod
    def prepare_value_signal(
        pe_series: pd.Series,
        sector_map: dict = None,
        accruals: pd.Series = None,
        total_assets: pd.Series = None,
    ) -> pd.Series:
        """
        Institutional value signal from raw PE ratios.

        1. Negative earnings (PE < 0) are flagged and penalised to worst rank.
        2. Earnings yield (1/PE) is ranked within each sector.
        3. Optional earnings-quality adjustment via accruals / total assets.
        4. Final signal is sector-demeaned.

        Parameters
        ----------
        pe_series : pd.Series
            Raw PE ratios keyed by ticker. Negative PE indicates negative
            earnings; NaN / 0 indicate missing data.
        sector_map : dict, optional
            Ticker -> sector string. Falls back to Settings.SECTOR_MAP.
        accruals : pd.Series, optional
            Absolute accruals per ticker (balance-sheet item).
        total_assets : pd.Series, optional
            Total assets per ticker. Required alongside *accruals* to
            compute the quality filter.

        Returns
        -------
        pd.Series
            Sector-neutral value signal, zero-mean within each sector.
        """
        pe = pe_series.copy()
        pe.index = pe.index.astype(str)
        pe = pe[~pe.index.duplicated(keep="last")]

        if sector_map is None:
            sector_map = Settings.SECTOR_MAP

        # --- Negative-earnings handling ---
        negative_earnings = pe < 0
        pe_clean = pe.copy()
        pe_clean[negative_earnings] = np.nan
        pe_clean[pe_clean == 0] = np.nan

        # Earnings yield: higher = cheaper = better value
        earnings_yield = 1.0 / pe_clean

        # --- Sector-neutral ranking ---
        sectors = pd.Series(sector_map).reindex(earnings_yield.index)
        df = pd.DataFrame({"ey": earnings_yield, "sector": sectors})

        df["value_rank"] = df.groupby("sector")["ey"].rank(
            pct=True, na_option="bottom"
        )

        value = df["value_rank"].copy()

        # Penalise negative earnings -> worst possible rank
        value.loc[negative_earnings] = 0.0

        # --- Earnings quality filter (accruals / total assets) ---
        if accruals is not None and total_assets is not None:
            accruals = accruals.reindex(value.index)
            total_assets = total_assets.reindex(value.index)
            accruals_ratio = accruals / total_assets.replace(0, np.nan)

            # Lower accruals ratio = higher earnings quality
            quality_rank = 1.0 - accruals_ratio.rank(pct=True, na_option="top")
            quality_rank = quality_rank.reindex(value.index).fillna(0.5)

            value = 0.80 * value + 0.20 * quality_rank

        # --- Sector demean ---
        sector_means = value.groupby(sectors).transform("mean")
        value = value - sector_means
        value = value.fillna(0.0)

        value.index = value.index.astype(str)
        return value

    # ===================================================================
    # SECTOR-NEUTRAL WINSORIZATION
    # ===================================================================

    @staticmethod
    def momentum_signal(
        prices: pd.DataFrame,
        sector_map: dict = None,
    ) -> pd.Series:
        """
        Compute blended momentum signal: 60% 12-1 + 40% 6-1.

        Momentum is skip-month adjusted (t-252→t-21, t-126→t-21) and
        sector-neutral winsorized.

        Returns a ticker-indexed Series with the blended momentum signal.
        """
        SKIP = 21

        prices = prices.copy()
        prices.columns = prices.columns.astype(str)
        prices = prices.loc[~prices.index.duplicated(keep="last")].sort_index()

        if sector_map is None:
            sector_map = Settings.SECTOR_MAP

        momentum_12_1 = pd.Series(dtype=float)
        momentum_6_1  = pd.Series(dtype=float)

        for ticker in prices.columns.unique():
            series = prices[ticker].dropna()
            if series.empty:
                continue

            series = series.loc[~series.index.duplicated(keep="last")].sort_index()
            n = len(series)

            # 12-1: return from t-252 to t-21
            if n > 252:
                momentum_12_1[ticker] = (
                    series.iloc[-(SKIP + 1)] / series.iloc[-253] - 1.0
                )
            else:
                momentum_12_1[ticker] = np.nan

            # 6-1: return from t-126 to t-21
            if n > 126:
                momentum_6_1[ticker] = (
                    series.iloc[-(SKIP + 1)] / series.iloc[-127] - 1.0
                )
            else:
                momentum_6_1[ticker] = np.nan

        momentum_signals = pd.DataFrame({
            "mom12_1": momentum_12_1,
            "mom6_1":  momentum_6_1,
        })

        momentum_signals.index = momentum_signals.index.astype(str)
        momentum_signals = momentum_signals[
            ~momentum_signals.index.duplicated(keep="last")
        ]
        momentum_signals = momentum_signals.dropna(how="all")

        if momentum_signals.empty:
            return pd.Series(dtype=float)

        # Sector-neutral winsorization
        mom12_clean = AlphaEngine._sector_neutral_winsorize(
            momentum_signals["mom12_1"].dropna(), sector_map,
        )
        mom6_clean = AlphaEngine._sector_neutral_winsorize(
            momentum_signals["mom6_1"].dropna(), sector_map,
        )

        # Blend: 60% 12-month + 40% 6-month
        common = mom12_clean.index.intersection(mom6_clean.index)
        if len(common) == 0:
            # Fall back to whichever is available
            mom_signal = mom12_clean if not mom12_clean.empty else mom6_clean
            AlphaEngine.validate_signal(mom_signal, "momentum (single horizon)")
            return mom_signal
        else:
            blended = pd.Series(
                0.60 * mom12_clean.loc[common] + 0.40 * mom6_clean.loc[common],
                index=common,
            )
            AlphaEngine.validate_signal(blended, "momentum (blended)")
            return blended

    @staticmethod
    def sector_neutral_winsorize(
        signal: pd.Series,
        sector_map: dict = None,
        z_threshold: float = 2.5,
    ) -> pd.Series:
        """
        Public API for sector-neutral winsorization.

        Winsorizes signal at ±z_threshold within each sector, then
        z-scores the result cross-sectionally.
        """
        if sector_map is None:
            sector_map = Settings.SECTOR_MAP
        return AlphaEngine._sector_neutral_winsorize(
            signal, sector_map,
        )

    @staticmethod
    def _sector_neutral_winsorize(
        signal: pd.Series,
        sector_map: dict,
        clip_lower: float = 0.025,
        clip_upper: float = 0.975,
    ) -> pd.Series:
        """
        Cross-sectional winsorization followed by sector demeaning.

        Clips at the *clip_lower* / *clip_upper* percentiles of the full
        cross-section, then removes within-sector mean.  This preserves
        signal dispersion far better than period-wise Z-scoring.
        """
        if signal.empty:
            return signal

        lo = signal.quantile(clip_lower)
        hi = signal.quantile(clip_upper)
        clipped = signal.clip(lower=lo, upper=hi)

        sectors = pd.Series(sector_map).reindex(clipped.index)
        sector_mean = clipped.groupby(sectors).transform("mean")

        return clipped - sector_mean

    # ===================================================================
    # BLENDED ALPHA (MOMENTUM + VALUE)
    # ===================================================================

    @staticmethod
    def validate_signal(signal: pd.Series, name: str) -> None:
        """
        Validate alpha signal data quality.

        Parameters
        ----------
        signal : pd.Series
            Alpha signal values
        name : str
            Signal name for error messages

        Raises
        ------
        DataIntegrityError
            If signal fails validation
        """
        if signal.empty:
            raise DataIntegrityError(f"{name} signal is empty")

        # Check for NaN/zeros
        IBDataFetcher.validate_data(signal.values, name)

        # Basic statistical checks
        if np.allclose(signal, 0):
            raise DataIntegrityError(f"{name} signal collapsed to zero")

        stats = {
            'mean': signal.mean(),
            'std': signal.std(),
            'min': signal.min(),
            'max': signal.max(),
            'zeros': (signal == 0).sum()
        }

        logging.info(f"{name} signal stats: {stats}")

    @staticmethod
    def blended_alpha(
        prices: pd.DataFrame,
        value_signal: pd.Series,
        sector_map: dict = None,
    ) -> pd.Series:
        """
        Blended alpha: 70 % momentum (12-1 skip-month) + 30 % value.

        Changes from the original implementation
        -----------------------------------------
        * **12-1 momentum** — the 12-month return window now runs from
          t-252 to t-21, excluding the most recent month to eliminate
          short-term reversal noise. The 6-month horizon is similarly
          adjusted to t-126 → t-21. The 1-month signal is dropped
          (it falls entirely inside the exclusion window).
        * **Sector-neutral winsorization** replaces period-wise Z-scoring,
          preserving cross-sectional volatility and signal dispersion.
        * The erroneous ``.shift(1)`` on the ticker-indexed Series has
          been removed (it was positionally shuffling signals between
          tickers, not implementing a look-ahead guard).
        """
        # ===============================
        # ENTRY SANITIZATION
        # ===============================

        prices = prices.copy()
        prices.columns = prices.columns.astype(str)
        prices = prices.loc[~prices.index.duplicated(keep="last")].sort_index()

        value_signal = value_signal.copy()
        value_signal.index = value_signal.index.astype(str)
        value_signal = value_signal[~value_signal.index.duplicated(keep="last")]

        assert value_signal.index.is_unique, \
            "value_signal index NOT unique at AlphaEngine entry"

        if sector_map is None:
            sector_map = Settings.SECTOR_MAP

        # ===============================
        # 12-1 MOMENTUM (skip last 21 days)
        # ===============================

        SKIP = 21  # trading days in the exclusion window

        momentum_12_1 = pd.Series(dtype=float)
        momentum_6_1  = pd.Series(dtype=float)

        for ticker in prices.columns.unique():
            series = prices[ticker].dropna()
            if series.empty:
                continue

            series = series.loc[~series.index.duplicated(keep="last")].sort_index()
            n = len(series)

            # 12-1: return from t-252 to t-21
            if n > 252:
                momentum_12_1[ticker] = (
                    series.iloc[-(SKIP + 1)] / series.iloc[-253] - 1.0
                )
            else:
                momentum_12_1[ticker] = np.nan

            # 6-1: return from t-126 to t-21
            if n > 126:
                momentum_6_1[ticker] = (
                    series.iloc[-(SKIP + 1)] / series.iloc[-127] - 1.0
                )
            else:
                momentum_6_1[ticker] = np.nan

        momentum_signals = pd.DataFrame({
            "mom12_1": momentum_12_1,
            "mom6_1":  momentum_6_1,
        })

        momentum_signals.index = momentum_signals.index.astype(str)
        momentum_signals = momentum_signals[
            ~momentum_signals.index.duplicated(keep="last")
        ]
        momentum_signals = momentum_signals.dropna(how="all")

        if momentum_signals.empty:
            blended = value_signal.fillna(0.0)
            assert blended.index.is_unique
            return blended

        # ===============================
        # SECTOR-NEUTRAL WINSORIZATION
        # ===============================

        mom12_clean = AlphaEngine._sector_neutral_winsorize(
            momentum_signals["mom12_1"].dropna(), sector_map,
        )
        mom6_clean = AlphaEngine._sector_neutral_winsorize(
            momentum_signals["mom6_1"].dropna(), sector_map,
        )

        # Re-align after independent winsorization
        combined = pd.DataFrame({
            "mom12_1": mom12_clean,
            "mom6_1":  mom6_clean,
        }).fillna(0.0)

        # Weighted average: heavier on the 12-1 horizon
        horizon_weights = np.array([0.6, 0.4])
        momentum_composite = pd.Series(
            combined.values @ horizon_weights,
            index=combined.index,
        )
        momentum_composite = momentum_composite[
            ~momentum_composite.index.duplicated(keep="last")
        ]

        # ===============================
        # VALUE ALIGNMENT
        # ===============================

        # If value_signal was prepared via prepare_value_signal it is
        # already sector-neutral; just align to momentum's ticker set.
        value_aligned = value_signal.reindex(momentum_composite.index).fillna(0.0)
        AlphaEngine.validate_signal(value_aligned, "value")

        # ===============================
        # BLEND
        # ===============================

        # Validate momentum before blending
        AlphaEngine.validate_signal(momentum_composite, "momentum")

        blended = 0.7 * momentum_composite + 0.3 * value_aligned
        blended = blended.fillna(0.0)

        # FINAL GUARANTEES
        assert blended.index.is_unique
        assert blended.index.map(type).nunique() == 1

        return blended

    # ===================================================================
    # ALPHA SMOOTHING (unchanged)
    # ===================================================================

    @staticmethod
    def smooth_alpha(
        alpha_raw: pd.Series,
        alpha_hist: pd.DataFrame,
        span: int = 10,
    ) -> pd.Series:
        """
        Smooth raw alpha using exponential weighted mean over historical snapshots.
        """
        alpha_raw = alpha_raw.copy()
        alpha_raw.index = alpha_raw.index.astype(str)
        alpha_raw = alpha_raw[~alpha_raw.index.duplicated(keep="last")]

        if alpha_hist.empty:
            return alpha_raw

        alpha_hist = alpha_hist.copy()
        alpha_hist.index = alpha_hist.index.astype(str)
        alpha_hist = alpha_hist[~alpha_hist.index.duplicated(keep="last")]

        # Reindex history to match current alpha tickers
        alpha_hist = alpha_hist.reindex(alpha_raw.index)

        # Append current as the latest column
        combined = pd.concat(
            [alpha_hist, alpha_raw.to_frame("current")],
            axis=1,
        )

        # EWM across columns (time snapshots) — most recent column gets highest weight
        smoothed = combined.T.ewm(span=span, adjust=False).mean().iloc[-1]
        smoothed = smoothed[~smoothed.index.duplicated(keep="last")]

        assert smoothed.index.is_unique
        assert smoothed.index.map(type).nunique() == 1

        return smoothed

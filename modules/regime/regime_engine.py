import numpy as np
import pandas as pd
from config.settings import Settings
import logging

class RegimeEngine:
    def __init__(self):
        pass

    def exposure(
        self,
        spy_prices: pd.Series,
        gold_prices: pd.Series = None,
        vix_prices: pd.Series = None,
        yield_10y: pd.Series = None,
        yield_2y: pd.Series = None,
        breadth_pct: float = None
    ) -> float:
        """
        Compute regime-based exposure scale with safe handling for missing data and duplicates.
        """
        if spy_prices.empty or len(spy_prices) < 200:
            logging.warning("SPY data too short or empty (<200 days) – returning default exposure 1.0")
            return 1.0

        # Force unique, sorted index on spy_prices
        spy_prices = spy_prices[~spy_prices.index.duplicated(keep='last')].sort_index()

        sma200 = spy_prices.rolling(200, min_periods=100).mean().iloc[-1]
        current = spy_prices.iloc[-1]

        if pd.isna(sma200) or sma200 == 0:
            logging.warning("SMA200 is NaN or zero – skipping deviation calculation")
            deviation = 0.0
        else:
            deviation = (current - sma200) / sma200

        scale = Settings.MACRO_EXPOSURE_MIN + (Settings.MACRO_EXPOSURE_MAX - Settings.MACRO_EXPOSURE_MIN) * (
            1 / (1 + np.exp(-Settings.SIGMOID_STEEPNESS * deviation))
        )

        # Gold ratio adjustment
        if gold_prices is not None and not gold_prices.empty and len(gold_prices) >= Settings.GOLD_SPY_RATIO_WINDOW:
            try:
                # Force unique, sorted index on gold_prices
                gold_prices = gold_prices[~gold_prices.index.duplicated(keep='last')].sort_index()

                # Safe reindex with forward fill
                ratio = gold_prices.reindex(spy_prices.index, method='ffill') / spy_prices

                if ratio.dropna().empty:
                    raise ValueError("Ratio series empty after alignment")

                ratio_change = ratio.pct_change(Settings.GOLD_SPY_RATIO_WINDOW, fill_method=None).dropna()
                if ratio_change.empty:
                    raise ValueError("No valid ratio changes after pct_change")
                ratio_change = ratio_change.iloc[-1]

                if pd.isna(ratio_change):
                    raise ValueError("Ratio change is NaN")

                z_like = (ratio_change - Settings.GOLD_SPY_LOW_THRESHOLD) / \
                         (Settings.GOLD_SPY_HIGH_THRESHOLD - Settings.GOLD_SPY_LOW_THRESHOLD)

                scale *= 1.0 - 0.35 * np.clip(z_like, 0, 1)
                logging.info(f"Gold adjustment applied: z-like = {z_like:.2f}, scale *= {1.0 - 0.35 * np.clip(z_like, 0, 1):.3f}")
            except Exception as e:
                logging.warning(f"Gold ratio adjustment failed: {e} – skipping gold haircut")
        else:
            logging.info("Gold prices missing or too short – skipping gold adjustment")

        # VIX regime
        if vix_prices is not None and not vix_prices.empty:
            vix_prices = vix_prices[~vix_prices.index.duplicated(keep='last')].sort_index()
            latest_vix = vix_prices.iloc[-1]
            if not pd.isna(latest_vix) and latest_vix > Settings.VIX_HIGH_THRESHOLD:
                scale *= 0.5
                logging.info(f"VIX high ({latest_vix:.1f} > {Settings.VIX_HIGH_THRESHOLD}) – scale *= 0.5")

        # Yield curve inversion
        if yield_10y is not None and yield_2y is not None and not yield_10y.empty and not yield_2y.empty:
            yield_10y = yield_10y[~yield_10y.index.duplicated(keep='last')].sort_index()
            yield_2y = yield_2y[~yield_2y.index.duplicated(keep='last')].sort_index()
            curve = yield_10y.iloc[-1] - yield_2y.iloc[-1]
            if not pd.isna(curve) and curve < Settings.YIELD_CURVE_INVERSION_THRESHOLD:
                scale *= 0.8
                logging.info(f"Yield curve inverted ({curve:.3f} < {Settings.YIELD_CURVE_INVERSION_THRESHOLD}) – scale *= 0.8")

        # Market breadth
        if breadth_pct is not None and not pd.isna(breadth_pct):
            if breadth_pct < Settings.BREADTH_THRESHOLD:
                scale *= 0.75
                logging.info(f"Breadth low ({breadth_pct:.1%} < {Settings.BREADTH_THRESHOLD:.1%}) – scale *= 0.75")

        final_scale = np.clip(scale, Settings.MACRO_EXPOSURE_MIN, Settings.MACRO_EXPOSURE_MAX)
        logging.info(f"Final regime exposure: {final_scale:.2f}")
        return final_scale
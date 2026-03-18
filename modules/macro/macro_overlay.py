import numpy as np
import pandas as pd
from config.settings import Settings
import logging

class MacroOverlay:
    @staticmethod
    def get_exposure_multiplier(regime_scale: float, spy_prices: pd.Series, gold_prices: pd.Series = None) -> float:
        """
        Safe macro multiplier with duplicate index handling and NaN protection.
        """
        if regime_scale is None or np.isnan(regime_scale):
            regime_scale = 1.0

        multiplier = regime_scale

        if gold_prices is not None and not gold_prices.empty:
            try:
                # Remove duplicates in both series
                spy_prices = spy_prices[~spy_prices.index.duplicated(keep='last')].sort_index()
                gold_prices = gold_prices[~gold_prices.index.duplicated(keep='last')].sort_index()

                # Reindex with forward fill
                ratio = gold_prices.reindex(spy_prices.index, method='ffill') / spy_prices

                if ratio.dropna().empty:
                    logging.warning("Gold/SPY ratio empty after alignment – skipping adjustment")
                    return multiplier

                ratio_change = ratio.pct_change(Settings.GOLD_SPY_RATIO_WINDOW, fill_method=None).dropna().iloc[-1]

                if pd.isna(ratio_change):
                    logging.warning("Ratio change NaN – skipping adjustment")
                    return multiplier

                z_like = (ratio_change - Settings.GOLD_SPY_LOW_THRESHOLD) / \
                         (Settings.GOLD_SPY_HIGH_THRESHOLD - Settings.GOLD_SPY_LOW_THRESHOLD)

                multiplier *= 1.0 - 0.35 * np.clip(z_like, 0, 1)
                logging.info(f"Gold adjustment applied: z-like = {z_like:.2f}, multiplier *= {1.0 - 0.35 * np.clip(z_like, 0, 1):.3f}")
            except Exception as e:
                logging.warning(f"Gold ratio adjustment failed: {e} – skipping gold haircut")

        return np.clip(multiplier, 0.0, 1.5)
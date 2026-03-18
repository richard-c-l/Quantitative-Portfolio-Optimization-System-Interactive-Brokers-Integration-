import os
import pandas as pd
import logging
from config.settings import settings

class AlphaMemory:
    PATH = os.path.join(settings.DATA_DIR, "alpha_memory.parquet")
    os.makedirs(settings.DATA_DIR, exist_ok=True)

    @staticmethod
    def load() -> pd.DataFrame:
        """
        Load historical alpha — force string index on load
        """
        if os.path.exists(AlphaMemory.PATH):
            try:
                df = pd.read_parquet(AlphaMemory.PATH)
                # Force ALL index values to string
                df.index = df.index.map(str)

                # Handle duplicate column names (from legacy saves)
                if df.columns.duplicated().any():
                    logging.warning(f"Duplicate columns detected in alpha memory: {df.columns[df.columns.duplicated()].tolist()}")
                    # Keep only unique columns (last occurrence)
                    df = df.loc[:, ~df.columns.duplicated(keep='last')]

                logging.info(f"Loaded alpha memory — rows: {len(df)}, columns: {len(df.columns)}, index type: {type(df.index[0])}")
                return df
            except Exception as e:
                logging.warning(f"Failed to load alpha memory: {e}. Starting fresh.")
                return pd.DataFrame()
        logging.info("No alpha memory file — starting fresh")
        return pd.DataFrame()

    @staticmethod
    def save(alpha: pd.Series):
        """
        Save latest alpha — force string index before any operation
        """
        from datetime import datetime

        hist = AlphaMemory.load()

        # Force string index on incoming alpha
        alpha = alpha.copy()
        alpha.index = alpha.index.map(str)

        # Force string on history
        hist.index = hist.index.map(str)

        # Use timestamp with microseconds as column name to avoid duplicates
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        current = alpha.to_frame(name=timestamp)

        # Ensure no duplicate column names before concat
        if timestamp in hist.columns:
            # This should be extremely rare with microseconds
            timestamp = timestamp + '_dup'

        hist = pd.concat([hist, current], axis=1)
        hist = hist.loc[~hist.index.duplicated(keep='last')].sort_index()

        # Keep last 30 columns (snapshots)
        if len(hist.columns) > 30:
            hist = hist.iloc[:, -30:]

        hist.to_parquet(AlphaMemory.PATH)
        logging.info(f"Saved alpha memory — rows: {len(hist)}, columns: {len(hist.columns)}, index type: {type(hist.index[0])}")
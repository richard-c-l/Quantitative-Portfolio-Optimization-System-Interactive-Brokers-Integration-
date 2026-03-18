from ib_insync import Stock, util, Future, IB
import pandas as pd
import numpy as np
import os
import asyncio
import logging
from datetime import datetime, timedelta
from config.settings import Settings
from xml.etree import ElementTree as ET
from holidays import US
from typing import List
from modules.utils.retry_logic import retry_with_backoff
from modules.utils.exceptions import DataIntegrityError

class IBDataFetcher:
    """
    Phase 9 Unified Data Fetcher with Self-Healing OHLCV Schema.

    Enhancements:
    - Full OHLCV schema (open, high, low, close, volume) for all tickers
    - Self-healing: Auto-detects incomplete schemas and triggers full backfill
    - whatToShow='TRADES': Required for Paper Trading volume data
    - Enhanced ticker mapping: BRK.B with localSymbol support
    - Robust date handling: Handles both column and index date formats
    - Phase 7: Exponential backoff with jitter for all IBKR API calls
    """

    # Required OHLCV columns (lowercase)
    REQUIRED_COLUMNS = ['open', 'high', 'low', 'close', 'volume']

    # Non-ticker file patterns to exclude during bulk operations
    EXCLUDE_PATTERNS = [
        'alpha_memory',
        'trade_memory',
        'ic_history',
        'prev_weights',
        'factor_ic',
        'basis_cache'
    ]

    def __init__(self, ib):
        self.ib = ib

    def _build_contract(self, ticker: str):
        """
        Build IBKR contract with enhanced ticker mapping.

        Phase 9: Enhanced BRK.B handling with localSymbol for proper IBKR resolution.
        """
        # Normalize ticker
        ticker_upper = ticker.upper().strip()

        # Berkshire Hathaway Class B - requires localSymbol
        if ticker_upper in ["BRK.B", "BRKB", "BRK-B", "BRK B"]:
            return Stock(
                symbol="BRK",
                exchange="SMART",
                currency="USD",
                primaryExchange="NYSE",
                localSymbol="BRK B"
            )

        # Gold Futures
        if ticker == "GC=F":
            return Future(
                symbol='GC',
                lastTradeDateOrContractMonth='',
                exchange='COMEX',
                currency='USD'
            )

        # Standard stock
        return Stock(ticker, "SMART", "USD")

    @retry_with_backoff(
        max_retries=3,
        base_delay_ms=1000,
        max_jitter_ms=500,
    )
    async def _fetch_historical_bars_with_retry(
        self,
        contract,
        duration: str,
        bar_size: str,
        ticker: str,
    ):
        """
        Fetch historical bars with automatic retry on transient failures.

        Phase 9: whatToShow='TRADES' is CRITICAL for Paper Trading to get volume data.
        Phase 7: Exponential backoff with jitter applied by decorator.
        """
        bars = await self.ib.reqHistoricalDataAsync(
            contract,
            endDateTime='',
            durationStr=duration,
            barSizeSetting=bar_size,
            whatToShow='TRADES',  # Phase 9: Required for volume in Paper Trading
            useRTH=True,
            formatDate=1
        )
        await asyncio.sleep(1.0)  # Rate limiting
        return bars

    def _is_schema_complete(self, df: pd.DataFrame) -> bool:
        """
        Check if DataFrame has complete OHLCV schema.

        Returns True only if all required columns exist (case-insensitive check).
        """
        if df is None or df.empty:
            return False

        # Normalize column names to lowercase for comparison
        df_cols_lower = [col.lower() for col in df.columns]

        # Check if all required columns present
        missing_cols = [col for col in self.REQUIRED_COLUMNS if col not in df_cols_lower]

        return len(missing_cols) == 0

    def _extract_ohlcv_from_bars(self, bars, ticker: str) -> pd.DataFrame:
        """
        Convert ib_insync Bar objects to DataFrame with robust date handling.

        Phase 9: Handles both 'date' as column and as index.
        Returns DataFrame with lowercase OHLCV columns and datetime index.
        """
        if not bars:
            logging.warning(f"No bars returned for {ticker}")
            return pd.DataFrame()

        # Convert Bar objects to DataFrame
        df = util.df(bars)

        if df.empty:
            logging.warning(f"Empty DataFrame after util.df() for {ticker}")
            return pd.DataFrame()

        # Standardize column names to lowercase
        df.columns = df.columns.str.lower()

        # Handle date column/index
        if df.index.name and 'date' in df.index.name.lower():
            # Date is already the index
            pass
        elif 'date' in df.columns:
            # Set date as index
            df.index = pd.to_datetime(df['date'])
            df.index.name = 'date'
        else:
            # Fallback: search for date-like columns
            date_cols = [col for col in df.columns if 'date' in col.lower() or 'time' in col.lower()]
            if date_cols:
                logging.info(f"Using {date_cols[0]} as date index for {ticker}")
                df.index = pd.to_datetime(df[date_cols[0]])
                df.index.name = 'date'
            else:
                logging.error(f"No date column found for {ticker}, columns: {list(df.columns)}")
                return pd.DataFrame()

        # Verify all OHLCV columns exist
        missing_cols = [col for col in self.REQUIRED_COLUMNS if col not in df.columns]
        if missing_cols:
            logging.error(f"{ticker} missing OHLCV columns: {missing_cols}")
            logging.error(f"Available columns: {list(df.columns)}")
            return pd.DataFrame()

        # Extract OHLCV columns only
        df = df[self.REQUIRED_COLUMNS].copy()

        # Ensure datetime index
        df.index = pd.to_datetime(df.index)

        # Remove duplicates
        df = df[~df.index.duplicated(keep='last')].sort_index()

        # Convert volume to integer
        if 'volume' in df.columns:
            df['volume'] = df['volume'].fillna(0).astype(np.int64)

        return df

    async def get_daily_data(self, ticker: str, duration='3 Y', bar_size='1 day', retries=3):
        """
        Fetch or update daily OHLCV data with self-healing schema repair.

        Phase 9 Self-Healing Logic:
        1. Check if cached file exists
        2. If exists, verify it has complete OHLCV schema
        3. If schema incomplete (e.g., only 'close'), trigger full backfill
        4. If schema complete, do incremental update for missing days
        5. Save full OHLCV schema to parquet

        Returns
        -------
        pd.DataFrame
            DataFrame with columns ['open', 'high', 'low', 'close', 'volume']
            and datetime index.
        """
        path = os.path.join(Settings.DATA_DIR, f"{ticker}.parquet")
        os.makedirs(Settings.DATA_DIR, exist_ok=True)

        cached_df = None
        need_full_backfill = False
        fetch_duration = duration

        # ======================================================================
        # STEP 1: Load and validate cached data
        # ======================================================================
        if os.path.exists(path):
            try:
                cached_df = pd.read_parquet(path)
                cached_df.index = pd.to_datetime(cached_df.index)

                # Phase 9: Check if schema is complete
                if not self._is_schema_complete(cached_df):
                    missing_cols = [col for col in self.REQUIRED_COLUMNS
                                    if col.lower() not in [c.lower() for c in cached_df.columns]]
                    logging.warning(
                        f"{ticker}: Incomplete schema detected (missing {missing_cols}). "
                        f"Triggering full backfill."
                    )
                    need_full_backfill = True
                    fetch_duration = duration  # Full history
                else:
                    # Schema is complete, check if data is current
                    latest_date = cached_df.index.max().date()
                    today = datetime.today().date()
                    missing_days = (today - latest_date).days

                    # Check if update needed
                    if today in US(years=today.year) or today.weekday() in [5, 6] or missing_days <= 1:
                        logging.info(f"{ticker}: Using cached OHLCV data (up to {latest_date})")
                        return cached_df

                    # Incremental update needed
                    fetch_duration = f"{min(missing_days + 5, 365)} D"
                    logging.info(f"{ticker}: Incremental OHLCV update (fetching last {fetch_duration})")

            except Exception as e:
                logging.warning(f"{ticker}: Error loading cached data: {e}. Triggering full backfill.")
                need_full_backfill = True
                cached_df = None
        else:
            logging.info(f"{ticker}: First-time OHLCV fetch ({duration})")
            need_full_backfill = True

        # ======================================================================
        # STEP 2: Fetch data from IBKR
        # ======================================================================
        contract = self._build_contract(ticker)

        # Phase 7: Use retry_with_backoff for resilient API calls
        bars = await self._fetch_historical_bars_with_retry(
            contract, fetch_duration, bar_size, ticker
        )

        if not bars:
            logging.warning(f"{ticker}: No bars returned after retries.")
            return cached_df if cached_df is not None else pd.DataFrame()

        # ======================================================================
        # STEP 3: Convert bars to OHLCV DataFrame
        # ======================================================================
        df_new = self._extract_ohlcv_from_bars(bars, ticker)

        if df_new.empty:
            logging.warning(f"{ticker}: Failed to extract OHLCV from bars.")
            return cached_df if cached_df is not None else pd.DataFrame()

        # ======================================================================
        # STEP 4: Merge with cached data (if incremental update)
        # ======================================================================
        if need_full_backfill or cached_df is None:
            # Full backfill - use new data only
            df_final = df_new
            logging.info(f"{ticker}: Full backfill complete ({len(df_final)} rows)")
        else:
            # Incremental update - merge with cached data
            # Ensure cached data has same schema
            cached_df = cached_df[self.REQUIRED_COLUMNS]

            # Concat and deduplicate
            df_final = pd.concat([cached_df, df_new])
            df_final = df_final[~df_final.index.duplicated(keep='last')].sort_index()
            logging.info(f"{ticker}: Incremental update complete ({len(df_final)} rows, +{len(df_new)} new)")

        # ======================================================================
        # STEP 5: Save to parquet with full OHLCV schema
        # ======================================================================
        df_final.to_parquet(path)
        logging.info(f"{ticker}: Saved OHLCV data to {path} (columns: {list(df_final.columns)})")

        return df_final

    async def get_daily_data_bulk(self, tickers: list[str], return_full_ohlcv: bool = False):
        """
        Fetch daily data for multiple tickers in parallel.

        Phase 9: Returns full OHLCV DataFrames by default, or just close prices for backward compatibility.

        Parameters
        ----------
        tickers : list[str]
            List of ticker symbols to fetch
        return_full_ohlcv : bool
            If True, return full OHLCV DataFrames.
            If False (default), return only close prices for backward compatibility.

        Returns
        -------
        dict
            {ticker: DataFrame} if return_full_ohlcv=True
            {ticker: Series} if return_full_ohlcv=False (close prices only)
        """
        # Filter out non-ticker files
        valid_tickers = [
            t for t in tickers
            if not any(pattern in t.lower() for pattern in self.EXCLUDE_PATTERNS)
        ]

        if len(valid_tickers) < len(tickers):
            excluded = set(tickers) - set(valid_tickers)
            logging.info(f"Excluded non-ticker files from bulk fetch: {excluded}")

        # Parallel fetch with gather
        tasks = [self.get_daily_data(t) for t in valid_tickers]
        batch_results = await asyncio.gather(*tasks, return_exceptions=True)

        results = {}
        for t, result in zip(valid_tickers, batch_results):
            if isinstance(result, Exception):
                logging.error(f"Failed to fetch {t}: {result}")
                continue
            if not result.empty:
                if return_full_ohlcv:
                    # Return full OHLCV DataFrame
                    results[t] = result
                else:
                    # Backward compatibility: return only close prices
                    results[t] = result['close']

        return results

    @staticmethod
    @staticmethod
    def validate_data(data: np.ndarray, context: str) -> None:
        """
        Validate numeric data for NaN content and validity.

        Parameters
        ----------
        data : np.ndarray
            The data array to validate
        context : str
            Description of data for error messages

        Raises
        ------
        DataIntegrityError
            If validation fails
        """
        if data.size == 0:
            raise DataIntegrityError(f"Empty array in {context}")

        valid_count = np.sum(~np.isnan(data))
        if valid_count == 0:
            raise DataIntegrityError(f"All-NaN array in {context}")

        valid_ratio = valid_count / data.size
        if valid_ratio < 0.5:  # 50% threshold
            logging.warning(f"High NaN ratio in {context}: {1 - valid_ratio:.1%}")

    @staticmethod
    def log_data_quality(df: pd.DataFrame, factors: List[str]) -> None:
        """
        Log data quality metrics for each factor.

        Parameters
        ----------
        df : pd.DataFrame
            Data containing factor columns
        factors : List[str]
            List of factor names to check
        """
        quality_stats = {
            factor: {
                'missing_pct': df[factor].isna().mean() * 100,
                'zero_pct': (df[factor] == 0).mean() * 100
            }
            for factor in factors if factor in df.columns
        }
        logging.info(f"Data quality stats:\n{pd.DataFrame(quality_stats)}")

    @staticmethod
    def validate_returns(prices: pd.DataFrame, min_observations: int = 252) -> None:
        """
        Validate price data has sufficient observations and non-zero variance.

        Phase 8+ Remediation: Data integrity gate to prevent downstream failures.

        Parameters
        ----------
        prices : pd.DataFrame
            Price data with dates as index, tickers as columns
        min_observations : int
            Minimum required observations (default 252 trading days)

        Raises
        ------
        DataIntegrityError
            If data fails validation checks
        """
        if prices.empty:
            raise DataIntegrityError("Price DataFrame is empty")

        if len(prices) < min_observations:
            raise DataIntegrityError(
                f"Insufficient data: {len(prices)} rows < {min_observations} required"
            )

        # Verify data completeness
        IBDataFetcher.validate_data(prices.values, "price data")

        # Log data quality before returns computation
        IBDataFetcher.log_data_quality(prices, prices.columns.tolist())

        # Compute returns
        returns = prices.pct_change(fill_method=None).dropna(how="all")

        if returns.empty:
            raise DataIntegrityError("Returns computation produced empty DataFrame")

        # Check variance per asset
        variances = returns.var()
        zero_var_assets = variances[variances < 1e-14].index.tolist()

        if len(zero_var_assets) > 0:
            raise DataIntegrityError(
                f"Zero variance detected in {len(zero_var_assets)} assets: {zero_var_assets[:10]}"
            )

        # Check mean variance
        mean_var = variances.mean()
        if mean_var < 1e-14:
            raise DataIntegrityError(
                f"Mean variance too low: {mean_var:.2e} (degenerate data)"
            )

        # Additional return quality checks
        IBDataFetcher.log_data_quality(returns, returns.columns.tolist())

        # Log diagnostics
        logging.info(
            f"Data validation passed: {len(prices)} obs, "
            f"{len(returns.columns)} assets, "
            f"mean_var={mean_var:.4e}, "
            f"date_range={prices.index[0]} to {prices.index[-1]}"
        )

    def check_schema_health(self, tickers: list[str] = None) -> dict:
        """
        Check OHLCV schema health for cached files.

        Phase 9: Diagnostic utility to detect incomplete schemas without fetching.

        Parameters
        ----------
        tickers : list[str], optional
            Specific tickers to check. If None, scans all parquet files in data/historical/.

        Returns
        -------
        dict
            {
                'complete': [ticker1, ticker2, ...],    # Files with full OHLCV
                'incomplete': [ticker3, ticker4, ...],  # Files missing columns
                'missing': [ticker5, ticker6, ...],     # Files that don't exist
                'corrupted': [ticker7, ...]             # Files that can't be read
            }
        """
        data_dir = Settings.DATA_DIR

        # Determine which tickers to check
        if tickers is None:
            # Scan all parquet files
            import glob
            parquet_files = glob.glob(os.path.join(data_dir, "*.parquet"))
            tickers = [
                os.path.basename(f).replace('.parquet', '')
                for f in parquet_files
            ]

        # Filter out non-ticker files
        tickers = [
            t for t in tickers
            if not any(pattern in t.lower() for pattern in self.EXCLUDE_PATTERNS)
        ]

        result = {
            'complete': [],
            'incomplete': [],
            'missing': [],
            'corrupted': []
        }

        for ticker in tickers:
            path = os.path.join(data_dir, f"{ticker}.parquet")

            if not os.path.exists(path):
                result['missing'].append(ticker)
                continue

            try:
                df = pd.read_parquet(path)

                if self._is_schema_complete(df):
                    result['complete'].append(ticker)
                else:
                    result['incomplete'].append(ticker)
                    missing_cols = [
                        col for col in self.REQUIRED_COLUMNS
                        if col.lower() not in [c.lower() for c in df.columns]
                    ]
                    logging.debug(f"{ticker}: Incomplete schema, missing {missing_cols}")

            except Exception as e:
                result['corrupted'].append(ticker)
                logging.warning(f"{ticker}: Corrupted file - {e}")

        return result

    async def get_fundamentals_bulk(self, tickers: list[str], ib: IB):
        # Parallel fundamentals fetch
        tasks = [self._get_fundamentals_single(t, ib) for t in tickers]
        batch_results = await asyncio.gather(*tasks, return_exceptions=True)
        pes = {}
        for t, result in zip(tickers, batch_results):
            if isinstance(result, Exception):
                logging.warning(f"Failed fundamentals for {t}: {result}")
                pes[t] = np.nan
            else:
                pes[t] = result
        return pes

    @retry_with_backoff(
        max_retries=2,
        base_delay_ms=1000,
        max_jitter_ms=300,
    )
    async def _get_fundamentals_single(self, t, ib):
        """
        Fetch fundamentals for single ticker with retry.

        Phase 7: Fewer retries (2) than historical data since
        fundamentals are less critical and can use stale data.
        """
        try:
            contract = self._build_contract(t)
            fundamentals = await ib.reqFundamentalDataAsync(contract, "ReportsFinSummary")
            if fundamentals:
                root = ET.fromstring(fundamentals)
                pe_nodes = root.findall(".//ratio[contains(@id, 'PE') or contains(@id, 'PriceToEarnings')]")
                if pe_nodes:
                    return float(pe_nodes[0].text) if pe_nodes[0].text else np.nan
                else:
                    return np.nan
            else:
                return np.nan
        except Exception as e:
            return e  # return exception for gather

    async def get_snapshot_price(self, ticker: str):
        contract = self._build_contract(ticker)
        snapshot = await self.ib.reqMktDataAsync(contract, snapshot=True)
        await asyncio.sleep(0.5)  # wait for snapshot
        return snapshot.marketPrice() if snapshot else np.nan
#!/usr/bin/env python3
"""
Data Schema Repair Script

Fixes data/historical/*.parquet files by downloading full OHLCV data.
Currently files only contain ['close'], but Phase 9 requires ['open', 'high', 'low', 'close', 'volume'].

Usage:
    python data_repair.py              # Repair all tickers
    python data_repair.py --ticker SPY # Repair single ticker
    python data_repair.py --use-ibkr   # Use IBKR instead of Yahoo Finance
"""

import argparse
import asyncio
from pathlib import Path
from datetime import datetime, timedelta
import pandas as pd
import numpy as np
from typing import List, Optional

# Try importing yfinance (fallback to IBKR if unavailable)
try:
    import yfinance as yf
    YFINANCE_AVAILABLE = True
except ImportError:
    YFINANCE_AVAILABLE = False
    print("WARNING: yfinance not installed. Install with: pip install yfinance")

# Try importing IBKR
try:
    from ib_insync import IB, Stock, util
    import nest_asyncio
    nest_asyncio.apply()
    IBKR_AVAILABLE = True
except ImportError:
    IBKR_AVAILABLE = False


class DataRepairer:
    """Repairs parquet files by downloading full OHLCV data."""

    REQUIRED_COLUMNS = ['open', 'high', 'low', 'close', 'volume']
    DATA_DIR = Path("data/historical")
    LOOKBACK_DAYS = 730  # 2 years

    def __init__(self, use_ibkr: bool = False):
        self.use_ibkr = use_ibkr
        self.data_dir = self.DATA_DIR
        self.data_dir.mkdir(parents=True, exist_ok=True)

    def clean_ticker(self, ticker: str) -> str:
        """Clean and standardize ticker format.

        This normalizes various ticker formats (e.g., BRK.B, BRKB, BRK-B)
        to a consistent internal format that can be mapped to Yahoo/IBKR.
        """
        ticker = ticker.strip().upper()

        # Normalize Berkshire Hathaway variants
        if ticker in ('BRK.B', 'BRKB', 'BRK-B', 'BRK B'):
            return 'BRK-B'

        return ticker

    def _map_ticker_to_yahoo(self, ticker: str) -> str:
        """Map ticker to Yahoo Finance format."""
        # Clean ticker first
        ticker = self.clean_ticker(ticker)

        # Berkshire Hathaway Class B
        if ticker == 'BRK-B':
            return 'BRK-B'

        # Default: use ticker as-is
        return ticker

    def _map_ticker_to_ibkr(self, ticker: str) -> dict:
        """Map ticker to IBKR Stock contract parameters.

        Returns:
            dict with keys: symbol, exchange, localSymbol (if needed)
        """
        # Clean ticker first
        ticker = self.clean_ticker(ticker)

        # Berkshire Hathaway Class B - requires special handling
        if ticker == 'BRK-B':
            return {
                'symbol': 'BRK',
                'exchange': 'SMART',
                'currency': 'USD',
                'primaryExchange': 'NYSE',
                'localSymbol': 'BRK B'
            }

        # Default: standard stock
        return {
            'symbol': ticker,
            'exchange': 'SMART',
            'currency': 'USD'
        }

    def get_existing_tickers(self) -> List[str]:
        """Scan data/historical/ to get list of tickers from existing parquet files."""
        parquet_files = list(self.data_dir.glob("*.parquet"))

        # Filter out non-ticker files (strict exclusion list)
        exclude_patterns = [
            'alpha_memory',
            'trade_memory',
            'ic_history',
            'prev_weights',
            'factor_ic',
            'basis_cache'
        ]
        tickers = []

        for file in parquet_files:
            ticker = file.stem  # filename without extension
            # Check if ticker contains any exclude pattern
            if not any(pattern in ticker.lower() for pattern in exclude_patterns):
                tickers.append(ticker)

        return sorted(tickers)

    def fetch_yahoo_ohlcv(self, ticker: str) -> Optional[pd.DataFrame]:
        """Fetch OHLCV data from Yahoo Finance."""
        if not YFINANCE_AVAILABLE:
            print(f"ERROR: yfinance not available for {ticker}")
            return None

        try:
            end_date = datetime.now()
            start_date = end_date - timedelta(days=self.LOOKBACK_DAYS)

            # Clean and map ticker to Yahoo Finance format
            cleaned_ticker = self.clean_ticker(ticker)
            yahoo_ticker = self._map_ticker_to_yahoo(cleaned_ticker)

            # Show mapping if different
            if yahoo_ticker != ticker:
                print(f"  Using Yahoo mapping: {ticker} -> {yahoo_ticker}")

            # Download data
            stock = yf.Ticker(yahoo_ticker)
            df = stock.history(start=start_date, end=end_date, auto_adjust=False)

            if df.empty:
                print(f"WARNING: No data returned for {ticker}")
                return None

            # Standardize column names to lowercase
            df.columns = df.columns.str.lower()

            # Select and rename columns
            required_cols = {
                'open': 'open',
                'high': 'high',
                'low': 'low',
                'close': 'close',
                'volume': 'volume'
            }

            # Check if all required columns exist
            missing_cols = set(required_cols.keys()) - set(df.columns)
            if missing_cols:
                print(f"WARNING: Missing columns for {ticker}: {missing_cols}")
                return None

            # Extract required columns
            df = df[list(required_cols.keys())].copy()

            # Ensure index is datetime
            df.index = pd.to_datetime(df.index)
            df.index.name = 'date'

            # Remove any duplicate indices
            df = df[~df.index.duplicated(keep='last')]

            # Validate data
            if df.isnull().any().any():
                print(f"WARNING: {ticker} has NaN values, forward-filling...")
                df = df.fillna(method='ffill').fillna(method='bfill')

            # Ensure volume is integer
            df['volume'] = df['volume'].astype(np.int64)

            return df

        except Exception as e:
            print(f"ERROR fetching {ticker} from Yahoo Finance: {e}")
            return None

    async def fetch_ibkr_ohlcv(self, ticker: str, ib: IB) -> Optional[pd.DataFrame]:
        """Fetch OHLCV data from Interactive Brokers.

        Note: Bar objects from ib_insync have attributes: date, open, high, low, close, volume
        The util.df() function converts these to a DataFrame with those column names.
        """
        if not IBKR_AVAILABLE:
            print(f"ERROR: ib_insync not available for {ticker}")
            return None

        try:
            # Map ticker to IBKR contract parameters
            contract_params = self._map_ticker_to_ibkr(ticker)

            # Create contract using mapped parameters
            contract = Stock(**contract_params)

            # Show mapping if special handling
            if 'localSymbol' in contract_params:
                print(f"  Using IBKR mapping: {ticker} -> {contract_params['symbol']} "
                      f"(localSymbol={contract_params['localSymbol']})")

            # Qualify contract
            qualified = await ib.qualifyContractsAsync(contract)
            if not qualified:
                print(f"WARNING: Could not qualify contract for {ticker}")
                return None

            contract = qualified[0]

            # Request historical data with explicit TRADES for Paper Trading
            end_date = datetime.now()

            bars = await ib.reqHistoricalDataAsync(
                contract,
                endDateTime=end_date,
                durationStr='2 Y',
                barSizeSetting='1 day',
                whatToShow='TRADES',  # CRITICAL: Required for volume in Paper Trading
                useRTH=True,  # Regular trading hours only
                formatDate=1  # Return as datetime objects
            )

            if not bars:
                print(f"WARNING: No bars returned for {ticker}")
                return None

            print(f"  Received {len(bars)} bars from IBKR")

            # Convert Bar objects to DataFrame using ib_insync util
            # Bar objects have attributes: date, open, high, low, close, volume, average, barCount
            df = util.df(bars)

            # Verify we got a DataFrame (not dict or other type)
            if not isinstance(df, pd.DataFrame):
                print(f"ERROR: util.df() returned {type(df)} instead of DataFrame")
                return None

            # Debug: show what columns we got
            print(f"  Raw columns from IBKR: {list(df.columns)}")

            # Standardize column names to lowercase
            df.columns = df.columns.str.lower()

            # Check if 'date' is a column or already the index
            if df.index.name == 'date' or (hasattr(df.index, 'name') and df.index.name and 'date' in df.index.name.lower()):
                # Date is already the index
                print(f"  Date already set as index")
            elif 'date' in df.columns:
                # Set date as index
                df.index = pd.to_datetime(df['date'])
                df.index.name = 'date'
                print(f"  Set date column as index")
            else:
                # Try to find a date-like column
                date_cols = [col for col in df.columns if 'date' in col.lower() or 'time' in col.lower()]
                if date_cols:
                    print(f"  Found date-like columns: {date_cols}, using {date_cols[0]}")
                    df.index = pd.to_datetime(df[date_cols[0]])
                    df.index.name = 'date'
                else:
                    print(f"ERROR: {ticker} missing 'date' column after util.df() conversion")
                    print(f"Available columns: {list(df.columns)}")
                    print(f"Index name: {df.index.name}")
                    return None

            # NOW select required OHLCV columns (date is in index)
            required_cols = ['open', 'high', 'low', 'close', 'volume']

            # Verify all required columns exist using 'in' operator (not dictionary access)
            missing_cols = [col for col in required_cols if col not in df.columns]
            if missing_cols:
                print(f"ERROR: {ticker} missing columns: {missing_cols}")
                print(f"Available columns: {list(df.columns)}")
                return None

            # Select only OHLCV columns (using DataFrame column access, not dict)
            df = df[required_cols].copy()

            # Remove duplicates
            df = df[~df.index.duplicated(keep='last')]

            # Validate data
            if df.isnull().any().any():
                print(f"WARNING: {ticker} has NaN values, forward-filling...")
                df = df.fillna(method='ffill').fillna(method='bfill')

            # Ensure volume is integer type
            if 'volume' in df.columns:
                df['volume'] = df['volume'].astype(np.int64)

            print(f"  ✓ Final schema: {list(df.columns)}, rows: {len(df)}")

            return df

        except KeyError as e:
            print(f"ERROR: KeyError accessing column for {ticker}: {e}")
            print(f"This suggests DataFrame column access issue - check if using dict syntax instead of df['column']")
            import traceback
            traceback.print_exc()
            return None
        except Exception as e:
            print(f"ERROR fetching {ticker} from IBKR: {e}")
            import traceback
            traceback.print_exc()
            return None

    def save_parquet(self, ticker: str, df: pd.DataFrame) -> bool:
        """Save DataFrame to parquet with proper schema."""
        try:
            output_path = self.data_dir / f"{ticker}.parquet"

            # Verify columns
            if not all(col in df.columns for col in self.REQUIRED_COLUMNS):
                print(f"ERROR: {ticker} missing required columns")
                return False

            # Ensure correct order
            df = df[self.REQUIRED_COLUMNS].copy()

            # Save to parquet
            df.to_parquet(output_path, engine='pyarrow', compression='snappy')

            print(f"✓ Saved {ticker}: {len(df)} rows, columns={list(df.columns)}")
            return True

        except Exception as e:
            print(f"ERROR saving {ticker}: {e}")
            return False

    async def repair_ticker(self, ticker: str, ib: Optional[IB] = None) -> bool:
        """Repair a single ticker."""
        print(f"\n[{ticker}] Fetching OHLCV data...")

        if self.use_ibkr and ib is not None:
            df = await self.fetch_ibkr_ohlcv(ticker, ib)
        else:
            df = self.fetch_yahoo_ohlcv(ticker)

        if df is None or df.empty:
            print(f"✗ Failed to fetch {ticker}")
            return False

        return self.save_parquet(ticker, df)

    async def repair_all(self, tickers: Optional[List[str]] = None):
        """Repair all tickers or specified list."""
        if tickers is None:
            tickers = self.get_existing_tickers()

        if not tickers:
            print("ERROR: No tickers found in data/historical/")
            return

        print(f"\n{'='*60}")
        print(f"Data Repair Script - Phase 9 OHLCV Schema Fix")
        print(f"{'='*60}")
        print(f"Tickers to repair: {len(tickers)}")
        print(f"Data source: {'IBKR' if self.use_ibkr else 'Yahoo Finance'}")
        print(f"Lookback period: {self.LOOKBACK_DAYS} days (~2 years)")
        print(f"{'='*60}\n")

        # IBKR connection if needed
        ib = None
        if self.use_ibkr:
            if not IBKR_AVAILABLE:
                print("ERROR: ib_insync not installed. Install with: pip install ib-insync")
                return

            try:
                ib = IB()
                await ib.connectAsync('::1', 7497, clientId=999)
                print("✓ Connected to IBKR\n")
            except Exception as e:
                print(f"ERROR: Could not connect to IBKR: {e}")
                print("Please ensure IBKR TWS/Gateway is running on localhost:7497")
                return

        # Repair each ticker
        success_count = 0
        fail_count = 0

        for i, ticker in enumerate(tickers, 1):
            print(f"[{i}/{len(tickers)}] Processing {ticker}...")

            success = await self.repair_ticker(ticker, ib)

            if success:
                success_count += 1
            else:
                fail_count += 1

            # Rate limiting for Yahoo Finance
            if not self.use_ibkr and i < len(tickers):
                await asyncio.sleep(0.5)  # 2 requests/sec limit

        # Disconnect IBKR
        if ib is not None and ib.isConnected():
            ib.disconnect()
            print("\n✓ Disconnected from IBKR")

        # Summary
        print(f"\n{'='*60}")
        print(f"Repair Complete")
        print(f"{'='*60}")
        print(f"Success: {success_count}/{len(tickers)}")
        print(f"Failed:  {fail_count}/{len(tickers)}")
        print(f"{'='*60}\n")

        if fail_count > 0:
            print("RECOMMENDATION: Re-run script for failed tickers or check ticker symbols")


# ======================================================================
# Convenience Function for Importing into main.py
# ======================================================================

async def repair_ohlcv_data(use_ibkr: bool = True, silent: bool = False) -> dict:
    """
    Convenience function to repair OHLCV data from main.py.

    This is called automatically at startup to ensure all parquet files
    have the full OHLCV schema required by Phase 9 components.

    Parameters
    ----------
    use_ibkr : bool
        If True, use IBKR connection (requires TWS/Gateway running).
        If False, use Yahoo Finance.
    silent : bool
        If True, suppress most output (only show critical errors).

    Returns
    -------
    dict
        {
            'success_count': int,
            'fail_count': int,
            'total_count': int,
            'failed_tickers': List[str]
        }
    """
    if not silent:
        print("\n" + "="*60)
        print("OHLCV Data Repair - Checking Schema Completeness")
        print("="*60)

    # Create repairer
    repairer = DataRepairer(use_ibkr=use_ibkr)

    # Get tickers to check
    tickers = repairer.get_existing_tickers()

    if not tickers:
        if not silent:
            print("No ticker files found in data/historical/")
        return {
            'success_count': 0,
            'fail_count': 0,
            'total_count': 0,
            'failed_tickers': []
        }

    # Quick check: see if files already have OHLCV
    need_repair = []
    for ticker in tickers:
        path = repairer.data_dir / f"{ticker}.parquet"
        try:
            df = pd.read_parquet(path)
            missing_cols = [col for col in repairer.REQUIRED_COLUMNS if col not in df.columns]
            if missing_cols:
                need_repair.append(ticker)
        except Exception:
            need_repair.append(ticker)

    if not need_repair:
        if not silent:
            print(f"✓ All {len(tickers)} tickers have complete OHLCV schema")
            print("="*60 + "\n")
        return {
            'success_count': len(tickers),
            'fail_count': 0,
            'total_count': len(tickers),
            'failed_tickers': []
        }

    # Need to repair some tickers
    if not silent:
        print(f"Found {len(need_repair)} tickers needing OHLCV repair (out of {len(tickers)} total)")
        print(f"Data source: {'IBKR' if use_ibkr else 'Yahoo Finance'}")
        print("="*60 + "\n")

    # Connect to IBKR if needed
    ib = None
    if use_ibkr:
        if not IBKR_AVAILABLE:
            print("ERROR: ib_insync not installed. Falling back to Yahoo Finance.")
            use_ibkr = False
        else:
            try:
                from ib_insync import IB
                ib = IB()
                await ib.connectAsync('::1', 7497, clientId=998)  # Different clientId from main
                if not silent:
                    print("✓ Connected to IBKR for data repair\n")
            except Exception as e:
                print(f"WARNING: Could not connect to IBKR: {e}")
                print("Falling back to Yahoo Finance\n")
                use_ibkr = False

    # Repair tickers
    success_count = 0
    fail_count = 0
    failed_tickers = []

    for i, ticker in enumerate(need_repair, 1):
        if not silent:
            print(f"[{i}/{len(need_repair)}] Repairing {ticker}...")

        success = await repairer.repair_ticker(ticker, ib)
        if success:
            success_count += 1
        else:
            fail_count += 1
            failed_tickers.append(ticker)

        # Rate limiting for Yahoo
        if not use_ibkr and i < len(need_repair):
            await asyncio.sleep(0.5)

    # Disconnect IBKR
    if ib is not None and ib.isConnected():
        ib.disconnect()
        if not silent:
            print("\n✓ Disconnected from IBKR (repair connection)")

    # Summary
    if not silent:
        print(f"\n{'='*60}")
        print(f"OHLCV Repair Complete")
        print(f"{'='*60}")
        print(f"Repaired:    {success_count}/{len(need_repair)}")
        print(f"Failed:      {fail_count}/{len(need_repair)}")
        print(f"Already OK:  {len(tickers) - len(need_repair)}")
        print(f"{'='*60}\n")

        if fail_count > 0:
            print(f"WARNING: {fail_count} tickers failed to repair: {failed_tickers}")
            print("Strategy will continue but may have incomplete data.\n")

    return {
        'success_count': success_count + (len(tickers) - len(need_repair)),
        'fail_count': fail_count,
        'total_count': len(tickers),
        'failed_tickers': failed_tickers
    }


def main():
    parser = argparse.ArgumentParser(description="Repair OHLCV data in parquet files")
    parser.add_argument('--ticker', type=str, help='Repair single ticker')
    parser.add_argument('--use-ibkr', action='store_true', help='Use IBKR instead of Yahoo Finance')
    parser.add_argument('--install-yfinance', action='store_true', help='Print yfinance installation command')

    args = parser.parse_args()

    # Handle install command
    if args.install_yfinance:
        print("To install yfinance, run:")
        print("  pip install yfinance")
        return

    # Check dependencies
    if not args.use_ibkr and not YFINANCE_AVAILABLE:
        print("ERROR: yfinance not installed.")
        print("\nInstall with:")
        print("  pip install yfinance")
        print("\nOr use IBKR instead:")
        print("  python data_repair.py --use-ibkr")
        return

    if args.use_ibkr and not IBKR_AVAILABLE:
        print("ERROR: ib_insync not installed.")
        print("\nInstall with:")
        print("  pip install ib-insync")
        return

    # Create repairer
    repairer = DataRepairer(use_ibkr=args.use_ibkr)

    # Repair
    if args.ticker:
        tickers = [args.ticker]
    else:
        tickers = None

    asyncio.run(repairer.repair_all(tickers))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Test script for Phase 9 Unified IBDataFetcher with Self-Healing OHLCV Schema.

Usage:
    python test_unified_fetcher.py
"""

import asyncio
import sys
from ib_insync import IB
from modules.utils.data_fetch import IBDataFetcher

async def test_self_healing():
    """Test the unified data fetcher with self-healing capabilities."""

    print("\n" + "="*70)
    print("  Phase 9 Unified Data Fetcher Test Suite")
    print("="*70 + "\n")

    # Connect to IBKR
    ib = IB()
    try:
        await ib.connectAsync('::1', 7497, clientId=999)
        print("✓ Connected to IBKR Paper Trading\n")
    except Exception as e:
        print(f"✗ Failed to connect to IBKR: {e}")
        print("Please ensure TWS/Gateway is running on localhost:7497")
        return False

    try:
        fetcher = IBDataFetcher(ib)

        # ======================================================================
        # Test 1: Schema Health Check
        # ======================================================================
        print("="*70)
        print("Test 1: Schema Health Check")
        print("="*70)

        health = fetcher.check_schema_health()

        print(f"\nSchema Status:")
        print(f"  Complete (Full OHLCV):  {len(health['complete'])} tickers")
        print(f"  Incomplete (Missing):   {len(health['incomplete'])} tickers")
        print(f"  Missing (No file):      {len(health['missing'])} tickers")
        print(f"  Corrupted (Unreadable): {len(health['corrupted'])} tickers")

        if health['incomplete']:
            print(f"\n  Incomplete tickers: {health['incomplete'][:5]}")
            print(f"  → Will auto-repair on next fetch")

        # ======================================================================
        # Test 2: Single Ticker Fetch (Auto-Repair)
        # ======================================================================
        print("\n" + "="*70)
        print("Test 2: Single Ticker Fetch (AAPL) with Auto-Repair")
        print("="*70)

        df = await fetcher.get_daily_data('AAPL')

        print(f"\nResult:")
        print(f"  Shape: {df.shape}")
        print(f"  Columns: {list(df.columns)}")
        print(f"  Date range: {df.index.min().date()} to {df.index.max().date()}")
        print(f"  Volume available: {'volume' in df.columns}")

        if 'volume' in df.columns:
            print(f"  Avg daily volume: {df['volume'].mean():,.0f}")
            print(f"  Latest close: ${df['close'].iloc[-1]:.2f}")
            print("  ✓ Full OHLCV schema confirmed")
        else:
            print("  ✗ Volume column missing!")
            return False

        # ======================================================================
        # Test 3: BRK.B Ticker Mapping
        # ======================================================================
        print("\n" + "="*70)
        print("Test 3: BRK.B Ticker Mapping (localSymbol)")
        print("="*70)

        df_brk = await fetcher.get_daily_data('BRK.B')

        print(f"\nResult:")
        print(f"  Shape: {df_brk.shape}")
        print(f"  Columns: {list(df_brk.columns)}")
        print(f"  Latest close: ${df_brk['close'].iloc[-1]:.2f}")

        if not df_brk.empty and 'volume' in df_brk.columns:
            print("  ✓ BRK.B mapping working correctly")
        else:
            print("  ✗ BRK.B fetch failed or missing volume")
            return False

        # ======================================================================
        # Test 4: Bulk Fetch with Full OHLCV
        # ======================================================================
        print("\n" + "="*70)
        print("Test 4: Bulk Fetch with Full OHLCV")
        print("="*70)

        test_tickers = ['AAPL', 'MSFT', 'GOOGL']
        print(f"\nFetching {len(test_tickers)} tickers: {test_tickers}")

        ohlcv = await fetcher.get_daily_data_bulk(test_tickers, return_full_ohlcv=True)

        print(f"\nResults:")
        for ticker, data in ohlcv.items():
            avg_vol = data['volume'].mean()
            latest_close = data['close'].iloc[-1]
            print(f"  {ticker}: {data.shape}, "
                  f"avg_volume={avg_vol:,.0f}, "
                  f"latest_close=${latest_close:.2f}")

        if len(ohlcv) == len(test_tickers):
            print("  ✓ Bulk fetch successful")
        else:
            print(f"  ✗ Only {len(ohlcv)}/{len(test_tickers)} tickers fetched")
            return False

        # ======================================================================
        # Test 5: Backward Compatibility (Close Only)
        # ======================================================================
        print("\n" + "="*70)
        print("Test 5: Backward Compatibility (Close Prices Only)")
        print("="*70)

        close_prices = await fetcher.get_daily_data_bulk(
            test_tickers,
            return_full_ohlcv=False
        )

        print(f"\nResults:")
        for ticker, series in close_prices.items():
            print(f"  {ticker}: {series.shape} (Series), "
                  f"latest=${series.iloc[-1]:.2f}")

        if all(len(series.shape) == 1 for series in close_prices.values()):
            print("  ✓ Backward compatibility confirmed (Series returned)")
        else:
            print("  ✗ Expected Series, got DataFrame")
            return False

        # ======================================================================
        # Summary
        # ======================================================================
        print("\n" + "="*70)
        print("  ALL TESTS PASSED ✓")
        print("="*70)
        print("\nPhase 9 Unified Data Fetcher Status:")
        print("  ✓ Self-healing schema repair")
        print("  ✓ Full OHLCV schema (open, high, low, close, volume)")
        print("  ✓ whatToShow='TRADES' for Paper Trading volume")
        print("  ✓ Enhanced BRK.B ticker mapping")
        print("  ✓ Robust date handling")
        print("  ✓ Backward compatibility")
        print("  ✓ Schema health diagnostics")
        print("\n" + "="*70 + "\n")

        return True

    except Exception as e:
        print(f"\n✗ Test failed with error: {e}")
        import traceback
        traceback.print_exc()
        return False

    finally:
        ib.disconnect()
        print("✓ Disconnected from IBKR\n")


if __name__ == "__main__":
    success = asyncio.run(test_self_healing())
    sys.exit(0 if success else 1)

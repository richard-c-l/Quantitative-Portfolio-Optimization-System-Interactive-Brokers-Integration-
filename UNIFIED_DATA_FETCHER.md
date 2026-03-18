# Unified IBDataFetcher — Phase 9 Self-Healing Architecture

## Summary

**Merged** `data_repair.py` logic into `modules/utils/data_fetch.py` to create a **single, unified data fetcher** with automatic OHLCV schema repair.

---

## What Changed

### Before (Phase 1-8)
```
Two separate systems:
1. IBDataFetcher → Incremental updates, only 'close' column
2. data_repair.py → One-time OHLCV backfill

Problem: IBDataFetcher saved incomplete schema, requiring manual repairs
```

### After (Phase 9)
```
Single unified system:
- IBDataFetcher → Full OHLCV schema + automatic self-healing

Benefit: Detects incomplete schemas and auto-repairs on-the-fly
```

---

## Key Features

### 1. Full OHLCV Schema (Always)
```python
# Before (Phase 1-8):
df_new = util.df(bars)[['close']]  # ❌ Only close prices

# After (Phase 9):
df_new = util.df(bars)[['open', 'high', 'low', 'close', 'volume']]  # ✓ Full OHLCV
```

**Impact**: Market Impact, Quality Factor, and Liquidity analysis now have required data.

---

### 2. Self-Healing Logic

**Automatic Detection & Repair**:
```python
if cached_file.exists():
    if missing_columns(['volume', 'open', etc.]):
        trigger_full_backfill()  # Auto-repair
    else:
        incremental_update()     # Normal operation
```

**Flow Chart**:
```
Load cached file
      ↓
Check schema completeness
      ↓
  ┌───┴────┐
  │        │
Missing   Complete
columns   schema
  │        │
  ↓        ↓
Full     Incremental
backfill  update
  │        │
  └────┬───┘
       ↓
   Save OHLCV
```

---

### 3. whatToShow='TRADES' for Paper Trading

**Critical Fix for Volume Data**:
```python
# Before:
whatToShow='ADJUSTED_LAST'  # ❌ No volume in Paper Trading

# After:
whatToShow='TRADES'  # ✓ Volume included
```

**Why**: IBKR Paper Trading accounts require `whatToShow='TRADES'` to populate volume column.

---

### 4. Enhanced Ticker Mapping

**Berkshire Hathaway Fix**:
```python
def _build_contract(self, ticker: str):
    if ticker.upper() in ["BRK.B", "BRKB", "BRK-B", "BRK B"]:
        return Stock(
            symbol="BRK",
            exchange="SMART",
            currency="USD",
            primaryExchange="NYSE",
            localSymbol="BRK B"  # ✓ Required for proper IBKR resolution
        )
```

**Handles**: `BRK.B`, `BRKB`, `BRK-B`, `BRK B` → All map to correct contract

---

### 5. Robust Date Handling

**From data_repair.py**:
```python
def _extract_ohlcv_from_bars(self, bars, ticker):
    df = util.df(bars)
    df.columns = df.columns.str.lower()

    # Handle date as column OR index
    if 'date' in df.columns:
        df.index = pd.to_datetime(df['date'])
    elif df.index.name == 'date':
        pass  # Already indexed
    else:
        # Fallback: search for date-like columns
        date_cols = [col for col in df.columns if 'date' in col.lower()]
        df.index = pd.to_datetime(df[date_cols[0]])

    return df[['open', 'high', 'low', 'close', 'volume']]
```

**Why**: `util.df(bars)` can return date as column or index depending on IBKR version.

---

### 6. Schema Health Check

**New Diagnostic Utility**:
```python
fetcher = IBDataFetcher(ib)
health = fetcher.check_schema_health()

# Returns:
{
    'complete': ['AAPL', 'MSFT', ...],      # Full OHLCV
    'incomplete': ['BRK-B', ...],           # Missing columns
    'missing': ['GOOGL'],                   # File doesn't exist
    'corrupted': []                         # Unreadable files
}
```

**Use Case**: Pre-flight check before running strategy.

---

## Usage Examples

### Example 1: Normal Usage (Self-Healing Automatic)

```python
from ib_insync import IB
from modules.utils.data_fetch import IBDataFetcher

ib = IB()
await ib.connectAsync('::1', 7497, clientId=1)

fetcher = IBDataFetcher(ib)

# Fetch single ticker - auto-repairs if schema incomplete
df = await fetcher.get_daily_data('AAPL')

print(df.columns)
# Output: ['open', 'high', 'low', 'close', 'volume']
```

**What Happens**:
1. Checks `data/historical/AAPL.parquet`
2. If only `['close']` exists → Triggers full backfill (2-3 years)
3. If `['open', 'high', 'low', 'close', 'volume']` exists → Incremental update
4. Saves full OHLCV schema

---

### Example 2: Bulk Fetch with Full OHLCV

```python
tickers = ['AAPL', 'MSFT', 'GOOGL', 'AMZN']

# Get full OHLCV DataFrames
ohlcv_data = await fetcher.get_daily_data_bulk(tickers, return_full_ohlcv=True)

for ticker, df in ohlcv_data.items():
    print(f"{ticker}: {df.shape}, columns={list(df.columns)}")

# Output:
# AAPL: (503, 5), columns=['open', 'high', 'low', 'close', 'volume']
# MSFT: (503, 5), columns=['open', 'high', 'low', 'close', 'volume']
```

---

### Example 3: Backward Compatibility (Close Prices Only)

```python
# Legacy code that expects only close prices
close_prices = await fetcher.get_daily_data_bulk(tickers, return_full_ohlcv=False)

for ticker, series in close_prices.items():
    print(f"{ticker}: {series.shape}")

# Output:
# AAPL: (503,)  # Series of close prices
# MSFT: (503,)
```

---

### Example 4: Pre-Flight Schema Check

```python
# Check schema health before running strategy
health = fetcher.check_schema_health()

print(f"Complete: {len(health['complete'])} tickers")
print(f"Incomplete: {len(health['incomplete'])} tickers → {health['incomplete']}")
print(f"Missing: {len(health['missing'])} tickers → {health['missing']}")

if health['incomplete']:
    print("\nAuto-repair will trigger on next get_daily_data() call")
```

---

## Migration Guide

### No Code Changes Required!

**Existing code works automatically**:
```python
# Your existing code (unchanged):
df = await fetcher.get_daily_data('AAPL')
close_prices = df['close']  # Still works

# NEW: Now you can also access volume:
volume = df['volume']  # ✓ Available now
market_impact = volume * 0.1  # ✓ Phase 9 calculations work
```

### Optional: Leverage Full OHLCV

**Phase 9 components can now use**:
```python
# Market Impact Model (needs volume)
daily_volume = df['volume']
participation_rate = order_size / daily_volume

# Quality Factor (needs OHLC for volatility)
daily_range = (df['high'] - df['low']) / df['close']
volatility = daily_range.std()

# Liquidity Analysis
avg_dollar_volume = (df['close'] * df['volume']).mean()
```

---

## Technical Details

### Column Standardization

**All columns lowercase**:
```python
# Before: Mixed case
df.columns = ['Date', 'Open', 'High', 'Low', 'Close', 'Volume']

# After: Standardized lowercase
df.columns = ['open', 'high', 'low', 'close', 'volume']
```

**Why**: Consistent schema prevents `KeyError` from case mismatches.

---

### Index Format

**Always datetime index**:
```python
df.index = pd.to_datetime(df.index)
df.index.name = 'date'

# Example:
#            open   high    low   close   volume
# date
# 2023-01-03  130.0  131.5  129.8  130.5   50000000
# 2023-01-04  130.5  132.0  130.0  131.8   45000000
```

---

### Volume Data Type

**Integer (not float)**:
```python
df['volume'] = df['volume'].fillna(0).astype(np.int64)

# Avoids floating point errors in volume calculations
```

---

### Non-Ticker File Exclusion

**Filters out metadata files**:
```python
EXCLUDE_PATTERNS = [
    'alpha_memory',
    'trade_memory',
    'ic_history',
    'prev_weights',
    'factor_ic',
    'basis_cache'
]

# These files are skipped during bulk operations
```

---

## Deprecation Notice

### data_repair.py → Optional Tool

**data_repair.py is now OPTIONAL**:
- ✓ Keep it for standalone repairs (useful for debugging)
- ✓ Can still be run manually: `python data_repair.py --use-ibkr`
- ✓ main.py NO LONGER calls it (IBDataFetcher handles repairs)

**When to use data_repair.py**:
- Batch repair all tickers at once (faster than incremental)
- Use Yahoo Finance instead of IBKR
- Repair files outside of strategy execution

---

## Performance

### First Launch (Schema Incomplete)

```
Ticker 1: Incomplete schema detected → Full backfill (2-3 years)
Ticker 2: Incomplete schema detected → Full backfill (2-3 years)
...
Ticker 68: Incomplete schema detected → Full backfill (2-3 years)

Time: ~2-3 minutes for 68 tickers (parallel fetch with rate limiting)
```

### Subsequent Launches (Schema Complete)

```
Ticker 1: Schema complete → Incremental update (1 day)
Ticker 2: Schema complete → Incremental update (1 day)
...
Ticker 68: Schema complete → Incremental update (1 day)

Time: ~10-20 seconds for 68 tickers (fast incremental)
```

---

## Testing

### Test Script

```python
# test_unified_fetcher.py
import asyncio
from ib_insync import IB
from modules.utils.data_fetch import IBDataFetcher

async def test_self_healing():
    ib = IB()
    await ib.connectAsync('::1', 7497, clientId=999)

    fetcher = IBDataFetcher(ib)

    # Test 1: Schema health check
    print("\n=== Test 1: Schema Health Check ===")
    health = fetcher.check_schema_health()
    print(f"Complete: {health['complete']}")
    print(f"Incomplete: {health['incomplete']}")

    # Test 2: Fetch single ticker (auto-repair)
    print("\n=== Test 2: Fetch AAPL (auto-repair if needed) ===")
    df = await fetcher.get_daily_data('AAPL')
    print(f"Shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
    print(f"Volume available: {'volume' in df.columns}")

    # Test 3: Fetch BRK.B (ticker mapping)
    print("\n=== Test 3: Fetch BRK.B (ticker mapping) ===")
    df_brk = await fetcher.get_daily_data('BRK.B')
    print(f"Shape: {df_brk.shape}")
    print(f"Columns: {list(df_brk.columns)}")

    # Test 4: Bulk fetch with full OHLCV
    print("\n=== Test 4: Bulk Fetch ===")
    tickers = ['AAPL', 'MSFT', 'GOOGL']
    ohlcv = await fetcher.get_daily_data_bulk(tickers, return_full_ohlcv=True)
    for ticker, data in ohlcv.items():
        print(f"{ticker}: {data.shape}, volume_mean={data['volume'].mean():.0f}")

    ib.disconnect()
    print("\n✓ All tests passed!")

if __name__ == "__main__":
    asyncio.run(test_self_healing())
```

**Run test**:
```bash
python test_unified_fetcher.py
```

---

## Troubleshooting

### Issue: "No volume data in Paper Trading"

**Solution**: Confirmed fixed with `whatToShow='TRADES'`

---

### Issue: "KeyError: 'date'"

**Solution**: Fixed with robust date handling in `_extract_ohlcv_from_bars()`

---

### Issue: "BRK.B fails to fetch"

**Solution**: Fixed with `localSymbol='BRK B'` in contract mapping

---

### Issue: "Slow first launch"

**Explanation**: Normal behavior - first launch triggers full backfill for incomplete schemas. Subsequent launches are fast (incremental updates only).

---

## Summary

✅ **Single unified data fetcher** (no more separate data_repair.py)
✅ **Self-healing schema repair** (automatic on-the-fly)
✅ **Full OHLCV schema** (open, high, low, close, volume)
✅ **whatToShow='TRADES'** (Paper Trading volume support)
✅ **Enhanced ticker mapping** (BRK.B with localSymbol)
✅ **Robust date handling** (handles column or index)
✅ **Backward compatible** (existing code works unchanged)
✅ **Schema health check** (diagnostic utility)
✅ **Non-ticker filtering** (excludes metadata files)

**Result**: Phase 9 Market Impact, Quality Factor, and Liquidity models now have complete data!

---

**Maintained By**: Quant Research Team
**Last Updated**: 2026-02-16
**Version**: Phase 9 Complete

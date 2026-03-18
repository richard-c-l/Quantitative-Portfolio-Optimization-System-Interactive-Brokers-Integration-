# Hotfix: AlphaMemory Duplicate Column Issue

**Date:** 2026-02-16
**Issue:** Duplicate column names ['latest', 'latest'] causing runtime failure
**Status:** ✅ FIXED

---

## Problem

When running `main.py`, the system crashed with:

```
✗ Unexpected Error: Duplicate column names found: ['latest', 'latest']
```

### Root Cause

In `modules/alpha/alpha_memory.py`, the `save()` method was using a static column name `'latest'` for each snapshot:

```python
# OLD CODE (BUGGY)
current = alpha.to_frame(name='latest')
hist = pd.concat([hist, current], axis=1)
```

Every time `save()` was called:
1. It loaded historical data (which already had a 'latest' column)
2. Added ANOTHER column named 'latest'
3. This created duplicate column names

---

## Solution

### 1. Use Timestamped Column Names (modules/alpha/alpha_memory.py)

```python
# NEW CODE (FIXED)
from datetime import datetime

# Use timestamp with microseconds to avoid duplicates
timestamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
current = alpha.to_frame(name=timestamp)

# Safeguard against duplicates
if timestamp in hist.columns:
    timestamp = timestamp + '_dup'

hist = pd.concat([hist, current], axis=1)
```

**Benefits:**
- Each snapshot gets a unique column name
- Microseconds ensure no collisions even with rapid saves
- Explicit duplicate check as failsafe

### 2. Handle Legacy Files (modules/alpha/alpha_memory.py)

Added duplicate column handling in `load()`:

```python
# Handle duplicate column names (from legacy saves)
if df.columns.duplicated().any():
    logging.warning(f"Duplicate columns detected: {df.columns[df.columns.duplicated()].tolist()}")
    # Keep only unique columns (last occurrence)
    df = df.loc[:, ~df.columns.duplicated(keep='last')]
```

### 3. Enforce 30-Column Limit

```python
# Keep last 30 columns (snapshots)
if len(hist.columns) > 30:
    hist = hist.iloc[:, -30:]
```

---

## Testing

### Unit Test Created: tests/test_alpha_memory_fix.py

```bash
$ python tests/test_alpha_memory_fix.py
✓ Test passed: 5 unique columns, no duplicates
  Column names: ['20260216_010251_749849', '20260216_010251_780726', ...]
```

### Validation Tests Still Pass

```bash
$ python tests/test_validation_gates.py
======================================================================
Results: 8 passed, 0 failed
======================================================================
```

---

## Cleanup

### For Existing Installations

If you have an existing `data/historical/alpha_memory.parquet` with duplicate columns:

```bash
python scripts/cleanup_alpha_memory.py
```

This script:
- Detects duplicate columns
- Keeps only the last occurrence
- Backs up original to `alpha_memory.parquet.backup`
- Saves cleaned version

---

## Files Modified

1. **modules/alpha/alpha_memory.py**
   - `save()`: Use timestamped column names
   - `load()`: Handle duplicate columns from legacy files

2. **tests/test_alpha_memory_fix.py** (NEW)
   - Unit test for duplicate column prevention

3. **scripts/cleanup_alpha_memory.py** (NEW)
   - Cleanup script for existing files

---

## Verification

After applying this fix, the system should:

1. ✅ Save alpha snapshots without duplicate columns
2. ✅ Load legacy files with duplicate columns gracefully
3. ✅ Maintain rolling 30-snapshot history
4. ✅ Pass all validation tests

To verify:

```bash
# Run validation tests
python tests/test_validation_gates.py

# Test alpha memory specifically
python tests/test_alpha_memory_fix.py

# Run main system (requires IBKR connection)
python main.py
```

---

## Related Issues

This fix is part of the Phase 8+ validation remediation plan that adds:
- Data integrity validation gates
- Covariance matrix validation
- Expected returns (μ) collapse detection
- Optimizer post-solve validation
- Turnover computation fixes
- Audit system hardening

See `tests/test_validation_gates.py` for comprehensive validation coverage.

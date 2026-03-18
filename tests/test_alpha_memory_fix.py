"""
Test AlphaMemory duplicate column fix
"""

import sys
import os
import pandas as pd
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from modules.alpha.alpha_memory import AlphaMemory

def test_alpha_memory_no_duplicates():
    """Verify AlphaMemory doesn't create duplicate columns"""

    # Create temp directory for test
    original_path = AlphaMemory.PATH
    temp_dir = tempfile.mkdtemp()
    AlphaMemory.PATH = os.path.join(temp_dir, "test_alpha_memory.parquet")

    try:
        # Save multiple times with same tickers
        tickers = ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'TSLA']

        for i in range(5):
            alpha = pd.Series([0.1 * i] * 5, index=tickers)
            AlphaMemory.save(alpha)

        # Load and check for duplicates
        hist = AlphaMemory.load()

        assert hist.columns.is_unique, f"Duplicate columns found: {hist.columns[hist.columns.duplicated()].tolist()}"
        assert len(hist.columns) == 5, f"Expected 5 columns, got {len(hist.columns)}"
        print(f"✓ Test passed: {len(hist.columns)} unique columns, no duplicates")
        print(f"  Column names: {hist.columns.tolist()}")

    finally:
        # Cleanup
        AlphaMemory.PATH = original_path
        if os.path.exists(os.path.join(temp_dir, "test_alpha_memory.parquet")):
            os.remove(os.path.join(temp_dir, "test_alpha_memory.parquet"))
        os.rmdir(temp_dir)

if __name__ == "__main__":
    test_alpha_memory_no_duplicates()

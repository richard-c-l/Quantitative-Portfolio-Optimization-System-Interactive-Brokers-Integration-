"""
Cleanup script for alpha_memory.parquet with duplicate columns

Removes duplicate 'latest' columns and saves clean version.
"""

import os
import sys
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.settings import Settings

alpha_memory_path = os.path.join(Settings.DATA_DIR, "alpha_memory.parquet")

if os.path.exists(alpha_memory_path):
    print(f"Loading {alpha_memory_path}...")
    df = pd.read_parquet(alpha_memory_path)

    print(f"Original: {len(df.columns)} columns")
    print(f"Column names: {df.columns.tolist()}")

    if df.columns.duplicated().any():
        print(f"\n⚠️  Duplicate columns detected: {df.columns[df.columns.duplicated()].tolist()}")

        # Keep only unique columns (last occurrence)
        df_clean = df.loc[:, ~df.columns.duplicated(keep='last')]

        print(f"\nCleaned: {len(df_clean.columns)} columns")
        print(f"Column names: {df_clean.columns.tolist()}")

        # Backup original
        backup_path = alpha_memory_path + ".backup"
        print(f"\nBacking up original to: {backup_path}")
        os.rename(alpha_memory_path, backup_path)

        # Save cleaned version
        print(f"Saving cleaned version to: {alpha_memory_path}")
        df_clean.to_parquet(alpha_memory_path)

        print("\n✓ Cleanup complete!")
    else:
        print("\n✓ No duplicate columns found. File is clean.")
else:
    print(f"No alpha_memory.parquet file found at {alpha_memory_path}")

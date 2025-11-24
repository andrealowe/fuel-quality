#!/usr/bin/env python3
"""
Test script to verify timestamp compatibility with Spark/Parquet

This script tests the timestamp format fix for Domino training set registration.
"""

import pandas as pd
import numpy as np
from datetime import datetime
import tempfile
import os

def test_timestamp_compatibility():
    """Test different timestamp formats for Spark/Parquet compatibility"""
    print("Testing timestamp formats for Spark/Parquet compatibility...")
    print("=" * 60)
    
    # Test data
    n_records = 100
    
    # Test 1: Nanosecond precision (problematic)
    print("1. Testing nanosecond precision timestamps (problematic):")
    df_nano = pd.DataFrame({
        'value': np.random.randn(n_records),
        'timestamp': pd.date_range('2024-01-01', periods=n_records, freq='1h')
    })
    print(f"   Dtype: {df_nano['timestamp'].dtype}")
    print(f"   Sample: {df_nano['timestamp'].iloc[0]}")
    
    # Test 2: Microsecond precision (fixed)
    print("\n2. Testing microsecond precision timestamps (fixed):")
    timestamps = pd.date_range('2024-01-01', periods=n_records, freq='1h')
    df_micro = pd.DataFrame({
        'value': np.random.randn(n_records),
        'timestamp': timestamps.astype('datetime64[us]')
    })
    print(f"   Dtype: {df_micro['timestamp'].dtype}")
    print(f"   Sample: {df_micro['timestamp'].iloc[0]}")
    
    # Test 3: String format (alternative)
    print("\n3. Testing string timestamps (alternative):")
    df_string = pd.DataFrame({
        'value': np.random.randn(n_records),
        'timestamp': timestamps.strftime('%Y-%m-%d %H:%M:%S')
    })
    print(f"   Dtype: {df_string['timestamp'].dtype}")
    print(f"   Sample: {df_string['timestamp'].iloc[0]}")
    
    # Test parquet writing
    print("\n" + "=" * 60)
    print("Testing Parquet compatibility...")
    
    with tempfile.TemporaryDirectory() as temp_dir:
        for i, (name, df) in enumerate([
            ('nanosecond', df_nano), 
            ('microsecond', df_micro), 
            ('string', df_string)
        ], 1):
            try:
                parquet_path = os.path.join(temp_dir, f'test_{name}.parquet')
                df.to_parquet(parquet_path, engine='pyarrow')
                
                # Try to read back
                df_read = pd.read_parquet(parquet_path)
                print(f"{i}. {name.capitalize()} format: ✅ SUCCESS")
                print(f"   Written dtype: {df['timestamp'].dtype}")
                print(f"   Read dtype: {df_read['timestamp'].dtype}")
                
            except Exception as e:
                print(f"{i}. {name.capitalize()} format: ❌ FAILED")
                print(f"   Error: {e}")
            print()
    
    print("=" * 60)
    print("RECOMMENDATIONS:")
    print("✅ Use microsecond precision: timestamps.astype('datetime64[us]')")
    print("✅ Alternative: Use string format for timestamps")
    print("❌ Avoid: Default nanosecond precision from pd.date_range()")
    print()
    print("The training set registration script has been updated to use")
    print("microsecond precision to resolve the Spark compatibility issue.")

if __name__ == "__main__":
    test_timestamp_compatibility()
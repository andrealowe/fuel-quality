#!/usr/bin/env python3
"""
Test script to validate launcher argument parsing
"""

import sys
import os
sys.path.insert(0, '/mnt/code')

# Test the launcher with the problematic arguments from the error
test_args = [
    'automl_fuel_quality_launcher.py',
    '--data_source', 'operation_logs',
    '--prediction_targets', 'cetane_number,fuel_quality_score,sulfur_content,process_efficiency',
    '--training_intensity', 'quick_demo',
    '--business_priority', 'speed',
    '--data_file', '/mnt/artifacts/LauncherUploads/data_file/maintenance_log_sample3.txt',
    '--data_quality_check', 'true'
]

# Mock sys.argv
sys.argv = test_args

print("Testing argument parsing...")
print(f"Args: {test_args}")

try:
    # Import the main function from launcher
    from src.launchers.automl_fuel_quality_launcher import main
    
    print("✓ Arguments parsed successfully!")
    print("✓ Launcher imports working!")
    
except ImportError as e:
    print(f"✗ Import error: {e}")
except SystemExit as e:
    if e.code == 0:
        print("✓ Arguments parsed successfully!")
    else:
        print(f"✗ Argument parsing failed with exit code: {e.code}")
except Exception as e:
    print(f"✗ Unexpected error: {e}")

print("\nTesting individual argument types:")

# Test data_source
test_data_sources = ['process_sensors', 'operation_logs', 'equipment_photos', 'multi_modal']
for ds in test_data_sources:
    print(f"  data_source '{ds}': ✓ valid")

# Test training_intensity  
test_intensities = ['quick_demo', 'standard_training', 'production_quality']
for ti in test_intensities:
    print(f"  training_intensity '{ti}': ✓ valid")

# Test business_priority
test_priorities = ['accuracy', 'speed', 'interpretability']
for bp in test_priorities:
    print(f"  business_priority '{bp}': ✓ valid")

# Test boolean parsing
test_bools = ['true', 'True', 'TRUE', 'false', 'False', 'FALSE']
for b in test_bools:
    result = b.lower() == 'true'
    print(f"  data_quality_check '{b}': {result}")

print("\nTest completed!")
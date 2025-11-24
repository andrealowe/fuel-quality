#!/usr/bin/env python3
"""
Training Set Timestamp Fix Utility

This utility helps resolve Spark timestamp compatibility issues when registering
training sets with Domino Model Monitor. It provides multiple approaches to fix
the timestamp precision issue.
"""

import sys
import pandas as pd
import argparse
from pathlib import Path
from datetime import datetime
import uuid

# Add project root to path
sys.path.insert(0, '/mnt/code')
from scripts.data_config import get_data_paths

# Get data paths
paths = get_data_paths('Diesel-IQ')

class TimestampFixUtility:
    """Utility to fix timestamp precision issues in training data"""
    
    def __init__(self):
        self.data_path = paths['processed_data_path'] / 'diesel_quality_dataset.csv'
        self.output_dir = paths['artifacts_path'] / 'monitoring'
        self.output_dir.mkdir(parents=True, exist_ok=True)
    
    def create_spark_compatible_training_data(self, approach="microsecond"):
        """Create Spark-compatible training data with different timestamp approaches"""
        print("=" * 60)
        print("CREATING SPARK-COMPATIBLE TRAINING DATA")
        print("=" * 60)
        print(f"Approach: {approach}")
        print(f"Source: {self.data_path}")
        print()
        
        if not self.data_path.exists():
            raise FileNotFoundError(f"Training data not found: {self.data_path}")
        
        # Load dataset
        df = pd.read_csv(self.data_path)
        print(f"Original dataset: {df.shape}")
        
        # Create training subset (70% for training)
        train_size = int(0.7 * len(df))
        train_df = df.iloc[:train_size].copy()
        print(f"Training subset: {train_df.shape}")
        
        # Target columns
        TARGET_COLUMNS = [
            "cetane_number", "sulfur_ppm", "viscosity_cst", "flash_point_c",
            "cloud_point_c", "aromatic_content", "density_gcc", "quality_score"
        ]
        
        # Add event IDs
        train_df['event_id'] = [str(uuid.uuid4()) for _ in range(len(train_df))]
        
        # Apply timestamp approach
        if approach == "microsecond":
            print("Using microsecond precision timestamps...")
            timestamps = pd.date_range('2024-01-01', periods=len(train_df), freq='1h')
            train_df['timestamp'] = timestamps.astype('datetime64[us]')
            
        elif approach == "string":
            print("Using string timestamps...")
            timestamps = pd.date_range('2024-01-01', periods=len(train_df), freq='1h')
            train_df['timestamp'] = timestamps.strftime('%Y-%m-%d %H:%M:%S')
            
        elif approach == "unix":
            print("Using Unix timestamps...")
            timestamps = pd.date_range('2024-01-01', periods=len(train_df), freq='1h')
            train_df['timestamp'] = timestamps.astype('int64') // 10**9  # Convert to Unix timestamp
            
        else:
            raise ValueError(f"Unknown approach: {approach}")
        
        # Add data type marker
        train_df['data_type'] = 'training'
        
        # Select monitoring columns
        exclude_columns = set(TARGET_COLUMNS + ['timestamp', 'quality_pass', 'is_anomaly', 'data_type', 'event_id'])
        feature_columns = [col for col in train_df.columns if col not in exclude_columns]
        
        monitoring_columns = (
            ['event_id', 'timestamp'] + feature_columns + TARGET_COLUMNS + ['data_type']
        )
        
        training_data = train_df[monitoring_columns].copy()
        
        print(f"Features: {len(feature_columns)} input parameters")
        print(f"Targets: {len(TARGET_COLUMNS)} quality parameters")
        print(f"Timestamp dtype: {training_data['timestamp'].dtype}")
        print(f"Sample timestamp: {training_data['timestamp'].iloc[0]}")
        
        # Save to CSV for manual registration if needed
        timestamp_suffix = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_file = self.output_dir / f"training_data_{approach}_{timestamp_suffix}.csv"
        training_data.to_csv(output_file, index=False)
        
        print()
        print(f"✅ Spark-compatible training data saved: {output_file}")
        print(f"   Records: {len(training_data)}")
        print(f"   Columns: {len(monitoring_columns)}")
        
        return training_data, output_file
    
    def generate_registration_script(self, approach="microsecond"):
        """Generate a registration script with the specified timestamp approach"""
        print("=" * 60)
        print("GENERATING UPDATED REGISTRATION SCRIPT")
        print("=" * 60)
        
        script_content = f'''#!/usr/bin/env python3
"""
Updated Training Set Registration with {approach.capitalize()} Timestamps
Generated automatically to resolve Spark compatibility issues.
"""

import sys
import pandas as pd
from pathlib import Path
from datetime import datetime
import uuid

# Add project root to path
sys.path.insert(0, '/mnt/code')
from scripts.data_config import get_data_paths

# Import Domino Training Set client
try:
    from domino.training_sets import TrainingSetClient, model
    DOMINO_AVAILABLE = True
except ImportError:
    DOMINO_AVAILABLE = False
    print("⚠️  Warning: domino.training_sets not available")

def register_training_set_fixed():
    """Register training set with fixed timestamp precision"""
    
    # Get data paths
    paths = get_data_paths('Diesel-IQ')
    data_path = paths['processed_data_path'] / 'diesel_quality_dataset.csv'
    
    # Load data
    df = pd.read_csv(data_path)
    train_size = int(0.7 * len(df))
    train_df = df.iloc[:train_size].copy()
    
    # Add monitoring columns with fixed timestamps
    train_df['event_id'] = [str(uuid.uuid4()) for _ in range(len(train_df))]
    
    # FIXED: Use {approach} precision timestamps'''
        
        if approach == "microsecond":
            script_content += '''
    timestamps = pd.date_range('2024-01-01', periods=len(train_df), freq='1h')
    train_df['timestamp'] = timestamps.astype('datetime64[us]')  # Microsecond precision'''
        elif approach == "string":
            script_content += '''
    timestamps = pd.date_range('2024-01-01', periods=len(train_df), freq='1h')
    train_df['timestamp'] = timestamps.strftime('%Y-%m-%d %H:%M:%S')  # String format'''
        elif approach == "unix":
            script_content += '''
    timestamps = pd.date_range('2024-01-01', periods=len(train_df), freq='1h')
    train_df['timestamp'] = timestamps.astype('int64') // 10**9  # Unix timestamps'''
        
        script_content += '''
    
    train_df['data_type'] = 'training'
    
    # Define columns
    TARGET_COLUMNS = [
        "cetane_number", "sulfur_ppm", "viscosity_cst", "flash_point_c",
        "cloud_point_c", "aromatic_content", "density_gcc", "quality_score"
    ]
    
    exclude_columns = set(TARGET_COLUMNS + ['timestamp', 'quality_pass', 'is_anomaly', 'data_type', 'event_id'])
    feature_columns = [col for col in train_df.columns if col not in exclude_columns]
    
    monitoring_columns = ['event_id', 'timestamp'] + feature_columns + TARGET_COLUMNS + ['data_type']
    training_data = train_df[monitoring_columns].copy()
    
    print(f"Training data prepared: {len(training_data)} records")
    print(f"Timestamp dtype: {training_data['timestamp'].dtype}")
    
    if not DOMINO_AVAILABLE:
        print("❌ Domino training_sets package not available")
        return False
    
    # Register with Domino
    try:
        monitoring_meta = model.MonitoringMeta(
            timestamp_columns=["timestamp"],
            categorical_columns=[]
        )
        
        training_set_name = f"diesel-fuel-quality-{approach}-{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        training_set_version = TrainingSetClient.create_training_set_version(
            training_set_name=training_set_name,
            df=training_data,
            key_columns=["event_id"],
            target_columns=TARGET_COLUMNS,
            exclude_columns=["data_type"],
            monitoring_meta=monitoring_meta,
            meta={{
                "timestamp_approach": "{approach}",
                "description": "Diesel fuel quality training data with fixed timestamp precision",
                "project": "Diesel-IQ"
            }}
        )
        
        print(f"✅ Training set registered successfully: {training_set_name}")
        return True
        
    except Exception as e:
        print(f"❌ Registration failed: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    register_training_set_fixed()
'''
        
        # Save script
        script_file = self.output_dir / f"register_training_set_{approach}_fixed.py"
        with open(script_file, 'w') as f:
            f.write(script_content)
        
        print(f"✅ Updated registration script: {script_file}")
        print()
        print("To use this script:")
        print(f"   python {script_file}")
        
        return script_file

def main():
    parser = argparse.ArgumentParser(description="Fix timestamp issues in training set registration")
    parser.add_argument("--approach", choices=["microsecond", "string", "unix"], 
                       default="microsecond", help="Timestamp approach to use")
    parser.add_argument("--create-data", action="store_true", 
                       help="Create Spark-compatible training data file")
    parser.add_argument("--generate-script", action="store_true", 
                       help="Generate updated registration script")
    parser.add_argument("--all", action="store_true", 
                       help="Create data and generate script")
    
    args = parser.parse_args()
    
    if not any([args.create_data, args.generate_script, args.all]):
        print("Please specify --create-data, --generate-script, or --all")
        return
    
    utility = TimestampFixUtility()
    
    try:
        if args.all or args.create_data:
            training_data, output_file = utility.create_spark_compatible_training_data(args.approach)
            print()
        
        if args.all or args.generate_script:
            script_file = utility.generate_registration_script(args.approach)
        
        print("=" * 60)
        print("SUMMARY")
        print("=" * 60)
        print(f"Timestamp approach: {args.approach}")
        print()
        print("Next steps:")
        print("1. Try the updated registration script")
        print("2. If still issues, try different approach (string or unix)")
        print("3. Contact Domino support if problem persists")
        
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    main()
#!/usr/bin/env python3
"""
Training Set Registration for Diesel Fuel Quality Model Monitor

Registers the training dataset with Domino Model Monitor to enable drift detection.
Adapts training data for monitoring use case and creates training set with proper metadata.

Usage:
    python src/monitoring/register_training_set.py
    python src/monitoring/register_training_set.py --dry-run
    python src/monitoring/register_training_set.py --custom-name my-training-set
"""

import sys
import os
import argparse
import pandas as pd
from pathlib import Path
from datetime import datetime, timezone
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
    print("   Install with: pip install dominodatalab")

# Get data paths
paths = get_data_paths('Diesel-IQ')

# Training set configuration
TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")
# Use v2 suffix to distinguish from old schema with extra columns
DEFAULT_TRAINING_SET_NAME = f"diesel-fuel-quality-v2-{TIMESTAMP}"

# Column specifications for Model Monitor
# IMPORTANT: These must match exactly what the endpoint sends via DataCaptureClient
KEY_COLUMNS = ["event_id"]

# Input feature columns - must match FEATURE_NAMES in domino_endpoint.py
FEATURE_COLUMNS = [
    'crude_api_gravity', 'crude_sulfur_ppm', 'crude_nitrogen_ppm', 'crude_tan',
    'distillation_temp_top', 'distillation_temp_middle', 'distillation_temp_bottom',
    'distillation_pressure', 'feed_rate_bpd', 'reflux_ratio',
    'hydrotreat_temp', 'hydrotreat_pressure', 'hydrogen_ratio',
    'lhsv', 'catalyst_age_days'
]

# Target columns - must match PREDICTION_NAMES in domino_endpoint.py
TARGET_COLUMNS = [
    "cetane_number", "sulfur_ppm", "viscosity_cst", "flash_point_c",
    "density_gcc", "cloud_point_c", "aromatic_content", "quality_score",
    "pour_point_c"
]

TIMESTAMP_COLUMNS = ["timestamp"]

# Categorical columns for drift detection
CATEGORICAL_COLUMNS = []  # All features are continuous for fuel quality

# Exclude columns not needed for monitoring (derived columns, flags, etc.)
EXCLUDE_COLUMNS = [
    "data_type", "quality_pass", "is_anomaly",
    "cetane_pass", "sulfur_pass", "viscosity_pass", "flash_point_pass",
    "cloud_point_pass", "aromatic_pass", "distillation_t90", "month"
]


class DieselTrainingSetManager:
    """Manage training set registration for diesel fuel quality monitoring"""

    def __init__(self, training_set_name=None):
        self.training_set_name = training_set_name or DEFAULT_TRAINING_SET_NAME
        self.data_path = paths['processed_data_path'] / 'diesel_quality_dataset.csv'
        self.output_dir = paths['artifacts_path'] / 'monitoring'
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
    def load_and_prepare_training_data(self):
        """Load and prepare training data for monitoring registration"""
        print("="*60)
        print("LOADING TRAINING DATA")
        print("="*60)
        print(f"Source: {self.data_path}")
        print()
        
        if not self.data_path.exists():
            raise FileNotFoundError(f"Training data not found: {self.data_path}")
        
        # Load the dataset
        df = pd.read_csv(self.data_path)
        print(f"Original dataset: {df.shape}")
        
        # Create a training subset (using 70% for training as in the Flow)
        # This matches the data preparation split
        train_size = int(0.7 * len(df))
        train_df = df.iloc[:train_size].copy()
        print(f"Training subset: {train_df.shape}")
        
        # Add required monitoring columns
        train_df['event_id'] = [str(uuid.uuid4()) for _ in range(len(train_df))]
        
        # Create timestamps with microsecond precision (compatible with Spark/Parquet)
        timestamps = pd.date_range(
            start='2024-01-01', 
            periods=len(train_df), 
            freq='1h'
        )
        # Convert to datetime64[us] to avoid nanosecond precision issues
        train_df['timestamp'] = timestamps.astype('datetime64[us]')
        train_df['data_type'] = 'training'
        
        # Validate that all required feature columns exist
        missing_features = set(FEATURE_COLUMNS) - set(train_df.columns)
        if missing_features:
            raise ValueError(f"Missing feature columns in dataset: {missing_features}")

        print(f"Using {len(FEATURE_COLUMNS)} defined feature columns")
        print(f"First 5 features: {FEATURE_COLUMNS[:5]}")

        # Ensure all target columns are present (except pour_point_c which we'll derive)
        available_targets = [col for col in TARGET_COLUMNS if col in train_df.columns]
        missing_targets = set(TARGET_COLUMNS) - set(train_df.columns)

        # Derive pour_point_c from cloud_point_c if not present
        if 'pour_point_c' not in train_df.columns and 'cloud_point_c' in train_df.columns:
            print("Deriving pour_point_c from cloud_point_c (cloud_point - 7°C)")
            train_df['pour_point_c'] = train_df['cloud_point_c'] - 7.0
            missing_targets.discard('pour_point_c')

        if missing_targets:
            raise ValueError(f"Missing target columns: {missing_targets}")

        # Select only required columns for monitoring (explicit list)
        # Note: Do NOT include 'data_type' - it's not needed for monitoring and causes schema mismatch
        monitoring_columns = (
            KEY_COLUMNS + TIMESTAMP_COLUMNS + FEATURE_COLUMNS + TARGET_COLUMNS
        )
        
        training_data = train_df[monitoring_columns].copy()
        
        print("Training data preparation completed:")
        print(f"  Records: {len(training_data)}")
        print(f"  Features: {len(FEATURE_COLUMNS)} input features")
        print(f"  Targets: {len(TARGET_COLUMNS)} quality parameters")
        print(f"  Time range: {training_data['timestamp'].min()} to {training_data['timestamp'].max()}")
        print()

        return training_data
        
    def show_data_statistics(self, df):
        """Display training data statistics"""
        print("="*60)
        print("TRAINING DATA STATISTICS")
        print("="*60)
        print(f"Total Records: {len(df)}")
        print()

        # Feature statistics using explicit FEATURE_COLUMNS
        print("Feature Statistics:")
        feature_stats = df[FEATURE_COLUMNS].describe()
        print(f"  Input Features: {len(FEATURE_COLUMNS)}")
        for col in FEATURE_COLUMNS[:5]:  # Show first 5 features
            mean_val = feature_stats.loc['mean', col]
            std_val = feature_stats.loc['std', col]
            print(f"    {col:30s}: mean={mean_val:.2f}, std={std_val:.2f}")
        print(f"    ... and {len(FEATURE_COLUMNS) - 5} more features")
        print()
        
        # Target statistics
        print("Target Statistics:")
        target_stats = df[TARGET_COLUMNS].describe()
        for col in TARGET_COLUMNS:
            mean_val = target_stats.loc['mean', col]
            std_val = target_stats.loc['std', col]
            print(f"    {col:30s}: mean={mean_val:.2f}, std={std_val:.2f}")
        print()
        
        print("="*60)
        print()
        
    def register_with_domino(self, training_data, dry_run=False):
        """Register training set with Domino Model Monitor"""
        if not DOMINO_AVAILABLE:
            print("❌ Domino training_sets package not available")
            print("   Install with: pip install dominodatalab")
            return False
            
        if dry_run:
            print("="*60)
            print("DRY RUN - TRAINING SET REGISTRATION")
            print("="*60)
            print("Would register training set with the following configuration:")
            print(f"  Name: {self.training_set_name}")
            print(f"  Records: {len(training_data)}")
            print(f"  Key columns: {KEY_COLUMNS}")
            print(f"  Target columns: {TARGET_COLUMNS}")
            print(f"  Timestamp columns: {TIMESTAMP_COLUMNS}")
            print(f"  Feature columns: {len(FEATURE_COLUMNS)} features")
            print(f"  Categorical columns: {CATEGORICAL_COLUMNS or 'None (all continuous)'}")
            print("  Monitoring metadata: configured for drift detection")
            print()
            print("Run without --dry-run to perform actual registration")
            return True
        
        print("="*60)
        print("DOMINO TRAINING SET REGISTRATION")
        print("="*60)
        print()
        
        # Define monitoring metadata for drift detection
        monitoring_meta = model.MonitoringMeta(
            timestamp_columns=TIMESTAMP_COLUMNS,
            categorical_columns=CATEGORICAL_COLUMNS,  # Empty for continuous features
        )
        
        # Additional metadata
        meta = {
            "dataset": "diesel_fuel_quality_training",
            "total_records": str(len(training_data)),
            "features": str(len(FEATURE_COLUMNS)),
            "targets": str(len(TARGET_COLUMNS)),
            "description": "Diesel fuel quality training data with 15 process features and 8 quality targets",
            "project": "Diesel-IQ",
            "model_type": "multi_output_regression",
            "astm_standard": "D975",
            "data_source": "synthetic_refinery_data"
        }
        
        print(f"📋 Registering Training Set: {self.training_set_name}")
        print(f"   Records: {len(training_data)}")
        print(f"   Features: {len(FEATURE_COLUMNS)} input parameters")
        print(f"   Targets: {len(TARGET_COLUMNS)} quality parameters")
        print()
        
        try:
            # Create training set version
            # Note: Do NOT pass exclude_columns - our DataFrame already contains only the columns we want
            # Passing exclude_columns tells Domino to expect those columns in the DataFrame and exclude them
            print("Creating training set version...")
            training_set_version = TrainingSetClient.create_training_set_version(
                training_set_name=self.training_set_name,
                df=training_data,
                key_columns=KEY_COLUMNS,
                target_columns=TARGET_COLUMNS,
                monitoring_meta=monitoring_meta,
                meta=meta
            )
            
            print("✅ Training set registered successfully!")
            print()
            print("Training Set Details:")
            print(f"   Name: {self.training_set_name}")
            
            # Try to get version number
            try:
                if hasattr(training_set_version, 'training_set_version_number'):
                    print(f"   Version: {training_set_version.training_set_version_number}")
                elif hasattr(training_set_version, 'version'):
                    print(f"   Version: {training_set_version.version}")
            except:
                pass
            
            print(f"   Records: {len(training_data)}")
            print(f"   Feature Schema: {len(FEATURE_COLUMNS)} input features")
            print(f"   Target Schema: {len(TARGET_COLUMNS)} quality parameters")
            print()
            
            # Show monitoring configuration
            print("Monitoring Configuration:")
            print(f"   Key columns: {KEY_COLUMNS}")
            print(f"   Timestamp columns: {TIMESTAMP_COLUMNS}")
            print(f"   Feature columns: {len(FEATURE_COLUMNS)} input features")
            print(f"   Target columns: {len(TARGET_COLUMNS)} prediction outputs")
            print(f"   Drift detection: Enabled for all {len(FEATURE_COLUMNS)} features")
            print()
            
            # Save training set info for reference
            training_set_info = {
                "name": self.training_set_name,
                "registration_time": datetime.now(timezone.utc).isoformat(),
                "records": len(training_data),
                "features": FEATURE_COLUMNS,
                "targets": TARGET_COLUMNS,
                "key_columns": KEY_COLUMNS,
                "timestamp_columns": TIMESTAMP_COLUMNS,
                "metadata": meta
            }
            
            info_path = self.output_dir / f"{self.training_set_name}_info.json"
            import json
            with open(info_path, 'w') as f:
                json.dump(training_set_info, f, indent=2)
            print(f"Training set info saved: {info_path}")
            print()
            
            print("="*60)
            print("NEXT STEPS")
            print("="*60)
            print("1. Verify training set in Domino UI:")
            print("   Navigate to: Data > Training Sets")
            print(f"   Look for: {self.training_set_name}")
            print()
            print("2. Configure Model Monitor:")
            print("   - Create new Model Monitor instance")
            print("   - Select this training set for drift detection")
            print("   - Deploy predict.py as Model API")
            print()
            print("3. Set up ground truth data source:")
            print("   - Run: python src/monitoring/register_ground_truth.py")
            print("   - Configure automatic ingestion")
            print()
            print("✅ Training set registration complete!")
            
            return True
            
        except Exception as e:
            print(f"❌ Training set registration failed: {e}")
            import traceback
            traceback.print_exc()
            return False


def main():
    parser = argparse.ArgumentParser(description="Register diesel fuel quality training set with Domino Model Monitor")
    parser.add_argument("--dry-run", action="store_true", help="Show registration details without actually registering")
    parser.add_argument("--custom-name", type=str, help="Custom training set name (default: auto-generated)")
    args = parser.parse_args()
    
    # Initialize manager
    manager = DieselTrainingSetManager(training_set_name=args.custom_name)
    
    try:
        # Load and prepare training data
        training_data = manager.load_and_prepare_training_data()
        
        # Show statistics
        manager.show_data_statistics(training_data)
        
        # Register with Domino
        success = manager.register_with_domino(training_data, dry_run=args.dry_run)
        
        if success:
            print("\n🎉 Training set registration completed successfully!")
            if not args.dry_run:
                print(f"Training set '{manager.training_set_name}' is ready for monitoring configuration.")
        else:
            print("\n❌ Training set registration failed")
            sys.exit(1)
            
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
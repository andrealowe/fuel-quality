#!/usr/bin/env python3
"""
Ground Truth Registration for Diesel Fuel Quality Model Monitor

Registers ground truth data source configuration with Domino Model Monitor
to enable model quality monitoring. Sets up automatic ingestion of laboratory
test results for comparing against predictions.

Usage:
    python src/monitoring/register_ground_truth.py
    python src/monitoring/register_ground_truth.py --dry-run
    python src/monitoring/register_ground_truth.py --model-id your-model-id
"""

import sys
import os
import json
import argparse
import requests
from pathlib import Path
from datetime import datetime, timezone
from typing import Dict, Any, Optional

# Add project root to path
sys.path.insert(0, '/mnt/code')
from scripts.data_config import get_data_paths

# Get paths
paths = get_data_paths('Diesel-IQ')

# Import config loader
try:
    monitoring_dir = paths['artifacts_path'] / 'monitoring'
    sys.path.insert(0, str(monitoring_dir))
    from config_loader import get_config
    CONFIG_AVAILABLE = True
except ImportError:
    CONFIG_AVAILABLE = False

# Import Domino Data Source client
try:
    from domino.data_sources import DataSourceClient
    DATASOURCE_AVAILABLE = True
except ImportError:
    DATASOURCE_AVAILABLE = False
    print("⚠️  Warning: domino.data_sources not available")


class GroundTruthRegistrationManager:
    """Manage ground truth data source registration for diesel fuel quality monitoring"""

    def __init__(self, model_id: str = None):
        if CONFIG_AVAILABLE:
            self.config = get_config()
            self.model_monitor_id = self.config.model_monitor_id
            self.ground_truth_source = self.config.ground_truth_source
            self.domino_base_url = self.config.domino_base_url
            self.domino_api_key = self.config.domino_api_key
        else:
            print("⚠️  Config not available - using defaults")
            self.model_monitor_id = model_id or "your-model-monitor-id-here"
            self.ground_truth_source = "model-monitor-storage"
            self.domino_base_url = "https://se-demo.domino.tech"
            self.domino_api_key = os.environ.get("DOMINO_USER_API_KEY", "")

        self.output_dir = paths['artifacts_path'] / 'monitoring'
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Ground truth tracker file (created by generate_predictions.py)
        self.tracker_file = paths['artifacts_path'] / 'monitoring' / 'ground_truth_tracker.json'

        # Quality parameters for diesel fuel
        self.quality_parameters = [
            "cetane_number", "sulfur_ppm", "viscosity_cst", "flash_point_c",
            "cloud_point_c", "aromatic_content", "density_gcc", "quality_score"
        ]

    def get_latest_ground_truth_from_tracker(self) -> Optional[Dict[str, Any]]:
        """
        Get the latest ground truth file info from the tracker.

        Returns:
            Dict with file info (path, datasource, record_count) or None
        """
        if not self.tracker_file.exists():
            print(f"⚠️  Tracker file not found: {self.tracker_file}")
            print("   Run generate_predictions.py --with-ground-truth first")
            return None

        try:
            with open(self.tracker_file, 'r') as f:
                tracker = json.load(f)

            files = tracker.get('files', [])
            if not files:
                print("⚠️  No ground truth files tracked yet")
                return None

            # Return the most recent file
            latest = files[-1]
            print(f"📄 Found tracked ground truth file:")
            print(f"   Path: {latest['path']}")
            print(f"   Records: {latest['record_count']}")
            print(f"   Uploaded: {latest['uploaded_at']}")
            return latest

        except (json.JSONDecodeError, KeyError) as e:
            print(f"❌ Error reading tracker file: {e}")
            return None

    def create_ground_truth_config(self, file_path: str = None, target_param: str = None) -> Dict[str, Any]:
        """
        Create ground truth configuration JSON for diesel fuel quality monitoring.

        The Model Monitor API expects exactly ONE ground truth variable per registration.
        For multi-output regression models, register the primary output (cetane_number).

        Args:
            file_path: Optional path to ground truth CSV file. If not provided,
                      checks tracker for the latest uploaded file.
            target_param: The target parameter to register ground truth for.
                         Defaults to 'cetane_number' as the primary metric.
        """
        # Generate timestamp for unique dataset name
        timestamp = datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')

        # Get file path from tracker if not provided
        if not file_path:
            tracker_info = self.get_latest_ground_truth_from_tracker()
            if tracker_info:
                file_path = tracker_info['path']
            else:
                # Fallback to default path
                file_path = f"ground_truth/{self.model_monitor_id}/ground_truth_{datetime.now().strftime('%Y-%m-%d')}.csv"
                print(f"⚠️  Using default file path: {file_path}")

        # Default to cetane_number as the primary metric for monitoring
        if not target_param:
            target_param = "cetane_number"

        # Extract filename for dataset name
        filename = Path(file_path).stem
        dataset_name = f"diesel_ground_truth_{self.model_monitor_id}_{filename}_{timestamp}"

        # Create configuration with exactly ONE ground truth variable
        # Model Monitor API requires exactly one ground truth variable per registration
        # valueType must be one of: categorical, numerical, string, datetime
        # The "name" must match the column name in the ground truth CSV file
        # Column name format: actual_{target_param} (e.g., actual_cetane_number)
        gt_column_name = f"actual_{target_param}"
        config = {
            "variables": [
                {
                    "name": gt_column_name,
                    "variableType": "ground_truth",
                    "valueType": "numerical",
                    "forPredictionOutput": target_param
                }
            ],
            "datasetDetails": {
                "name": dataset_name,
                "datasetType": "file",
                "datasetConfig": {
                    "path": file_path,
                    "fileFormat": "csv"
                },
                "datasourceName": self.ground_truth_source,
                "datasourceType": "s3"
            }
        }

        return config

    def create_data_source(self, dry_run: bool = False) -> bool:
        """Create Domino data source for ground truth storage"""
        if not DATASOURCE_AVAILABLE:
            print("⚠️  DataSourceClient not available - skipping data source creation")
            return False
        
        if dry_run:
            print("🔍 DRY RUN - Would create data source:")
            print(f"   Name: {self.ground_truth_source}")
            print(f"   Type: S3-compatible storage")
            print(f"   Purpose: Ground truth data for model quality monitoring")
            return True
        
        try:
            print("📂 Creating ground truth data source...")
            print(f"   Name: {self.ground_truth_source}")
            
            # Try to get existing data source first
            try:
                datasource = DataSourceClient().get_datasource(self.ground_truth_source)
                print(f"✅ Data source '{self.ground_truth_source}' already exists")
                return True
                
            except Exception:
                print(f"   Data source '{self.ground_truth_source}' not found - create manually in Domino UI")
                print(f"   Instructions:")
                print(f"   1. Navigate to Data > Data Sources in Domino")
                print(f"   2. Click 'Add Data Source'")
                print(f"   3. Choose S3-compatible storage")
                print(f"   4. Name: {self.ground_truth_source}")
                print(f"   5. Configure access credentials")
                print()
                return False
                
        except Exception as e:
            print(f"❌ Failed to create data source: {e}")
            return False

    def upload_sample_ground_truth(self, dry_run: bool = False) -> bool:
        """Upload sample ground truth data to demonstrate format"""
        if not DATASOURCE_AVAILABLE:
            print("⚠️  DataSourceClient not available - skipping sample upload")
            return False
        
        if dry_run:
            print("🔍 DRY RUN - Would upload sample ground truth file:")
            print("   Filename: sample_ground_truth.csv")
            print("   Format: event_id, timestamp, cetane_number, sulfur_ppm, ...")
            print("   Purpose: Demonstrate ground truth data format")
            return True

        try:
            # Create sample ground truth data
            # Column names must match prediction output names (no 'actual_' prefix)
            sample_data = [
                ["event_id", "timestamp"] + self.quality_parameters,
                [
                    "sample-event-001",
                    "2024-01-15T10:00:00Z",
                    "48.5", "12.3", "2.8", "65.2", "-3.1", "22.4", "0.835", "87.2"
                ],
                [
                    "sample-event-002", 
                    "2024-01-15T11:00:00Z",
                    "46.8", "15.7", "3.1", "68.1", "-1.8", "24.1", "0.841", "82.6"
                ]
            ]
            
            # Convert to CSV string
            csv_content = "\n".join([",".join(row) for row in sample_data])
            
            print("📤 Uploading sample ground truth data...")
            
            # Get data source and upload
            datasource = DataSourceClient().get_datasource(self.ground_truth_source)
            
            import io
            csv_bytes = io.BytesIO(csv_content.encode('utf-8'))
            datasource.upload_fileobj("sample_ground_truth.csv", csv_bytes)
            
            print("✅ Sample ground truth uploaded successfully")
            print("   File: sample_ground_truth.csv")
            print("   Records: 2 sample laboratory test results")
            print()
            return True
            
        except Exception as e:
            print(f"❌ Failed to upload sample ground truth: {e}")
            return False

    def register_ground_truth_config(self, config: Dict[str, Any], dry_run: bool = False) -> bool:
        """
        Register ground truth configuration with Domino Model Monitor API v2.

        Includes retry logic for common error scenarios:
        - Already registered: Returns success
        - Variable errors: Attempts retry without variables section
        """

        # Use the correct Model Monitor API v2 endpoint format
        api_url = f"{self.domino_base_url}/model-monitor/v2/api/model/{self.model_monitor_id}/register-dataset/ground_truth"

        if dry_run:
            print("🔍 DRY RUN - Would register ground truth configuration:")
            print(f"   Model Monitor ID: {self.model_monitor_id}")
            print(f"   Data Source: {self.ground_truth_source}")
            print(f"   API Endpoint: {api_url}")
            print(f"   Ground truth variable: {config['variables'][0]['name']}")
            print(f"   Maps to: {config['variables'][0]['forPredictionOutput']}")
            return True

        if not self.domino_api_key or self.domino_api_key == "missing-api-key":
            print("❌ DOMINO_USER_API_KEY not set - cannot register with API")
            print("   Set environment variable: export DOMINO_USER_API_KEY='your-api-key'")
            return False

        # Use X-Domino-Api-Key header
        headers = {
            'Content-Type': 'application/json',
            'X-Domino-Api-Key': self.domino_api_key
        }

        print("📋 Registering ground truth configuration...")
        print(f"   Model Monitor ID: {self.model_monitor_id}")
        print(f"   Data Source: {self.ground_truth_source}")
        print(f"   API Endpoint: {api_url}")
        print()
        print("📄 Payload being sent:")
        print(json.dumps(config, indent=2))
        print()

        # Define payload variations to try (in order of preference)
        payload_variations = [
            ("Full config with variables", config),
            ("DatasetDetails only (no variables)", {"datasetDetails": config["datasetDetails"]})
        ]

        last_error = None

        for attempt_num, (variation_name, payload) in enumerate(payload_variations, 1):
            if attempt_num > 1:
                print(f"🔄 Retry attempt {attempt_num}: Trying {variation_name}...")

            try:
                response = requests.put(
                    api_url,
                    json=payload,
                    headers=headers,
                    timeout=60
                )

                # Success responses
                if response.status_code in [200, 201, 202]:
                    print("✅ Ground truth configuration registered successfully!")
                    print(f"   Status: {response.status_code}")
                    print(f"   Schema: {variation_name}")
                    try:
                        result = response.json()
                        if 'id' in result:
                            print(f"   Registration ID: {result['id']}")
                    except:
                        pass
                    return True

                # Already registered - treat as success
                response_text = response.text.lower()
                if response.status_code == 409 or any(phrase in response_text for phrase in [
                    "already registered", "already exists", "already configured"
                ]):
                    print("ℹ️  Ground truth already registered/configured for this model")
                    print(f"   Status: {response.status_code}")
                    return True

                # Handle 400 errors with retry logic
                if response.status_code == 400:
                    error_text = response.text
                    error_lower = error_text.lower()

                    # Variable-specific errors - try next variation
                    if any(phrase in error_lower for phrase in [
                        "not allowed", "invalid variable", "variable", "already configured"
                    ]):
                        print(f"⚠️  Schema rejected: {error_text[:200]}")
                        last_error = error_text
                        if attempt_num < len(payload_variations):
                            print("   Will retry with different schema...")
                            continue
                        else:
                            print("   All schema variations failed")
                            return False

                    # Other 400 errors - don't retry
                    print(f"❌ Ground truth registration failed: HTTP 400")
                    print(f"   Error: {error_text[:500]}")
                    return False

                # Other error status codes
                print(f"❌ Ground truth registration failed: HTTP {response.status_code}")
                try:
                    error_detail = response.json()
                    print(f"   Error: {error_detail}")
                except:
                    print(f"   Error: {response.text[:500]}")
                return False

            except requests.exceptions.Timeout:
                print("⚠️  API request timed out (60s)")
                return False

            except requests.exceptions.ConnectionError as e:
                print(f"⚠️  Connection error: {e}")
                print(f"   Check network connectivity to {self.domino_base_url}")
                return False

            except requests.exceptions.RequestException as e:
                print(f"❌ API request failed: {e}")
                return False

            except Exception as e:
                print(f"❌ Ground truth registration failed: {e}")
                return False

        # If we get here, all attempts failed
        print("❌ All registration attempts failed")
        if last_error:
            print(f"   Last error: {last_error[:200]}")
        return False

    def save_config_file(self, config: Dict[str, Any]) -> Path:
        """Save ground truth configuration to file for manual upload"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        config_file = self.output_dir / f"ground_truth_config_{timestamp}.json"
        
        with open(config_file, 'w') as f:
            json.dump(config, f, indent=2)
        
        print(f"📄 Ground truth config saved: {config_file}")
        return config_file

    def display_manual_setup_instructions(self, config_file: Path) -> None:
        """Display instructions for manual ground truth setup"""
        print()
        print("="*70)
        print("MANUAL GROUND TRUTH SETUP INSTRUCTIONS")
        print("="*70)
        print("If automatic registration failed, use these steps:")
        print()
        print("1. Navigate to Domino Model Monitor:")
        print("   - Go to Model Monitor in Domino")
        print(f"   - Select your model (ID: {self.model_monitor_id})")
        print("   - Click 'Model Quality' tab")
        print()
        print("2. Register Ground Truth:")
        print("   - Click 'Register Ground Truth'")
        print("   - Choose 'Upload Ground Truth Config'")
        print(f"   - Upload file: {config_file}")
        print()
        print("3. Verify Data Source:")
        print(f"   - Ensure data source '{self.ground_truth_source}' is created")
        print("   - Configure access credentials")
        print("   - Test data source connectivity")
        print()
        print("4. Upload Ground Truth Data:")
        print("   - Format: CSV with event_id, timestamp, cetane_number columns")
        print("   - Upload frequency: Daily or as available")
        print("   - Match event_id to prediction event_ids")
        print()
        print("Ground Truth Data Format:")
        print("   Required columns:")
        print("   - event_id: Matches prediction event_id")
        print("   - timestamp: Laboratory test timestamp")
        print("   - cetane_number: Laboratory measured value (primary metric)")
        print()
        print("="*70)

    def run(self, dry_run: bool = False, target_param: str = "cetane_number") -> bool:
        """Execute ground truth registration process

        Args:
            dry_run: If True, show what would be done without actually registering
            target_param: The prediction output variable to map ground truth to
        """
        print("="*70)
        print("GROUND TRUTH REGISTRATION - DIESEL FUEL QUALITY")
        print("="*70)
        print(f"Model Monitor ID: {self.model_monitor_id}")
        print(f"Ground Truth Source: {self.ground_truth_source}")
        print(f"Target Parameter: {target_param}")
        print(f"Mode: {'DRY RUN' if dry_run else 'LIVE REGISTRATION'}")
        print()

        success = True

        # Step 1: Create ground truth configuration
        print("Step 1: Creating ground truth configuration...")
        # Model Monitor requires exactly 1 ground truth variable per registration
        config = self.create_ground_truth_config(target_param=target_param)
        print(f"✅ Configuration created for ground truth variable: {target_param}")
        print(f"   Maps to prediction output: {target_param}")
        print(f"   Dataset name: {config['datasetDetails']['name']}")
        print(f"   File path: {config['datasetDetails']['datasetConfig']['path']}")
        print()
        
        # Step 2: Save configuration file
        print("Step 2: Saving configuration file...")
        config_file = self.save_config_file(config)
        print()
        
        # Step 3: Create data source (if possible)
        print("Step 3: Setting up data source...")
        data_source_created = self.create_data_source(dry_run)
        if not data_source_created:
            success = False
        print()
        
        # Step 4: Upload sample ground truth
        if data_source_created:
            print("Step 4: Uploading sample ground truth...")
            sample_uploaded = self.upload_sample_ground_truth(dry_run)
            print()
        else:
            sample_uploaded = False
        
        # Step 5: Register configuration
        print("Step 5: Registering ground truth configuration...")
        config_registered = self.register_ground_truth_config(config, dry_run)
        if not config_registered:
            success = False
        print()
        
        # Results summary
        print("="*70)
        print("REGISTRATION SUMMARY")
        print("="*70)
        if success and not dry_run:
            print("✅ Ground truth registration completed successfully!")
            print()
            print("Next Steps:")
            print("1. Verify registration in Domino Model Monitor")
            print("2. Upload actual laboratory test results")
            print("3. Monitor model quality metrics")
            print("4. Set up alerts for quality degradation")
        elif dry_run:
            print("✅ Dry run completed - ready for live registration")
            print()
            print("To perform live registration:")
            print("python src/monitoring/register_ground_truth.py")
        else:
            print("⚠️  Automatic registration incomplete")
            self.display_manual_setup_instructions(config_file)
        
        print()
        print("Ground Truth Data Format Reference:")
        print("CSV columns: event_id, timestamp, cetane_number")
        print("Upload frequency: Daily or as laboratory results become available")
        print("Match event_id values to prediction event_ids for quality monitoring")
        print()
        
        return success


def main():
    parser = argparse.ArgumentParser(description="Register ground truth data source for diesel fuel quality monitoring")
    parser.add_argument("--dry-run", action="store_true", help="Show registration details without actually registering")
    parser.add_argument("--model-id", type=str, help="Override model monitor ID from config")
    parser.add_argument("--target", type=str, default="cetane_number",
                        help="Target prediction variable name to map ground truth to (default: cetane_number)")
    parser.add_argument("--list-targets", action="store_true",
                        help="List available target prediction variables and exit")
    args = parser.parse_args()

    # List available targets if requested
    if args.list_targets:
        print("Available target prediction variables:")
        targets = [
            "cetane_number", "sulfur_ppm", "viscosity_cst", "flash_point_c",
            "density_gcc", "cloud_point_c", "aromatic_content", "quality_score",
            "pour_point_c"
        ]
        for t in targets:
            print(f"  - {t}")
        print()
        print("Usage: python src/monitoring/register_ground_truth.py --target <name>")
        return

    try:
        # Initialize manager
        manager = GroundTruthRegistrationManager(model_id=args.model_id)

        # Run registration with specified target
        success = manager.run(dry_run=args.dry_run, target_param=args.target)
        
        if success:
            print("🎉 Ground truth registration process completed!")
        else:
            print("❌ Ground truth registration process had issues")
            print("Check manual setup instructions above")
            sys.exit(1)
            
    except KeyboardInterrupt:
        print("\n\nGround truth registration cancelled by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
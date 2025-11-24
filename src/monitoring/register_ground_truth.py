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
        
        # Quality parameters for diesel fuel
        self.quality_parameters = [
            "cetane_number", "sulfur_ppm", "viscosity_cst", "flash_point_c",
            "cloud_point_c", "aromatic_content", "density_gcc", "quality_score"
        ]

    def create_ground_truth_config(self) -> Dict[str, Any]:
        """Create ground truth configuration JSON for diesel fuel quality monitoring"""
        
        # Define ground truth variables for each quality parameter
        variables = []
        
        # Add event_id as row identifier
        variables.append({
            "name": "event_id",
            "variableType": "row_identifier",
            "valueType": "string"
        })
        
        # Add timestamp for time-based monitoring
        variables.append({
            "name": "timestamp",
            "variableType": "timestamp",
            "valueType": "string"
        })
        
        # Add ground truth for each quality parameter
        for param in self.quality_parameters:
            variables.append({
                "name": f"actual_{param}",
                "variableType": "ground_truth",
                "valueType": "continuous",
                "forPredictionOutput": param
            })
        
        # Create complete configuration
        config = {
            "variables": variables,
            "datasetDetails": {
                "name": "diesel_fuel_quality_ground_truth.csv",
                "datasetType": "file",
                "datasetConfig": {
                    "path": "diesel_fuel_quality_ground_truth.csv",
                    "fileFormat": "csv"
                },
                "datasourceName": self.ground_truth_source,
                "datasourceType": "s3"
            },
            "modelMetadata": {
                "description": "Laboratory test results for diesel fuel quality parameters",
                "qualityParameters": self.quality_parameters,
                "astmStandard": "D975",
                "dataSource": "laboratory_testing",
                "uploadFrequency": "daily"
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
            print("   Format: event_id, timestamp, actual_cetane_number, actual_sulfur_ppm, ...")
            print("   Purpose: Demonstrate ground truth data format")
            return True
        
        try:
            # Create sample ground truth data
            sample_data = [
                ["event_id", "timestamp"] + [f"actual_{param}" for param in self.quality_parameters],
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
        """Register ground truth configuration with Domino Model Monitor"""
        
        if dry_run:
            print("🔍 DRY RUN - Would register ground truth configuration:")
            print(f"   Model Monitor ID: {self.model_monitor_id}")
            print(f"   Data Source: {self.ground_truth_source}")
            print(f"   Quality Parameters: {len(self.quality_parameters)} parameters")
            print(f"   API Endpoint: {self.domino_base_url}/api/v0/models/{self.model_monitor_id}/register_ground_truth")
            return True
        
        if not self.domino_api_key or self.domino_api_key == "missing-api-key":
            print("❌ DOMINO_USER_API_KEY not set - cannot register with API")
            print("   Set environment variable: export DOMINO_USER_API_KEY='your-api-key'")
            return False
        
        try:
            print("📋 Registering ground truth configuration...")
            print(f"   Model Monitor ID: {self.model_monitor_id}")
            print(f"   Data Source: {self.ground_truth_source}")
            
            # Prepare API request
            api_url = f"{self.domino_base_url}/api/v0/models/{self.model_monitor_id}/register_ground_truth"
            
            headers = {
                'Content-Type': 'application/json',
                'Authorization': f'Bearer {self.domino_api_key}'
            }
            
            # Make API request
            response = requests.post(
                api_url,
                json=config,
                headers=headers,
                timeout=60
            )
            
            if response.status_code == 200 or response.status_code == 201:
                print("✅ Ground truth configuration registered successfully!")
                print(f"   Response: {response.status_code}")
                
                # Try to get response details
                try:
                    result = response.json()
                    if 'id' in result:
                        print(f"   Registration ID: {result['id']}")
                except:
                    pass
                
                return True
                
            else:
                print(f"❌ Ground truth registration failed: HTTP {response.status_code}")
                try:
                    error_detail = response.json()
                    print(f"   Error: {error_detail}")
                except:
                    print(f"   Error: {response.text}")
                return False
                
        except requests.exceptions.RequestException as e:
            print(f"❌ API request failed: {e}")
            return False
        except Exception as e:
            print(f"❌ Ground truth registration failed: {e}")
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
        print("   - Format: CSV with event_id, timestamp, actual_* columns")
        print("   - Upload frequency: Daily or as available")
        print("   - Match event_id to prediction event_ids")
        print()
        print("Ground Truth Data Format:")
        print("   Required columns:")
        print("   - event_id: Matches prediction event_id")
        print("   - timestamp: Laboratory test timestamp")
        for param in self.quality_parameters:
            print(f"   - actual_{param}: Laboratory measured value")
        print()
        print("="*70)

    def run(self, dry_run: bool = False) -> bool:
        """Execute ground truth registration process"""
        print("="*70)
        print("GROUND TRUTH REGISTRATION - DIESEL FUEL QUALITY")
        print("="*70)
        print(f"Model Monitor ID: {self.model_monitor_id}")
        print(f"Ground Truth Source: {self.ground_truth_source}")
        print(f"Quality Parameters: {len(self.quality_parameters)} parameters")
        print(f"Mode: {'DRY RUN' if dry_run else 'LIVE REGISTRATION'}")
        print()
        
        success = True
        
        # Step 1: Create ground truth configuration
        print("Step 1: Creating ground truth configuration...")
        config = self.create_ground_truth_config()
        print(f"✅ Configuration created with {len(config['variables'])} variables")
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
        print("CSV columns: event_id, timestamp, actual_cetane_number, actual_sulfur_ppm, ...")
        print("Upload frequency: Daily or as laboratory results become available")
        print("Match event_id values to prediction event_ids for quality monitoring")
        print()
        
        return success


def main():
    parser = argparse.ArgumentParser(description="Register ground truth data source for diesel fuel quality monitoring")
    parser.add_argument("--dry-run", action="store_true", help="Show registration details without actually registering")
    parser.add_argument("--model-id", type=str, help="Override model monitor ID from config")
    args = parser.parse_args()
    
    try:
        # Initialize manager
        manager = GroundTruthRegistrationManager(model_id=args.model_id)
        
        # Run registration
        success = manager.run(dry_run=args.dry_run)
        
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
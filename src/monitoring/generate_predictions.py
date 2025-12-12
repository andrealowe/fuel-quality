#!/usr/bin/env python3
"""
Test Data Generation, Prediction Calling, and Ground Truth Generation for Monitoring

Generates realistic test data variations, calls the Model API to create
predictions, and generates corresponding ground truth files for model quality monitoring.

By default, ground truth is generated and uploaded along with predictions.

Usage:
    python src/monitoring/generate_predictions.py
    python src/monitoring/generate_predictions.py --count 100
    python src/monitoring/generate_predictions.py --drift-factor 0.1
    python src/monitoring/generate_predictions.py --dry-run
    python src/monitoring/generate_predictions.py --no-ground-truth
    python src/monitoring/generate_predictions.py --ground-truth-only
"""

import sys
import os
import json
import requests
import time
import random
import argparse
from pathlib import Path
from datetime import datetime, timezone, timedelta
from typing import Dict, List, Any
import pandas as pd
import numpy as np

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

# Import Domino Data Source client for ground truth upload
try:
    from domino.data_sources import DataSourceClient
    DATASOURCE_AVAILABLE = True
except ImportError:
    DATASOURCE_AVAILABLE = False
    print("⚠️  Warning: domino.data_sources not available. Ground truth upload disabled.")


class DieselPredictionGenerator:
    """Generate test predictions for diesel fuel quality monitoring"""
    
    def __init__(self, config_file: str = None):
        if CONFIG_AVAILABLE:
            self.config = get_config()
            self.api_url = self.config.model_api_url
            self.api_token = self.config.model_api_token
            self.daily_count = self.config.daily_predictions
            self.model_monitor_id = self.config.model_monitor_id
            self.ground_truth_datasource = self.config.ground_truth_source
        else:
            print("⚠️  Config not available - using defaults")
            self.api_url = "http://localhost:8000/predict"
            self.api_token = "test-token"
            self.daily_count = 50
            self.model_monitor_id = "unknown"
            self.ground_truth_datasource = "model-monitor-storage"

        self.output_dir = paths['artifacts_path'] / 'monitoring' / 'predictions'
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Ground truth tracker file
        self.tracker_file = paths['artifacts_path'] / 'monitoring' / 'ground_truth_tracker.json'

        # Load base data for realistic variations
        self.base_data_path = paths['processed_data_path'] / 'diesel_quality_dataset.csv'
        self.base_data = None
        
    def load_base_data(self):
        """Load base dataset for generating realistic variations"""
        if not self.base_data_path.exists():
            raise FileNotFoundError(f"Base dataset not found: {self.base_data_path}")
        
        # Load dataset and select only the input feature columns
        df = pd.read_csv(self.base_data_path)
        
        # Select only the 15 input parameters that match the endpoint function
        required_columns = [
            'crude_api_gravity', 'crude_sulfur_ppm', 'crude_nitrogen_ppm', 'crude_tan',
            'distillation_temp_top', 'distillation_temp_middle', 'distillation_temp_bottom',
            'distillation_pressure', 'feed_rate_bpd', 'reflux_ratio',
            'hydrotreat_temp', 'hydrotreat_pressure', 'hydrogen_ratio',
            'lhsv', 'catalyst_age_days'
        ]
        
        # Verify all required columns exist
        missing_columns = [col for col in required_columns if col not in df.columns]
        if missing_columns:
            raise ValueError(f"Missing required columns in dataset: {missing_columns}")
        
        self.base_data = df[required_columns].copy()
        print(f"✅ Base data loaded: {len(self.base_data)} samples with {len(required_columns)} input parameters")
        
    def generate_realistic_variation(self, base_sample: Dict, drift_factor: float = 0.0) -> Dict:
        """Generate realistic variation of base sample with optional drift"""
        
        # Define realistic ranges for each parameter (matching endpoint function parameters)
        param_ranges = {
            "crude_api_gravity": (25, 45, 0.5),  # (min, max, std)
            "crude_sulfur_ppm": (100, 8000, 200),
            "crude_nitrogen_ppm": (50, 2000, 100),
            "crude_tan": (0.1, 3.0, 0.1),
            "distillation_temp_top": (80, 120, 2),
            "distillation_temp_middle": (220, 280, 5),
            "distillation_temp_bottom": (350, 420, 10),
            "distillation_pressure": (1.0, 3.0, 0.1),
            "feed_rate_bpd": (50000, 150000, 5000),
            "reflux_ratio": (0.5, 2.0, 0.1),
            "hydrotreat_temp": (300, 380, 5),
            "hydrotreat_pressure": (35, 55, 2),
            "hydrogen_ratio": (80, 150, 5),
            "lhsv": (1.0, 3.0, 0.1),
            "catalyst_age_days": (1, 365, 30)
        }
        
        variation = {}
        
        for param, (min_val, max_val, std) in param_ranges.items():
            base_val = base_sample.get(param, (min_val + max_val) / 2)
            
            # Add normal variation
            noise = np.random.normal(0, std * 0.3)
            
            # Add drift if specified
            if drift_factor > 0:
                # Drift tends to push values toward extremes
                drift_direction = 1 if np.random.random() > 0.5 else -1
                drift_amount = drift_factor * (max_val - min_val) * 0.1 * drift_direction
                noise += drift_amount
                
            new_val = base_val + noise
            
            # Ensure within bounds
            new_val = max(min_val, min(max_val, new_val))
            variation[param] = round(new_val, 2)
            
        return variation
    
    def call_prediction_api(self, input_data: Dict) -> Dict:
        """Call the model API for prediction with multiple format attempts"""
        
        # List of request formats to try
        request_formats = [
            # Format 1: Direct JSON body
            {
                'name': 'Direct JSON',
                'method': 'json_body',
                'data': input_data
            },
            # Format 2: Query parameters (common for individual parameter functions)
            {
                'name': 'Query Parameters', 
                'method': 'query_params',
                'data': input_data
            },
            # Format 3: Wrapped JSON with "data" key
            {
                'name': 'Wrapped JSON',
                'method': 'json_body', 
                'data': {"data": input_data}
            },
            # Format 4: Array format with ordered values
            {
                'name': 'Array Format',
                'method': 'json_body',
                'data': {"data": [list(input_data.values())]}
            }
        ]
        
        headers = {'Content-Type': 'application/json'}
        auth = (self.api_token, self.api_token) if self.api_token != "test-token" else None
        
        last_error = None
        
        for fmt in request_formats:
            try:
                if fmt['method'] == 'json_body':
                    response = requests.post(
                        self.api_url,
                        json=fmt['data'],
                        headers=headers,
                        auth=auth,
                        timeout=30
                    )
                elif fmt['method'] == 'query_params':
                    response = requests.post(
                        self.api_url,
                        params=fmt['data'],
                        auth=auth,
                        timeout=30
                    )
                
                # If successful (200), return the result
                if response.status_code == 200:
                    result = response.json()
                    return {
                        'success': True,
                        'prediction': result,
                        'response_time': response.elapsed.total_seconds(),
                        'format_used': fmt['name']
                    }
                
                # Store the error for potential debugging
                last_error = f"{fmt['name']}: HTTP {response.status_code} - {response.text[:100]}"
                
            except requests.exceptions.Timeout:
                last_error = f"{fmt['name']}: Request timeout"
            except requests.exceptions.ConnectionError:
                last_error = f"{fmt['name']}: Connection error"
            except Exception as e:
                last_error = f"{fmt['name']}: {str(e)[:100]}"
        
        # If all formats failed, return the last error
        return {
            'success': False, 
            'error': f'All request formats failed. Last error: {last_error}'
        }
    
    def generate_predictions(self, count: int, drift_factor: float = 0.0, dry_run: bool = False, return_predictions: bool = False):
        """Generate multiple predictions with realistic data"""
        print("="*60)
        print("DIESEL FUEL QUALITY - PREDICTION GENERATION")
        print("="*60)
        print(f"Target predictions: {count}")
        print(f"Drift factor: {drift_factor}")
        print(f"API endpoint: {self.api_url}")
        print(f"Mode: {'DRY RUN' if dry_run else 'LIVE'}")
        print()
        
        if dry_run:
            print("🔍 DRY RUN MODE - No actual API calls will be made")
            print()
        
        # Load base data if not loaded
        if self.base_data is None:
            self.load_base_data()
        
        # Generate predictions
        predictions = []
        successful_predictions = 0
        failed_predictions = 0
        
        print("Generating predictions...")
        start_time = datetime.now()
        
        for i in range(count):
            # Select random base sample
            base_sample = self.base_data.sample(1).iloc[0].to_dict()
            
            # Generate variation
            test_input = self.generate_realistic_variation(base_sample, drift_factor)
            
            if dry_run:
                # Simulate successful prediction for dry run
                prediction_result = {
                    'success': True,
                    'prediction': {
                        'predictions': {
                            'cetane_number': round(random.uniform(40, 65), 1),
                            'sulfur_ppm': round(random.uniform(5, 500), 1),
                            'viscosity_cst': round(random.uniform(1.9, 4.1), 2),
                            'flash_point_c': round(random.uniform(52, 75), 1),
                            'cloud_point_c': round(random.uniform(-15, 10), 1),
                            'aromatic_content': round(random.uniform(10, 35), 1),
                            'density_gcc': round(random.uniform(0.82, 0.88), 3),
                            'quality_score': round(random.uniform(60, 95), 1)
                        },
                        'confidence': round(random.uniform(0.7, 0.95), 2),
                        'compliance_status': {
                            'overall_pass': random.choice([True, True, True, False])  # 75% pass rate
                        },
                        'metadata': {
                            'prediction_time': datetime.now(timezone.utc).isoformat(),
                            'event_id': f'dry-run-{i+1:04d}'
                        }
                    },
                    'response_time': round(random.uniform(0.1, 0.5), 3)
                }
            else:
                # Make actual API call
                prediction_result = self.call_prediction_api(test_input)
            
            # Track results
            if prediction_result['success']:
                successful_predictions += 1
                
                # Debug: Show first successful prediction structure
                if successful_predictions == 1 and not dry_run:
                    print(f"\n🔍 First successful API response structure:")
                    print(f"   Format used: {prediction_result.get('format_used', 'unknown')}")
                    
                    api_response = prediction_result.get('prediction', {})
                    if isinstance(api_response, dict):
                        print(f"   Top-level keys: {list(api_response.keys())}")
                        if 'result' in api_response and isinstance(api_response['result'], dict):
                            print(f"   Result keys: {list(api_response['result'].keys())}")
                    print(f"   Sample response: {str(api_response)[:150]}...")
                    print()
                
                # Store prediction info
                prediction_record = {
                    'sequence': i + 1,
                    'timestamp': datetime.now(timezone.utc).isoformat(),
                    'input_data': test_input,
                    'prediction_result': prediction_result['prediction'],
                    'response_time': prediction_result['response_time'],
                    'drift_factor': drift_factor,
                    'format_used': prediction_result.get('format_used', 'unknown')
                }
                
                predictions.append(prediction_record)
                
                # Show progress
                if (i + 1) % 10 == 0 or (i + 1) == count:
                    elapsed = datetime.now() - start_time
                    rate = (i + 1) / elapsed.total_seconds()
                    print(f"  {i + 1:3d}/{count} predictions generated ({rate:.1f}/sec)")
                
                # Small delay to avoid overwhelming the API
                if not dry_run:
                    time.sleep(random.uniform(0.1, 0.3))
                    
            else:
                failed_predictions += 1
                print(f"  ⚠️  Prediction {i + 1} failed: {prediction_result.get('error', 'Unknown error')}")
        
        # Summary
        print()
        print("="*60)
        print("PREDICTION GENERATION SUMMARY")
        print("="*60)
        print(f"Total requested: {count}")
        print(f"Successful: {successful_predictions}")
        print(f"Failed: {failed_predictions}")
        
        if successful_predictions > 0:
            avg_response_time = np.mean([p['response_time'] for p in predictions])
            print(f"Average response time: {avg_response_time:.3f}s")
            
            # Save predictions to file
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_file = self.output_dir / f"predictions_{timestamp}.json"
            
            with open(output_file, 'w') as f:
                json.dump({
                    'metadata': {
                        'generation_time': datetime.now(timezone.utc).isoformat(),
                        'count': successful_predictions,
                        'drift_factor': drift_factor,
                        'api_endpoint': self.api_url,
                        'dry_run': dry_run
                    },
                    'predictions': predictions
                }, f, indent=2)
            
            print(f"Predictions saved: {output_file}")
            
            # Show sample predictions
            if len(predictions) > 0:
                print()
                print("Sample Predictions:")
                try:
                    prediction_result = predictions[0]['prediction_result']
                    
                    # Handle different response structures
                    if isinstance(prediction_result, dict):
                        if 'result' in prediction_result and 'predictions' in prediction_result['result']:
                            # Domino API structure: {'result': {'predictions': {'cetane_number': 47.27, ...}}}
                            sample = prediction_result['result']['predictions']
                        elif 'predictions' in prediction_result:
                            # Direct predictions: {'predictions': {'cetane_number': 47.27, ...}}
                            sample = prediction_result['predictions']
                        elif 'prediction' in prediction_result:
                            # Alternative structure: {'prediction': {'cetane_number': 47.27, ...}}
                            sample = prediction_result['prediction']
                        else:
                            # Direct structure: {'cetane_number': 47.27, ...}
                            sample = prediction_result
                        
                        # Show sample values
                        if isinstance(sample, dict) and len(sample) > 0:
                            for param, value in list(sample.items())[:4]:
                                print(f"  {param}: {value}")
                            if len(sample) > 4:
                                print(f"  ... and {len(sample) - 4} more parameters")
                        else:
                            print(f"  Raw prediction result: {str(prediction_result)[:100]}...")
                    else:
                        print(f"  Raw prediction result: {str(prediction_result)[:100]}...")
                        
                except Exception as e:
                    print(f"  ❌ Error parsing sample predictions: {e}")
                    print(f"  Raw prediction structure: {str(predictions[0])[:200]}...")
        
        print()
        
        if not dry_run and successful_predictions > 0:
            print("🎉 Predictions generated successfully!")
            print()
            print("Next steps:")
            print("- Check Model Monitor dashboard for data drift detection")
            print("- Run ground truth registration to enable quality monitoring")
            print("- Set up alerts for drift detection and quality degradation")
        elif dry_run:
            print("✅ Dry run completed - ready for live prediction generation")
        else:
            print("❌ No successful predictions generated")
            print("Check API endpoint and authentication")
        
        return predictions if return_predictions else successful_predictions

    def _get_model_monitor_event_ids(self) -> pd.DataFrame:
        """
        Fetch event_ids from Model Monitor's prediction parquet files.

        The Model Monitor generates its own event_ids (UUID format) that are
        different from the API's request_id. Ground truth must use these IDs.

        Returns:
            DataFrame with columns: event_id, __domino_timestamp, cetane_number
        """
        try:
            from pathlib import Path

            # Get model version from config
            model_version_id = None
            if hasattr(self, 'config') and self.config:
                # The model_version is in the prediction parquet files
                # We need to find the latest model version directory
                pass

            # Search for prediction parquet files
            base_path = Path("/mnt/data/prediction_data")
            if not base_path.exists():
                print("   ⚠️  No prediction_data directory found")
                return pd.DataFrame()

            # Find all model version directories and get the most recent one
            model_dirs = [d for d in base_path.iterdir() if d.is_dir()]
            if not model_dirs:
                print("   ⚠️  No model version directories found")
                return pd.DataFrame()

            # Get the most recently modified model directory
            latest_model_dir = max(model_dirs, key=lambda d: d.stat().st_mtime)
            print(f"   📂 Using model version: {latest_model_dir.name}")

            # Find all parquet files for today
            today_str = datetime.now(timezone.utc).strftime('%Y-%m-%d')
            parquet_files = list(latest_model_dir.rglob(f"**/*{today_str}*/**/*.parquet"))

            if not parquet_files:
                # Try getting the most recent parquet files
                parquet_files = list(latest_model_dir.rglob("*.parquet"))
                parquet_files.sort(key=lambda f: f.stat().st_mtime, reverse=True)
                parquet_files = parquet_files[:5]  # Get most recent 5

            if not parquet_files:
                print("   ⚠️  No parquet files found")
                return pd.DataFrame()

            print(f"   📄 Found {len(parquet_files)} parquet file(s)")

            # Load and concatenate
            dfs = []
            for f in parquet_files:
                df = pd.read_parquet(f)
                dfs.append(df[['event_id', '__domino_timestamp', 'cetane_number']])

            combined = pd.concat(dfs, ignore_index=True)
            combined['__domino_timestamp'] = pd.to_datetime(combined['__domino_timestamp'])
            combined = combined.sort_values('__domino_timestamp').reset_index(drop=True)

            print(f"   ✅ Loaded {len(combined)} prediction records with Model Monitor event_ids")
            return combined

        except Exception as e:
            print(f"   ⚠️  Error loading Model Monitor event_ids: {e}")
            return pd.DataFrame()

    def generate_ground_truth(self, predictions: List[Dict], noise_factor: float = 0.05) -> pd.DataFrame:
        """
        Generate ground truth data from predictions with realistic noise.

        Creates simulated "actual" lab results that correspond to predictions.
        The ground truth values are based on predictions with added noise to
        simulate real-world measurement variations.

        IMPORTANT: Uses event_ids from Model Monitor's parquet files (UUID format),
        NOT the request_id from the API response. This ensures ground truth can
        be matched to predictions in the Model Monitor.

        Args:
            predictions: List of prediction records from generate_predictions()
            noise_factor: Amount of noise to add (0.05 = 5% variation)

        Returns:
            DataFrame with columns: event_id, timestamp, actual_cetane_number
        """
        ground_truth_records = []

        # First, try to get the correct event_ids from Model Monitor parquet files
        print("\n📋 Fetching Model Monitor event_ids...")
        monitor_predictions = self._get_model_monitor_event_ids()
        use_monitor_ids = not monitor_predictions.empty

        if use_monitor_ids:
            print(f"   Using Model Monitor event_ids (UUID format)")
        else:
            print(f"   ⚠️  Falling back to API request_ids (may not match)")

        for i, pred in enumerate(predictions):
            pred_result = pred.get('prediction_result', {})

            # Get event_id from Model Monitor parquet files if available
            event_id = None
            if use_monitor_ids and i < len(monitor_predictions):
                event_id = monitor_predictions.iloc[i]['event_id']

            # Fallback to API request_id or generate one
            if not event_id:
                if isinstance(pred_result, dict):
                    event_id = pred_result.get('request_id')
                    if not event_id and 'result' in pred_result:
                        result = pred_result['result']
                        if isinstance(result, dict):
                            event_id = result.get('event_id') or result.get('request_id')
                    if not event_id:
                        event_id = pred_result.get('event_id')

                # Generate fallback ID
                if not event_id:
                    sequence = pred.get('sequence', 0)
                    timestamp = pred.get('timestamp', datetime.now(timezone.utc).isoformat())
                    event_id = f"pred_{timestamp.replace(':', '').replace('-', '').replace('.', '')[:20]}_{sequence:04d}"

            # Extract predicted cetane_number
            cetane_pred = None
            if isinstance(pred_result, dict):
                if 'result' in pred_result and isinstance(pred_result['result'], dict):
                    predictions_dict = pred_result['result'].get('predictions', {})
                    if isinstance(predictions_dict, dict):
                        cetane_pred = predictions_dict.get('cetane_number')
                elif 'predictions' in pred_result:
                    predictions_dict = pred_result['predictions']
                    if isinstance(predictions_dict, dict):
                        cetane_pred = predictions_dict.get('cetane_number')
                elif 'cetane_number' in pred_result:
                    cetane_pred = pred_result['cetane_number']

            if cetane_pred is None:
                continue

            # Generate ground truth with realistic noise
            # Simulate lab measurement with small variation from prediction
            noise = np.random.normal(0, abs(cetane_pred) * noise_factor)
            actual_cetane = round(cetane_pred + noise, 2)

            # Ensure within realistic bounds (40-70 for cetane number)
            actual_cetane = max(40.0, min(70.0, actual_cetane))

            ground_truth_records.append({
                'event_id': event_id,
                'timestamp': pred.get('timestamp', datetime.now(timezone.utc).isoformat()),
                'actual_cetane_number': actual_cetane
            })

        return pd.DataFrame(ground_truth_records)

    def upload_ground_truth_to_datasource(self, df: pd.DataFrame, filename: str = None) -> str:
        """
        Upload ground truth CSV to Domino data source.

        Args:
            df: DataFrame with ground truth data
            filename: Optional filename (auto-generated if not provided)

        Returns:
            Path of uploaded file in data source
        """
        if not DATASOURCE_AVAILABLE:
            print("❌ Domino Data Source client not available")
            return None

        if df.empty:
            print("❌ No ground truth data to upload")
            return None

        # Generate filename if not provided
        if not filename:
            timestamp = datetime.now().strftime("%Y-%m-%d")
            filename = f"ground_truth_{timestamp}.csv"

        # Build path in data source: ground_truth/{model_id}/{filename}
        file_path = f"ground_truth/{self.model_monitor_id}/{filename}"

        try:
            # Convert DataFrame to CSV bytes
            csv_buffer = df.to_csv(index=False)

            # Get data source client
            client = DataSourceClient()
            datasource = client.get_datasource(self.ground_truth_datasource)

            # Upload file
            datasource.put(file_path, csv_buffer.encode('utf-8'))

            print(f"✅ Ground truth uploaded: {file_path}")
            print(f"   Data source: {self.ground_truth_datasource}")
            print(f"   Records: {len(df)}")

            return file_path

        except Exception as e:
            print(f"❌ Failed to upload ground truth: {e}")
            return None

    def update_tracker(self, file_path: str, record_count: int):
        """
        Update the ground truth tracker file.

        If a file with the same path already exists in the tracker, it will be
        updated with the new record count and timestamp. Otherwise, a new entry
        is added.

        Args:
            file_path: Path of the uploaded file in data source
            record_count: Number of records in the file
        """
        # Load existing tracker or create new
        tracker = {'files': [], 'model_monitor_id': self.model_monitor_id}
        if self.tracker_file.exists():
            try:
                with open(self.tracker_file, 'r') as f:
                    tracker = json.load(f)
            except json.JSONDecodeError:
                pass

        # Check if file already exists in tracker (update vs append)
        existing_index = None
        for i, f in enumerate(tracker.get('files', [])):
            if f.get('path') == file_path:
                existing_index = i
                break

        new_entry = {
            'path': file_path,
            'uploaded_at': datetime.now(timezone.utc).isoformat(),
            'record_count': record_count,
            'datasource': self.ground_truth_datasource
        }

        if existing_index is not None:
            # Update existing entry
            tracker['files'][existing_index] = new_entry
            print(f"📝 Updated existing tracker entry for: {file_path}")
        else:
            # Add new file entry
            tracker['files'].append(new_entry)
            print(f"➕ Added new tracker entry for: {file_path}")

        # Update model monitor ID
        tracker['model_monitor_id'] = self.model_monitor_id
        tracker['last_updated'] = datetime.now(timezone.utc).isoformat()

        # Save tracker
        with open(self.tracker_file, 'w') as f:
            json.dump(tracker, f, indent=2)

        print(f"✅ Tracker saved: {self.tracker_file}")

    def get_latest_ground_truth_file(self) -> dict:
        """
        Get the latest ground truth file from the tracker.

        Returns:
            Dict with file info or None if no files tracked
        """
        if not self.tracker_file.exists():
            return None

        try:
            with open(self.tracker_file, 'r') as f:
                tracker = json.load(f)

            files = tracker.get('files', [])
            if not files:
                return None

            # Return the most recent file
            return files[-1]

        except (json.JSONDecodeError, KeyError):
            return None

    def generate_and_upload_ground_truth(self, predictions: List[Dict],
                                          noise_factor: float = 0.05,
                                          dry_run: bool = False) -> bool:
        """
        Generate ground truth from predictions and upload to data source.

        Args:
            predictions: List of prediction records
            noise_factor: Noise to add to predictions for realistic ground truth
            dry_run: If True, generate but don't upload

        Returns:
            True if successful
        """
        print()
        print("="*60)
        print("GROUND TRUTH GENERATION")
        print("="*60)
        print(f"Predictions to process: {len(predictions)}")
        print(f"Noise factor: {noise_factor}")
        print(f"Model Monitor ID: {self.model_monitor_id}")
        print(f"Data Source: {self.ground_truth_datasource}")
        print(f"Mode: {'DRY RUN' if dry_run else 'LIVE'}")
        print()

        # Generate ground truth DataFrame
        gt_df = self.generate_ground_truth(predictions, noise_factor)

        if gt_df.empty:
            print("❌ No ground truth records generated")
            print("   Check that predictions have event_id and cetane_number")
            return False

        print(f"✅ Generated {len(gt_df)} ground truth records")
        print()
        print("Sample ground truth data:")
        print(gt_df.head(3).to_string(index=False))
        print()

        # Save locally
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        local_file = self.output_dir / f"ground_truth_{timestamp}.csv"
        gt_df.to_csv(local_file, index=False)
        print(f"✅ Saved locally: {local_file}")

        if dry_run:
            print()
            print("🔍 DRY RUN - Skipping upload to data source")
            return True

        # Upload to data source
        filename = f"ground_truth_{datetime.now().strftime('%Y-%m-%d')}.csv"
        file_path = self.upload_ground_truth_to_datasource(gt_df, filename)

        if file_path:
            # Update tracker
            self.update_tracker(file_path, len(gt_df))
            print()
            print("🎉 Ground truth generation and upload complete!")
            return True

        return False


def main():
    parser = argparse.ArgumentParser(
        description="Generate test predictions and ground truth for monitoring",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Generate predictions + ground truth (default behavior)
  python src/monitoring/generate_predictions.py --count 50

  # Generate predictions only, skip ground truth
  python src/monitoring/generate_predictions.py --count 50 --no-ground-truth

  # Generate ground truth from existing predictions file
  python src/monitoring/generate_predictions.py --ground-truth-only --predictions-file <path>

  # Dry run (no API calls, no uploads)
  python src/monitoring/generate_predictions.py --dry-run
        """
    )
    parser.add_argument("--count", type=int, default=50,
                        help="Number of predictions to generate (default: 50)")
    parser.add_argument("--drift-factor", type=float, default=0.0,
                        help="Data drift factor 0.0-1.0 (default: 0.0)")
    parser.add_argument("--dry-run", action="store_true",
                        help="Generate fake predictions without calling API")
    parser.add_argument("--api-url", type=str,
                        help="Override API URL")
    parser.add_argument("--no-ground-truth", action="store_true",
                        help="Skip ground truth generation (by default, ground truth is generated)")
    parser.add_argument("--ground-truth-only", action="store_true",
                        help="Only generate ground truth from existing predictions file")
    parser.add_argument("--predictions-file", type=str,
                        help="Path to existing predictions JSON file (for --ground-truth-only)")
    parser.add_argument("--noise-factor", type=float, default=0.05,
                        help="Noise factor for ground truth generation (default: 0.05)")
    args = parser.parse_args()

    try:
        # Initialize generator
        generator = DieselPredictionGenerator()

        # Override API URL if provided
        if args.api_url:
            generator.api_url = args.api_url
            print(f"Using custom API URL: {args.api_url}")

        # Validate drift factor
        if not 0.0 <= args.drift_factor <= 1.0:
            print("Error: drift-factor must be between 0.0 and 1.0")
            sys.exit(1)

        # Ground truth only mode
        if args.ground_truth_only:
            # Load predictions from file
            if args.predictions_file:
                predictions_path = Path(args.predictions_file)
            else:
                # Find most recent predictions file
                pred_files = sorted(generator.output_dir.glob("predictions_*.json"), reverse=True)
                if not pred_files:
                    print("❌ No predictions files found. Generate predictions first or specify --predictions-file")
                    sys.exit(1)
                predictions_path = pred_files[0]

            print(f"Loading predictions from: {predictions_path}")
            with open(predictions_path, 'r') as f:
                data = json.load(f)
                predictions = data.get('predictions', [])

            if not predictions:
                print("❌ No predictions found in file")
                sys.exit(1)

            # Generate and upload ground truth
            success = generator.generate_and_upload_ground_truth(
                predictions=predictions,
                noise_factor=args.noise_factor,
                dry_run=args.dry_run
            )
            sys.exit(0 if success else 1)

        # Determine if we should generate ground truth (default: yes)
        generate_gt = not args.no_ground_truth

        # Generate predictions
        result = generator.generate_predictions(
            count=args.count,
            drift_factor=args.drift_factor,
            dry_run=args.dry_run,
            return_predictions=generate_gt  # Return predictions list if ground truth needed
        )

        # Handle result based on whether we need predictions for ground truth
        if generate_gt:
            predictions = result
            success_count = len(predictions) if isinstance(predictions, list) else 0

            if success_count > 0:
                # Generate and upload ground truth
                generator.generate_and_upload_ground_truth(
                    predictions=predictions,
                    noise_factor=args.noise_factor,
                    dry_run=args.dry_run
                )
        else:
            success_count = result if isinstance(result, int) else len(result)

        # Exit with appropriate code
        if success_count > 0:
            sys.exit(0)
        else:
            sys.exit(1)

    except KeyboardInterrupt:
        print("\nPrediction generation cancelled by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
#!/usr/bin/env python3
"""
Test Data Generation and Prediction Calling for Monitoring

Generates realistic test data variations and calls the Model API to create
predictions for monitoring data drift and model quality.

Usage:
    python src/monitoring/generate_predictions.py
    python src/monitoring/generate_predictions.py --count 100
    python src/monitoring/generate_predictions.py --drift-factor 0.1
    python src/monitoring/generate_predictions.py --dry-run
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


class DieselPredictionGenerator:
    """Generate test predictions for diesel fuel quality monitoring"""
    
    def __init__(self, config_file: str = None):
        if CONFIG_AVAILABLE:
            self.config = get_config()
            self.api_url = self.config.model_api_url
            self.api_token = self.config.model_api_token
            self.daily_count = self.config.daily_predictions
        else:
            print("⚠️  Config not available - using defaults")
            self.api_url = "http://localhost:8000/predict"
            self.api_token = "test-token"
            self.daily_count = 50
            
        self.output_dir = paths['artifacts_path'] / 'monitoring' / 'predictions'
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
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
    
    def generate_predictions(self, count: int, drift_factor: float = 0.0, dry_run: bool = False):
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
        
        return successful_predictions


def main():
    parser = argparse.ArgumentParser(description="Generate test predictions for monitoring")
    parser.add_argument("--count", type=int, default=50, 
                       help="Number of predictions to generate (default: 50)")
    parser.add_argument("--drift-factor", type=float, default=0.0,
                       help="Data drift factor 0.0-1.0 (default: 0.0)")
    parser.add_argument("--dry-run", action="store_true",
                       help="Generate fake predictions without calling API")
    parser.add_argument("--api-url", type=str,
                       help="Override API URL")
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
        
        # Generate predictions
        success_count = generator.generate_predictions(
            count=args.count,
            drift_factor=args.drift_factor,
            dry_run=args.dry_run
        )
        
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
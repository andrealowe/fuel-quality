#!/usr/bin/env python3
"""
Interactive Monitoring Setup for Diesel Fuel Quality Prediction

Guides through the setup of Domino Model Monitor for diesel fuel quality predictions.
Creates configuration files and provides step-by-step setup instructions.

Usage:
    python src/monitoring/setup_monitoring.py
    python src/monitoring/setup_monitoring.py --config-file custom_config.json
"""

import json
import os
import sys
from pathlib import Path
from datetime import datetime
from typing import Dict, Any

# Add project root to path
sys.path.insert(0, '/mnt/code')
from scripts.data_config import get_data_paths

# Get paths
paths = get_data_paths('Diesel-IQ')


def get_user_input(prompt: str, default: str = None, required: bool = True) -> str:
    """Get user input with optional default value"""
    if default:
        full_prompt = f"{prompt} [{default}]: "
    else:
        full_prompt = f"{prompt}: "
    
    while True:
        value = input(full_prompt).strip()
        
        if value:
            return value
        elif default:
            return default
        elif not required:
            return ""
        else:
            print("This field is required. Please enter a value.")


def extract_model_id_from_url(url: str) -> str:
    """Extract model ID from API endpoint URL"""
    # Example: https://se-demo.domino.tech:443/models/68eda1eb2500c81ff5fed203/latest/model
    try:
        parts = url.split('/models/')
        if len(parts) > 1:
            model_part = parts[1].split('/')[0]
            return model_part
    except:
        pass
    return ""


def create_monitoring_config() -> Dict[str, Any]:
    """Interactive configuration creation"""
    print("="*70)
    print("DOMINO MODEL MONITOR SETUP - DIESEL FUEL QUALITY")
    print("="*70)
    print()
    print("This script will guide you through setting up monitoring for your")
    print("diesel fuel quality prediction model.")
    print()
    print("You'll need:")
    print("- Your Domino instance URL")
    print("- Model API endpoint URL (after deployment)")
    print("- Model API token")
    print("- Model Monitor ID (from Domino UI)")
    print()
    
    # Domino instance configuration
    print("1. DOMINO INSTANCE CONFIGURATION")
    print("-" * 35)
    base_url = get_user_input(
        "Domino instance URL", 
        "https://se-demo.domino.tech"
    )
    
    print()
    print("2. MODEL API CONFIGURATION")
    print("-" * 27)
    print("Deploy your model using src/api/predict.py first, then get the endpoint URL")
    
    endpoint_url = get_user_input(
        "Model API endpoint URL",
        f"{base_url}:443/models/YOUR_MODEL_ID/latest/model"
    )
    
    # Try to extract model ID
    model_id = extract_model_id_from_url(endpoint_url)
    if model_id and model_id != "YOUR_MODEL_ID":
        print(f"   Detected model ID: {model_id}")
    
    api_token = get_user_input(
        "Model API token",
        "your-model-api-token-here"
    )
    
    print()
    print("3. MODEL MONITOR CONFIGURATION")
    print("-" * 30)
    print("Create a Model Monitor instance in Domino UI first, then get the Monitor ID")
    
    monitor_id = get_user_input(
        "Model Monitor ID",
        "your-model-monitor-id-here"
    )
    
    print()
    print("4. GROUND TRUTH DATA SOURCE")
    print("-" * 28)
    print("Ground truth data source name for laboratory results")
    
    ground_truth_source = get_user_input(
        "Ground truth data source name",
        "model-monitor-storage"
    )
    
    print()
    print("5. MONITORING SETTINGS")
    print("-" * 22)
    
    daily_predictions = int(get_user_input(
        "Daily predictions to generate for testing",
        "50"
    ))
    
    # Build configuration
    config = {
        "_description": "Diesel Fuel Quality Model Monitor Configuration",
        "_created": datetime.now().isoformat(),
        "domino": {
            "base_url": base_url,
            "user_api_key_env": "DOMINO_USER_API_KEY"
        },
        "model_api": {
            "endpoint_url": endpoint_url,
            "token": api_token,
            "timeout": 60
        },
        "model_monitor": {
            "model_id": monitor_id,
            "prediction_model_id": monitor_id
        },
        "data_sources": {
            "ground_truth": ground_truth_source
        },
        "monitoring": {
            "daily_predictions": daily_predictions,
            "min_interval_seconds": 1,
            "max_interval_seconds": 5,
            "default_hours_back": 24
        },
        "paths": {
            "ground_truth_prefix": "ground_truth",
            "config_backup_dir": str(paths['artifacts_path'] / 'monitoring'),
            "training_data_dir": "training_data"
        },
        "quality_parameters": {
            "input_features": [
                "crude_api_gravity", "crude_sulfur_ppm", "crude_nitrogen_ppm", "crude_tan",
                "distillation_temp_top", "distillation_temp_middle", "distillation_temp_bottom",
                "hydrotreating_temp", "hydrotreating_pressure", "hydrogen_flow_rate",
                "catalyst_age_days", "lhsv", "feedstock_api", "feedstock_aromatics", "feedstock_sulfur"
            ],
            "target_parameters": [
                "cetane_number", "sulfur_ppm", "viscosity_cst", "flash_point_c",
                "cloud_point_c", "aromatic_content", "density_gcc", "quality_score"
            ],
            "astm_standards": {
                "cetane_number": {"min": 40, "target": 50},
                "sulfur_ppm": {"max": 500, "target": 15},
                "viscosity_cst": {"min": 1.9, "max": 4.1, "target": 2.5},
                "flash_point_c": {"min": 52, "target": 65},
                "density_gcc": {"min": 0.82, "max": 0.876, "target": 0.84}
            }
        },
        "drift_detection": {
            "enabled": True,
            "sensitivity": "medium",
            "features_to_monitor": [
                "crude_api_gravity", "crude_sulfur_ppm", "hydrotreating_temp",
                "hydrotreating_pressure", "catalyst_age_days", "feedstock_api"
            ]
        },
        "quality_monitoring": {
            "enabled": True,
            "target_metrics": {
                "rmse_threshold": 5.0,
                "r2_threshold": 0.7,
                "mae_threshold": 3.0
            },
            "astm_compliance_threshold": 0.95
        }
    }
    
    return config


def save_config(config: Dict[str, Any], config_path: Path) -> None:
    """Save configuration to file"""
    # Ensure directory exists
    config_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(config_path, 'w') as f:
        json.dump(config, f, indent=2)
    
    print(f"✅ Configuration saved to: {config_path}")


def create_config_loader() -> None:
    """Create a simple config loader script"""
    config_loader_path = paths['artifacts_path'] / 'monitoring' / 'config_loader.py'
    
    config_loader_content = '''#!/usr/bin/env python3
"""
Configuration loader for Diesel Fuel Quality Monitoring
"""

import json
import os
from pathlib import Path
from typing import Dict, Any

class MonitoringConfig:
    """Simple configuration manager for monitoring scripts"""
    
    def __init__(self, config_file: str = None):
        if config_file:
            self.config_file = Path(config_file)
        else:
            # Auto-detect config file location
            self.config_file = Path(__file__).parent / "model_config.json"
        
        self.config = self._load_config()
    
    def _load_config(self) -> Dict[str, Any]:
        """Load configuration from JSON file"""
        if not self.config_file.exists():
            raise FileNotFoundError(f"Configuration file not found: {self.config_file}")
        
        with open(self.config_file, 'r') as f:
            return json.load(f)
    
    @property
    def domino_base_url(self) -> str:
        return self.config['domino']['base_url']
    
    @property
    def domino_api_key(self) -> str:
        return os.environ.get(
            self.config['domino']['user_api_key_env'],
            'missing-api-key'
        )
    
    @property
    def model_api_url(self) -> str:
        return self.config['model_api']['endpoint_url']
    
    @property
    def model_api_token(self) -> str:
        return self.config['model_api']['token']
    
    @property
    def model_monitor_id(self) -> str:
        return self.config['model_monitor']['model_id']
    
    @property
    def ground_truth_source(self) -> str:
        return self.config['data_sources']['ground_truth']
    
    @property
    def daily_predictions(self) -> int:
        return self.config['monitoring']['daily_predictions']


def get_config() -> MonitoringConfig:
    """Get monitoring configuration"""
    return MonitoringConfig()


if __name__ == "__main__":
    # Test configuration loading
    try:
        config = get_config()
        print("✅ Configuration loaded successfully")
        print(f"   Domino URL: {config.domino_base_url}")
        print(f"   Model Monitor ID: {config.model_monitor_id}")
        print(f"   Ground Truth Source: {config.ground_truth_source}")
    except Exception as e:
        print(f"❌ Configuration loading failed: {e}")
'''
    
    config_loader_path.parent.mkdir(parents=True, exist_ok=True)
    with open(config_loader_path, 'w') as f:
        f.write(config_loader_content)
    
    print(f"✅ Config loader created: {config_loader_path}")


def display_next_steps(config_path: Path) -> None:
    """Display next steps for monitoring setup"""
    print()
    print("="*70)
    print("MONITORING SETUP COMPLETE - NEXT STEPS")
    print("="*70)
    print()
    print("1. Set Environment Variable:")
    print("   export DOMINO_USER_API_KEY='your-domino-api-key'")
    print()
    print("2. Register Training Set:")
    print("   python src/monitoring/register_training_set.py")
    print()
    print("3. Deploy Model API:")
    print("   - Deploy src/api/predict.py as Domino Model API")
    print("   - Update model_config.json with actual endpoint URL and token")
    print()
    print("4. Create Model Monitor:")
    print("   - Create Model Monitor instance in Domino UI")
    print("   - Select your training set for drift detection")
    print("   - Update model_config.json with Monitor ID")
    print()
    print("5. Set up Ground Truth:")
    print("   python src/monitoring/register_ground_truth.py")
    print()
    print("6. Generate Test Predictions:")
    print("   python src/monitoring/generate_predictions.py")
    print()
    print("Configuration files created:")
    print(f"  📄 Main config: {config_path}")
    print(f"  📄 Config loader: {config_path.parent / 'config_loader.py'}")
    print()
    print("🎉 Monitoring setup is ready!")
    print()
    print("For help with any step, check the scripts in src/monitoring/")


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Set up Domino Model Monitor for diesel fuel quality")
    parser.add_argument("--config-file", type=str, help="Custom config file path")
    args = parser.parse_args()
    
    # Determine config file path
    if args.config_file:
        config_path = Path(args.config_file)
    else:
        config_path = paths['artifacts_path'] / 'monitoring' / 'model_config.json'
    
    try:
        # Check if config already exists
        if config_path.exists():
            print(f"Configuration file already exists: {config_path}")
            overwrite = get_user_input(
                "Overwrite existing configuration? (y/n)", 
                "n"
            ).lower()
            
            if overwrite != 'y':
                print("Setup cancelled")
                return
        
        # Create interactive configuration
        config = create_monitoring_config()
        
        # Save configuration
        print()
        print("="*70)
        print("SAVING CONFIGURATION")
        print("="*70)
        
        save_config(config, config_path)
        
        # Create config loader
        create_config_loader()
        
        # Display next steps
        display_next_steps(config_path)
        
    except KeyboardInterrupt:
        print("\n\nSetup cancelled by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ Setup failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
"""
Domino Model API Endpoint for Diesel Fuel Quality Prediction

This file contains the main prediction function that Domino will expose as a REST API endpoint.
Deploy this function as a Domino Endpoint to get a scalable API for real-time predictions.

Usage:
    1. Deploy this file as a Domino Endpoint
    2. Select the 'predict_fuel_quality' function
    3. Call the endpoint with process parameters

Prediction Capture:
    This endpoint uses Domino's DataCaptureClient to automatically capture
    all predictions for Model Monitoring. Captured data includes:
    - Input features (15 refinery process parameters)
    - Output predictions (8 fuel quality parameters)
    - Metadata (model version, compliance status, confidence)
"""

import pandas as pd
import numpy as np
import pickle
import json
import sys
from pathlib import Path
from typing import Dict, Any

# Add project root to path
sys.path.insert(0, '/mnt/code')
from scripts.data_config import get_data_paths

# Import Domino Data Capture for prediction monitoring
try:
    from domino_data_capture.data_capture_client import DataCaptureClient
    DATA_CAPTURE_AVAILABLE = True
except ImportError:
    DATA_CAPTURE_AVAILABLE = False
    print("Warning: domino-data-capture not available. Predictions will not be captured for monitoring.")

# Get paths and load models/scalers globally for efficiency
paths = get_data_paths('Diesel-IQ')
models = {}
scalers = {}
feature_columns = []
data_capture_client = None

# Define feature and prediction names for data capture
FEATURE_NAMES = [
    'crude_api_gravity', 'crude_sulfur_ppm', 'crude_nitrogen_ppm', 'crude_tan',
    'distillation_temp_top', 'distillation_temp_middle', 'distillation_temp_bottom',
    'distillation_pressure', 'feed_rate_bpd', 'reflux_ratio',
    'hydrotreat_temp', 'hydrotreat_pressure', 'hydrogen_ratio',
    'lhsv', 'catalyst_age_days'
]

PREDICTION_NAMES = [
    'cetane_number', 'sulfur_ppm', 'viscosity_cst', 'flash_point_c',
    'density_gcc', 'cloud_point_c', 'aromatic_content', 'quality_score',
    'pour_point_c'
]

# Metadata fields to capture for monitoring
METADATA_NAMES = [
    'model_version', 'framework', 'overall_confidence', 'overall_pass'
]


def _initialize_data_capture():
    """Initialize the Domino DataCaptureClient for prediction monitoring"""
    global data_capture_client

    if not DATA_CAPTURE_AVAILABLE:
        return None

    try:
        data_capture_client = DataCaptureClient(
            feature_names=FEATURE_NAMES,
            predict_names=PREDICTION_NAMES,
            metadata_names=METADATA_NAMES
        )
        print("DataCaptureClient initialized successfully for prediction monitoring")
        return data_capture_client
    except Exception as e:
        print(f"Warning: Failed to initialize DataCaptureClient: {e}")
        return None


# Load models and scalers once when module is imported
def _load_models():
    """Load trained models and scalers"""
    global models, scalers, feature_columns

    try:
        # Load feature columns
        feature_path = paths['models_path'] / 'feature_columns.json'
        if feature_path.exists():
            with open(feature_path, 'r') as f:
                feature_columns = json.load(f)
        else:
            # Fallback to actual feature columns from dataset
            feature_columns = FEATURE_NAMES.copy()

        # Load models and scalers
        models_dir = paths['models_path']

        for target in PREDICTION_NAMES:
            model_path = models_dir / f"best_{target}_model.pkl"
            scaler_path = models_dir / f"scaler_{target}.pkl"

            if model_path.exists() and scaler_path.exists():
                with open(model_path, 'rb') as f:
                    models[target] = pickle.load(f)
                with open(scaler_path, 'rb') as f:
                    scalers[target] = pickle.load(f)

        print(f"Loaded {len(models)} models for prediction")

    except Exception as e:
        print(f"Error loading models: {e}")
        # Continue with empty models - will return default predictions


# Initialize models and data capture when module is imported
_load_models()
_initialize_data_capture()


def _capture_prediction(feature_values: list, predictions: Dict[str, Any],
                        model_version: str, framework: str,
                        overall_confidence: float, overall_pass: bool) -> None:
    """
    Capture prediction data for Domino Model Monitor.

    This function sends prediction data to Domino's data capture service
    for drift detection and model quality monitoring.

    Args:
        feature_values: List of input feature values (must match FEATURE_NAMES order)
        predictions: Dictionary of prediction outputs
        model_version: Version string of the model
        framework: Framework used (multi_automl or empirical)
        overall_confidence: Overall prediction confidence score
        overall_pass: Whether the prediction passes ASTM compliance
    """
    if not DATA_CAPTURE_AVAILABLE or data_capture_client is None:
        return

    try:
        # Convert predictions dict to ordered list matching PREDICTION_NAMES
        prediction_values = []
        for pred_name in PREDICTION_NAMES:
            value = predictions.get(pred_name)
            # Handle None values - use 0.0 as placeholder
            prediction_values.append(float(value) if value is not None else 0.0)

        # Prepare metadata values matching METADATA_NAMES order
        metadata_values = [
            model_version,
            framework,
            str(overall_confidence),
            str(overall_pass)
        ]

        # Capture the prediction
        data_capture_client.capturePrediction(
            feature_values=feature_values,
            prediction_values=prediction_values,
            metadata_values=metadata_values
        )

    except Exception as e:
        # Log but don't fail the prediction if capture fails
        print(f"Warning: Failed to capture prediction for monitoring: {e}")


def predict_fuel_quality(crude_api_gravity: float, crude_sulfur_ppm: float, crude_nitrogen_ppm: float, 
                        crude_tan: float, distillation_temp_top: float, distillation_temp_middle: float,
                        distillation_temp_bottom: float, distillation_pressure: float, feed_rate_bpd: float,
                        reflux_ratio: float, hydrotreat_temp: float, hydrotreat_pressure: float,
                        hydrogen_ratio: float, lhsv: float, catalyst_age_days: float) -> Dict[str, Any]:
    """
    Predict diesel fuel quality parameters from refinery process inputs.
    
    This is the main function that Domino will expose as a REST API endpoint.
    
    Args:
        crude_api_gravity (float): Crude oil API gravity (°API), range 25-45
        crude_sulfur_ppm (float): Crude oil sulfur content (ppm), range 100-8000
        crude_nitrogen_ppm (float): Crude oil nitrogen content (ppm), range 50-2000
        crude_tan (float): Total Acid Number (mg KOH/g), range 0.1-3.0
        distillation_temp_top (float): Distillation top temperature (°C), range 80-120
        distillation_temp_middle (float): Distillation middle temperature (°C), range 220-280
        distillation_temp_bottom (float): Distillation bottom temperature (°C), range 350-420
        distillation_pressure (float): Distillation pressure (bar), range 0.9-1.1
        feed_rate_bpd (float): Feed rate (barrels/day), range 10000-100000
        reflux_ratio (float): Reflux ratio, range 1.5-4.0
        hydrotreat_temp (float): Hydrotreating temperature (°C), range 300-380
        hydrotreat_pressure (float): Hydrotreating pressure (bar), range 40-140
        hydrogen_ratio (float): Hydrogen to oil ratio (SCF/BBL), range 200-500
        lhsv (float): Liquid Hourly Space Velocity (hr⁻¹), range 0.8-3.0
        catalyst_age_days (float): Catalyst age (days), range 0-1095
        
    Returns:
        dict: Predicted fuel quality parameters including:
            - cetane_number: Cetane number (40-65)
            - sulfur_ppm: Sulfur content in ppm (0-500)
            - viscosity_cst: Kinematic viscosity (mm²/s)
            - flash_point_c: Flash point (°C)
            - cloud_point_c: Cloud point (°C)
            - aromatic_content: Aromatic content (% volume)
            - density_gcc: Density (g/cm³)
            - quality_score: Overall quality score (0-100)
            - compliance_status: ASTM D975 compliance flags
            - confidence_scores: Prediction confidence for each parameter
    """
    try:
        # Prepare input vector in the correct order (must match FEATURE_NAMES)
        input_values = [
            crude_api_gravity, crude_sulfur_ppm, crude_nitrogen_ppm, crude_tan,
            distillation_temp_top, distillation_temp_middle, distillation_temp_bottom,
            distillation_pressure, feed_rate_bpd, reflux_ratio,
            hydrotreat_temp, hydrotreat_pressure, hydrogen_ratio,
            lhsv, catalyst_age_days
        ]

        # Make predictions for each quality parameter
        predictions = {}
        confidence_scores = {}

        if models:
            # Use loaded models for prediction
            for target in models.keys():
                try:
                    # Scale input
                    input_scaled = scalers[target].transform([input_values])

                    # Predict
                    pred_value = models[target].predict(input_scaled)[0]
                    predictions[target] = round(float(pred_value), 2)

                    # Simple confidence calculation (could be enhanced with proper uncertainty quantification)
                    confidence_scores[target] = 0.85  # Default confidence

                except Exception as e:
                    print(f"Failed to predict {target}: {e}")
                    predictions[target] = None
                    confidence_scores[target] = 0.0

            # Derive pour_point_c from cloud_point_c (pour point is typically 5-10°C lower)
            if 'cloud_point_c' in predictions and predictions['cloud_point_c'] is not None:
                predictions['pour_point_c'] = round(predictions['cloud_point_c'] - 7.0, 2)
                confidence_scores['pour_point_c'] = 0.80  # Slightly lower confidence for derived value
            else:
                predictions['pour_point_c'] = None
                confidence_scores['pour_point_c'] = 0.0
        else:
            # Fallback: Use simplified empirical models if trained models aren't available
            cloud_point = round(-5.0 + (crude_api_gravity - 35) * 0.5, 1)
            predictions = {
                'cetane_number': round(45.0 + (crude_api_gravity - 35) * 0.3, 1),
                'sulfur_ppm': max(10.0, round(crude_sulfur_ppm * 0.05, 1)),
                'viscosity_cst': round(2.5 + (crude_api_gravity - 35) * 0.02, 2),
                'flash_point_c': round(60.0 + (distillation_temp_top - 100) * 0.2, 1),
                'cloud_point_c': cloud_point,
                'aromatic_content': round(25.0, 1),  # Default value
                'density_gcc': round(0.85 - (crude_api_gravity - 35) * 0.001, 3),
                'quality_score': round(75.0 + (crude_api_gravity - 35), 1),
                'pour_point_c': round(cloud_point - 7.0, 1)  # Derived from cloud point
            }
            confidence_scores = {key: 0.7 for key in predictions.keys()}  # Lower confidence for empirical models

        # Check ASTM D975 compliance
        compliance_status = _check_astm_compliance(predictions)

        # Calculate overall confidence
        overall_confidence = round(np.mean(list(confidence_scores.values())), 2)

        # Determine model info
        model_version = '1.0.0'
        framework = 'multi_automl' if models else 'empirical'

        # Capture prediction for Domino Model Monitor
        _capture_prediction(
            feature_values=input_values,
            predictions=predictions,
            model_version=model_version,
            framework=framework,
            overall_confidence=overall_confidence,
            overall_pass=compliance_status.get('overall_pass', False)
        )

        # Return comprehensive response
        return {
            'predictions': predictions,
            'compliance_status': compliance_status,
            'confidence_scores': confidence_scores,
            'overall_confidence': overall_confidence,
            'model_version': model_version,
            'framework': framework
        }

    except Exception as e:
        # Return error response
        return {
            'error': f'Prediction failed: {str(e)}',
            'predictions': {},
            'compliance_status': {},
            'confidence_scores': {},
            'overall_confidence': 0.0
        }

def _check_astm_compliance(predictions: Dict[str, float]) -> Dict[str, Any]:
    """Check ASTM D975 compliance for predicted values"""
    compliance = {}
    
    # ASTM D975 specifications for diesel fuel
    specs = {
        'cetane_number': {'min': 40, 'max': None},
        'sulfur_ppm': {'min': None, 'max': 15},  # ULSD specification
        'viscosity_cst': {'min': 1.9, 'max': 4.1},
        'flash_point_c': {'min': 52, 'max': None},
        'aromatic_content': {'min': None, 'max': 35}
    }
    
    passed_tests = 0
    total_tests = 0
    
    for param, spec in specs.items():
        if param in predictions and predictions[param] is not None:
            value = predictions[param]
            is_compliant = True
            
            if spec['min'] is not None and value < spec['min']:
                is_compliant = False
            if spec['max'] is not None and value > spec['max']:
                is_compliant = False
            
            compliance[param] = is_compliant
            if is_compliant:
                passed_tests += 1
            total_tests += 1
    
    # Overall compliance
    overall_pass = passed_tests == total_tests and total_tests > 0
    compliance['overall_pass'] = overall_pass
    compliance['tests_passed'] = passed_tests
    compliance['total_tests'] = total_tests
    
    return compliance

# Alternative function with single data parameter for JSON input (if needed)
def predict_fuel_quality_json(data: Dict[str, float]) -> Dict[str, Any]:
    """
    Alternative prediction function that accepts a dictionary of input parameters.
    
    Args:
        data (dict): Dictionary containing all process parameters
        
    Returns:
        dict: Same prediction response as predict_fuel_quality
    """
    return predict_fuel_quality(
        crude_api_gravity=data['crude_api_gravity'],
        crude_sulfur_ppm=data['crude_sulfur_ppm'],
        crude_nitrogen_ppm=data['crude_nitrogen_ppm'],
        crude_tan=data['crude_tan'],
        distillation_temp_top=data['distillation_temp_top'],
        distillation_temp_middle=data['distillation_temp_middle'],
        distillation_temp_bottom=data['distillation_temp_bottom'],
        distillation_pressure=data['distillation_pressure'],
        feed_rate_bpd=data['feed_rate_bpd'],
        reflux_ratio=data['reflux_ratio'],
        hydrotreat_temp=data['hydrotreat_temp'],
        hydrotreat_pressure=data['hydrotreat_pressure'],
        hydrogen_ratio=data['hydrogen_ratio'],
        lhsv=data['lhsv'],
        catalyst_age_days=data['catalyst_age_days']
    )

# Test function for local testing
if __name__ == "__main__":
    # Test with sample data
    test_result = predict_fuel_quality(
        crude_api_gravity=32.5,
        crude_sulfur_ppm=1500,
        crude_nitrogen_ppm=400,
        crude_tan=0.8,
        distillation_temp_top=95,
        distillation_temp_middle=250,
        distillation_temp_bottom=380,
        distillation_pressure=1.0,
        feed_rate_bpd=50000,
        reflux_ratio=2.5,
        hydrotreat_temp=340,
        hydrotreat_pressure=45,
        hydrogen_ratio=300,
        lhsv=2.0,
        catalyst_age_days=150
    )
    
    print("Test Prediction Result:")
    print(json.dumps(test_result, indent=2))
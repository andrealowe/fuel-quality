"""
Domino Model API Endpoint for Diesel Fuel Quality Prediction

This file contains the main prediction function that Domino will expose as a REST API endpoint.
Deploy this function as a Domino Endpoint to get a scalable API for real-time predictions.

Usage:
    1. Deploy this file as a Domino Endpoint
    2. Select the 'predict_fuel_quality' function
    3. Call the endpoint with process parameters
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

# Get paths and load models/scalers globally for efficiency
paths = get_data_paths('Diesel-IQ')
models = {}
scalers = {}
feature_columns = []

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
            # Fallback to default feature columns
            feature_columns = [
                'crude_api_gravity', 'crude_sulfur_ppm', 'crude_nitrogen_ppm', 'crude_tan',
                'distillation_temp_top', 'distillation_temp_middle', 'distillation_temp_bottom',
                'hydrotreating_temp', 'hydrotreating_pressure', 'hydrogen_flow_rate',
                'catalyst_age_days', 'lhsv', 'feedstock_api', 'feedstock_aromatics', 'feedstock_sulfur'
            ]
        
        # Load models and scalers
        target_columns = [
            'cetane_number', 'sulfur_ppm', 'viscosity_cst', 'flash_point_c',
            'density_gcc', 'cloud_point_c', 'aromatic_content', 'quality_score'
        ]
        
        models_dir = paths['models_path']
        
        for target in target_columns:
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

# Load models when module is imported
_load_models()

def predict_fuel_quality(crude_api_gravity: float, crude_sulfur_ppm: float, crude_nitrogen_ppm: float, 
                        crude_tan: float, distillation_temp_top: float, distillation_temp_middle: float,
                        distillation_temp_bottom: float, hydrotreating_temp: float, hydrotreating_pressure: float,
                        hydrogen_flow_rate: float, catalyst_age_days: float, lhsv: float,
                        feedstock_api: float, feedstock_aromatics: float, feedstock_sulfur: float) -> Dict[str, Any]:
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
        hydrotreating_temp (float): Hydrotreating temperature (°C), range 300-380
        hydrotreating_pressure (float): Hydrotreating pressure (bar), range 35-55
        hydrogen_flow_rate (float): Hydrogen flow rate (SCFH), range 80-150
        catalyst_age_days (float): Catalyst age (days), range 1-365
        lhsv (float): Liquid Hourly Space Velocity (hr⁻¹), range 1.0-3.0
        feedstock_api (float): Feedstock API gravity, range 20-35
        feedstock_aromatics (float): Feedstock aromatic content (%), range 10-30
        feedstock_sulfur (float): Feedstock sulfur content (ppm), range 100-1000
        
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
        # Prepare input vector in the correct order
        input_values = [
            crude_api_gravity, crude_sulfur_ppm, crude_nitrogen_ppm, crude_tan,
            distillation_temp_top, distillation_temp_middle, distillation_temp_bottom,
            hydrotreating_temp, hydrotreating_pressure, hydrogen_flow_rate,
            catalyst_age_days, lhsv, feedstock_api, feedstock_aromatics, feedstock_sulfur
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
        else:
            # Fallback: Use simplified empirical models if trained models aren't available
            predictions = {
                'cetane_number': round(45.0 + (crude_api_gravity - 35) * 0.3, 1),
                'sulfur_ppm': max(10.0, round(crude_sulfur_ppm * 0.05, 1)),
                'viscosity_cst': round(2.5 + (crude_api_gravity - 35) * 0.02, 2),
                'flash_point_c': round(60.0 + (distillation_temp_top - 100) * 0.2, 1),
                'cloud_point_c': round(-5.0 + (crude_api_gravity - 35) * 0.5, 1),
                'aromatic_content': round(feedstock_aromatics * 0.8, 1),
                'density_gcc': round(0.85 - (crude_api_gravity - 35) * 0.001, 3),
                'quality_score': round(75.0 + (crude_api_gravity - 35) + (45 - hydrotreating_temp) * 0.1, 1)
            }
            confidence_scores = {key: 0.7 for key in predictions.keys()}  # Lower confidence for empirical models
        
        # Check ASTM D975 compliance
        compliance_status = _check_astm_compliance(predictions)
        
        # Calculate overall confidence
        overall_confidence = round(np.mean(list(confidence_scores.values())), 2)
        
        # Return comprehensive response
        return {
            'predictions': predictions,
            'compliance_status': compliance_status,
            'confidence_scores': confidence_scores,
            'overall_confidence': overall_confidence,
            'model_version': '1.0.0',
            'framework': 'multi_automl' if models else 'empirical'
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
        hydrotreating_temp=data['hydrotreating_temp'],
        hydrotreating_pressure=data['hydrotreating_pressure'],
        hydrogen_flow_rate=data['hydrogen_flow_rate'],
        catalyst_age_days=data['catalyst_age_days'],
        lhsv=data['lhsv'],
        feedstock_api=data['feedstock_api'],
        feedstock_aromatics=data['feedstock_aromatics'],
        feedstock_sulfur=data['feedstock_sulfur']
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
        hydrotreating_temp=340,
        hydrotreating_pressure=45,
        hydrogen_flow_rate=120,
        catalyst_age_days=150,
        lhsv=2.0,
        feedstock_api=28,
        feedstock_aromatics=20,
        feedstock_sulfur=300
    )
    
    print("Test Prediction Result:")
    print(json.dumps(test_result, indent=2))
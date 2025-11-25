#!/usr/bin/env python3
"""
Debug API Response Structure

This script makes a single API call to understand the response structure
and help fix the generate_predictions parsing.
"""

import sys
import json
from pathlib import Path

# Add project root to path  
sys.path.insert(0, '/mnt/code')
from src.monitoring.generate_predictions import DieselPredictionGenerator

def debug_api_response():
    """Debug a single API call to understand response structure"""
    
    print("=" * 60)
    print("API RESPONSE STRUCTURE DEBUG")
    print("=" * 60)
    
    # Initialize generator
    generator = DieselPredictionGenerator()
    generator.load_base_data()
    
    # Get a sample input
    base_sample = generator.base_data.sample(1).iloc[0].to_dict()
    test_input = generator.generate_realistic_variation(base_sample)
    
    print("Test Input Parameters:")
    for param, value in test_input.items():
        print(f"  {param}: {value}")
    print()
    
    # Make API call
    print("Making API call...")
    result = generator.call_prediction_api(test_input)
    
    print("=" * 60)
    print("API CALL RESULT")
    print("=" * 60)
    
    if result['success']:
        print("✅ API call successful!")
        print(f"Format used: {result.get('format_used', 'unknown')}")
        print(f"Response time: {result.get('response_time', 'unknown')}s")
        print()
        
        print("Response structure analysis:")
        prediction = result.get('prediction', {})
        
        if isinstance(prediction, dict):
            print(f"  Type: dictionary with {len(prediction)} keys")
            print(f"  Top-level keys: {list(prediction.keys())}")
            print()
            
            # Check for nested predictions
            for key, value in prediction.items():
                if isinstance(value, dict):
                    print(f"  '{key}' contains: {list(value.keys())}")
                elif isinstance(value, (int, float)):
                    print(f"  '{key}': {value}")
                else:
                    print(f"  '{key}': {type(value)} - {str(value)[:50]}")
            
            print()
            print("Raw response (formatted):")
            print(json.dumps(prediction, indent=2)[:500] + "...")
            
        else:
            print(f"  Type: {type(prediction)}")
            print(f"  Value: {prediction}")
        
    else:
        print("❌ API call failed!")
        print(f"Error: {result.get('error', 'unknown')}")
        
        # Still show what we tried
        print()
        print("This can help debug the issue:")
        print(f"  API URL: {generator.api_url}")
        print(f"  Input parameters: {len(test_input)} parameters")
        print(f"  Auth token: {'set' if generator.api_token != 'test-token' else 'not set'}")
    
    print()
    print("=" * 60)
    print("RECOMMENDATIONS")
    print("=" * 60)
    
    if result['success']:
        prediction = result.get('prediction', {})
        
        if 'predictions' in prediction:
            print("✅ Use: prediction_result['predictions'] for parsing")
        elif 'prediction' in prediction:
            print("✅ Use: prediction_result['prediction'] for parsing")  
        elif isinstance(prediction, dict) and any(k in prediction for k in ['cetane_number', 'sulfur_ppm']):
            print("✅ Use: prediction_result directly (no nested key)")
        else:
            print("❓ Custom parsing needed based on response structure above")
    else:
        print("❌ Fix API connection issues first:")
        print("   1. Check endpoint URL")
        print("   2. Verify authentication")  
        print("   3. Confirm model is deployed")

if __name__ == "__main__":
    debug_api_response()
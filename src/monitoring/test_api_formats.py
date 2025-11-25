#!/usr/bin/env python3
"""
Test script to determine the correct API format for Domino Model Endpoint

This script tests different request formats to identify the correct way to call
the deployed Domino Model API.
"""

import requests
import json

def test_api_formats():
    """Test different API request formats"""
    
    # API endpoint (you'll need to update this)
    api_url = "https://se-demo.domino.tech:443/models/6924b713d6179d358f446692/latest/model"
    
    # Test data matching endpoint parameters
    test_data = {
        "crude_api_gravity": 32.5,
        "crude_sulfur_ppm": 2500.0,
        "crude_nitrogen_ppm": 800.0,
        "crude_tan": 1.2,
        "distillation_temp_top": 95.0,
        "distillation_temp_middle": 250.0,
        "distillation_temp_bottom": 385.0,
        "distillation_pressure": 2.1,
        "feed_rate_bpd": 100000.0,
        "reflux_ratio": 1.2,
        "hydrotreat_temp": 340.0,
        "hydrotreat_pressure": 45.0,
        "hydrogen_ratio": 120.0,
        "lhsv": 2.0,
        "catalyst_age_days": 180.0
    }
    
    headers = {'Content-Type': 'application/json'}
    
    print("Testing different Domino Model API request formats...")
    print("=" * 60)
    
    # Test 1: JSON body
    print("1. Testing JSON body format...")
    try:
        response = requests.post(api_url, json=test_data, headers=headers, timeout=10)
        print(f"   Status: {response.status_code}")
        if response.status_code == 200:
            print(f"   ✅ SUCCESS: {response.json()}")
        else:
            print(f"   ❌ Error: {response.text[:200]}")
    except Exception as e:
        print(f"   ❌ Exception: {e}")
    
    print()
    
    # Test 2: Query parameters
    print("2. Testing query parameters format...")
    try:
        response = requests.post(api_url, params=test_data, timeout=10)
        print(f"   Status: {response.status_code}")
        if response.status_code == 200:
            print(f"   ✅ SUCCESS: {response.json()}")
        else:
            print(f"   ❌ Error: {response.text[:200]}")
    except Exception as e:
        print(f"   ❌ Exception: {e}")
    
    print()
    
    # Test 3: Form data
    print("3. Testing form data format...")
    try:
        response = requests.post(api_url, data=test_data, timeout=10)
        print(f"   Status: {response.status_code}")
        if response.status_code == 200:
            print(f"   ✅ SUCCESS: {response.json()}")
        else:
            print(f"   ❌ Error: {response.text[:200]}")
    except Exception as e:
        print(f"   ❌ Exception: {e}")
    
    print()
    
    # Test 4: Wrapped JSON (common Domino format)
    print("4. Testing wrapped JSON format...")
    try:
        wrapped_data = {"data": test_data}
        response = requests.post(api_url, json=wrapped_data, headers=headers, timeout=10)
        print(f"   Status: {response.status_code}")
        if response.status_code == 200:
            print(f"   ✅ SUCCESS: {response.json()}")
        else:
            print(f"   ❌ Error: {response.text[:200]}")
    except Exception as e:
        print(f"   ❌ Exception: {e}")
    
    print()
    
    # Test 5: Array format (another common Domino format)
    print("5. Testing array format...")
    try:
        array_data = {"data": [list(test_data.values())]}
        response = requests.post(api_url, json=array_data, headers=headers, timeout=10)
        print(f"   Status: {response.status_code}")
        if response.status_code == 200:
            print(f"   ✅ SUCCESS: {response.json()}")
        else:
            print(f"   ❌ Error: {response.text[:200]}")
    except Exception as e:
        print(f"   ❌ Exception: {e}")
    
    print()
    print("=" * 60)
    print("If none of these work, check:")
    print("1. The endpoint URL is correct")
    print("2. Authentication is properly configured")
    print("3. The model is deployed and running")
    print("4. The function name matches the deployed function")

if __name__ == "__main__":
    test_api_formats()
# API Endpoint Troubleshooting Guide

## Issue: 400 Bad Request Error

When running the generate_predictions script, you may encounter HTTP 400 errors. This typically indicates a request format mismatch.

### Fixes Applied

The `generate_predictions.py` script has been updated to automatically try multiple request formats:

1. **Direct JSON** - `{"crude_api_gravity": 32.5, ...}`
2. **Query Parameters** - `?crude_api_gravity=32.5&...`
3. **Wrapped JSON** - `{"data": {"crude_api_gravity": 32.5, ...}}`
4. **Array Format** - `{"data": [32.5, 2500.0, ...]}`

### Parameters Fixed

The script now uses the exact 15 parameters expected by the endpoint:

- `crude_api_gravity`
- `crude_sulfur_ppm` 
- `crude_nitrogen_ppm`
- `crude_tan`
- `distillation_temp_top`
- `distillation_temp_middle`
- `distillation_temp_bottom`
- `distillation_pressure`
- `feed_rate_bpd`
- `reflux_ratio`
- `hydrotreat_temp`
- `hydrotreat_pressure`
- `hydrogen_ratio`
- `lhsv`
- `catalyst_age_days`

### Testing Steps

1. **Run dry-run first**:
   ```bash
   python src/monitoring/generate_predictions.py --count 5 --dry-run
   ```

2. **Test with small count**:
   ```bash
   python src/monitoring/generate_predictions.py --count 2
   ```

3. **Check which format works**:
   The successful requests will show `format_used` in the output.

### Common Issues

1. **Authentication**: Ensure your API token is valid
2. **Endpoint URL**: Verify the model endpoint URL is correct
3. **Model Status**: Confirm the model is deployed and running
4. **Function Name**: Ensure you deployed the correct function (`predict_fuel_quality`)

### Manual Testing

Use the test script to debug API formats:
```bash
python src/monitoring/test_api_formats.py
```

This will systematically test all request formats and show which one works.

### Expected Output

When successful, you should see:
```
🔍 First successful API response structure:
   Format used: Wrapped JSON
   Top-level keys: ['model_time_in_ms', 'release', 'request_id', 'result', 'timing']
   Result keys: ['compliance_status', 'confidence_scores', 'framework', 'model_version', 'overall_confidence', 'predictions']

    2/2 predictions generated (4.1/sec)

✅ Total: 2 successful, 0 failed
```

The script automatically detects the Domino API response format: `{'result': {'predictions': {...}}}`

If all formats fail, check:
1. Network connectivity
2. Authentication credentials  
3. Model deployment status
4. Endpoint URL accuracy
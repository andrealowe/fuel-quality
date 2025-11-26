# AutoML Fuel Quality Predictor Launcher Setup

This document provides complete setup instructions for the **AutoML Fuel Quality Predictor** Domino Launcher, designed specifically for oil & gas domain experts to train machine learning models without data science expertise.

## Overview

The AutoML Fuel Quality Predictor enables self-service model training using AutoGluon AutoML with support for:
- **Numerical Data**: CSV files with sensor/process data
- **Text Data**: Operation logs and quality reports  
- **Image Data**: Equipment photos and fuel sample images
- **Multi-Modal**: Combination of data types

## Prerequisites

### Environment Requirements
- **Domino Data Lab** platform access with Launcher permissions
- **Python 3.8+** with AutoGluon installed
- **Hardware**: Large compute tier recommended (4+ CPU cores, 16GB+ RAM)
- **Storage**: ~150MB-1.5GB total (automatic cleanup keeps only latest 3 runs)

### Required Python Packages
```bash
pip install autogluon.tabular>=0.8.0
pip install pandas>=1.5.0
pip install numpy>=1.21.0
pip install scikit-learn>=1.1.0
pip install mlflow>=2.0.0
```

## Domino Launcher Configuration

### 1. Create New Launcher

Navigate to **Deployments > Launchers > New Launcher** in Domino, select 'Swith to JSON edit mode' and paste the following:
```json
{
  "name" : "AutoML Fuel Quality Predictor",
  "description" : "Self-service AutoML training for fuel quality prediction:\n      - Numerical Data: CSV files with sensor/process data\n      - Text Data*: Operation logs and quality reports  \n      - Image Data: Equipment photos and fuel sample images\n      - Multi-Modal: Combination of data types",
  "command" : "python src/launchers/automl_fuel_quality_launcher.py --data_source ${data_source} --prediction_targets ${prediction_targets} --training_intensity ${training_intensity} --business_priority ${business_priority} --data_file ${data_file} --data_quality_check ${data_quality_check}",
  "valuePassType" : "CommandLineSubstitutionPass",
  "parameters" : [ {
    "name" : "data_source",
    "shouldQuoteValue" : true,
    "parameterType" : "Select",
    "defaultValue" : "",
    "description" : "What type of data will you be training on?",
    "allowedValues" : [ {
      "value" : "process_sensors"
    }, {
      "value" : "operation_logs"
    }, {
      "value" : "equipment_photos"
    }, {
      "value" : "multi_modal"
    } ]
  }, {
    "name" : "prediction_targets",
    "shouldQuoteValue" : true,
    "parameterType" : "MultiSelect",
    "defaultValue" : "",
    "description" : "Select the fuel quality parameters you want to predict",
    "allowedValues" : [ {
      "value" : "fuel_quality_score"
    }, {
      "value" : "cetane_number"
    }, {
      "value" : "sulfur_content"
    }, {
      "value" : "equipment_health"
    }, {
      "value" : "process_efficiency"
    } ]
  }, {
    "name" : "training_intensity",
    "shouldQuoteValue" : true,
    "parameterType" : "Select",
    "defaultValue" : "",
    "description" : "How much time should be spent training models?",
    "allowedValues" : [ {
      "value" : "quick_demo"
    }, {
      "value" : "standard_training"
    }, {
      "value" : "production_quality"
    } ]
  }, {
    "name" : "business_priority",
    "shouldQuoteValue" : true,
    "parameterType" : "Select",
    "defaultValue" : "",
    "description" : "What's most important for your use case?",
    "allowedValues" : [ {
      "value" : "accuracy"
    }, {
      "value" : "speed"
    }, {
      "value" : "interpretability"
    } ]
  }, {
    "name" : "data_file",
    "shouldQuoteValue" : true,
    "parameterType" : "File",
    "defaultValue" : "",
    "description" : "Upload your data file (CSV, TXT, or image formats)",
    "allowedValues" : [ ]
  }, {
    "name" : "data_quality_check",
    "shouldQuoteValue" : true,
    "parameterType" : "Checkbox",
    "defaultValue" : true,
    "description" : "Automatically detect and report data quality issues",
    "allowedValues" : [ ]
  } ],
  "environmentId" : "690e1a9c8a0ee66d0ee2369f",
  "capacityType" : null,
  "hardwareTierId" : "medium-k8s",
  "externalVolumeMountIds" : null,
  "netAppVolumeIds" : null
}
```

Or configure manually:

**Basic Information:**
- **Name**: `AutoML Fuel Quality Predictor`
- **Description**:
  ```
    Self-service AutoML training for fuel quality prediction:
      - Numerical Data: CSV files with sensor/process data
      - Text Data*: Operation logs and quality reports  
      - Image Data: Equipment photos and fuel sample images
      - Multi-Modal: Combination of data types
  ```
**Command Configuration:**
```
python src/launchers/automl_fuel_quality_launcher.py --data_source ${data_source} --prediction_targets ${prediction_targets} --training_intensity ${training_intensity} --business_priority ${business_priority} --data_file ${data_file} --data_quality_check ${data_quality_check} --notification_email ${notification_email}
```

### 2. Parameter Configuration

Add the following parameters to your launcher:

#### **Data Source** (Required)
```json
{
  "name": "data_source",
  "description": "What type of data will you be training on?",
  "type": "select",
  "required": true,
  "defaultValue": "process_sensors",
  "options": ["process_sensors","operation_logs","equipment_photos", "multi_modal", "label"]
}
```

#### **Prediction Targets** (Required)
```json
{
  "name": "prediction_targets", 
  "displayName": "What to Predict",
  "description": "Select the fuel quality parameters you want to predict",
  "type": "multiselect",
  "required": true,
  "defaultValue": ["fuel_quality_score"],
  "options": ["fuel_quality_score", "cetane_number", "sulfur_content", "equipment_health", "process_efficiency"]
}
```

#### **Training Intensity** (Required)
```json
{
  "name": "training_intensity",
  "displayName": "Training Time",
  "description": "How much time should be spent training models?",
  "type": "select", 
  "required": true,
  "defaultValue": "standard_training",
  "options": ["quick_demo", "standard_training","production_quality"]
}
```

#### **Business Priority** (Required)
```json
{
  "name": "business_priority",
  "displayName": "Business Priority", 
  "description": "What's most important for your use case?",
  "type": "select",
  "required": true,
  "defaultValue": "accuracy",
  "options": ["accuracy",  "speed", "interpretability"]
}
```

#### **Data File Upload** (Optional)
```json
{
  "name": "data_file",
  "displayName": "Upload Data File",
  "description": "Upload your data file (CSV, TXT, or image formats)",
  "type": "file",
  "required": false,
  "acceptedFileTypes": [".csv", ".txt", ".log", ".jpg", ".png", ".jpeg"]
}
```

#### **Data Quality Check** (Optional)
```json
{
  "name": "data_quality_check",
  "displayName": "Enable Data Quality Checks",
  "description": "Automatically detect and report data quality issues",
  "type": "checkbox",
  "required": false,
  "defaultValue": true
}
```

#### **Notification Email** (Optional)
```json
{
  "name": "notification_email",
  "displayName": "Notification Email",
  "description": "Email address to notify when training completes",
  "type": "text",
  "required": false,
  "pattern": "^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\\.[a-zA-Z]{2,}$"
}
```

### 3. Execution Configuration

**Environment Settings:**
```json
{
  "workingDirectory": "/mnt/code",
  "environment": {
    "PYTHONPATH": "/mnt/code",
    "MLFLOW_TRACKING_URI": "http://localhost:8768"
  }
}
```

**Resource Requirements:**
```json
{
  "hardwareTier": "Large",
  "timeoutMinutes": 120,
  "maxConcurrentRuns": 2
}
```

## Example Data Files

The launcher includes example files for testing in `/mnt/code/src/launchers/example-uploads/`:

### Numerical Data (CSV)
- `refinery_sensors_sample1.csv` - Typical refinery sensor data
- `distillation_unit_sample2.csv` - Distillation unit operating data
- `process_optimization_sample3.csv` - Process optimization batch data

### Text Data
- `operations_log_sample1.txt` - Daily operations log
- `quality_inspection_sample2.txt` - Quality inspection reports  
- `maintenance_log_sample3.txt` - Equipment maintenance log

### Image Data (Metadata)
- `fuel_sample_image1.txt` - Fuel sample photo metadata
- `equipment_photo2.txt` - Equipment inspection photo metadata
- `control_panel_image3.txt` - Control panel reading metadata

*Note: In production, these would be actual image files (.jpg, .png). The text files contain metadata that simulates image analysis results.*

## 🧹 Automatic Storage Management

**The launcher automatically manages storage to prevent disk space issues:**

### Storage Behavior
- ✅ **Auto-cleanup**: Automatically keeps only the **latest 3 runs**
- ✅ **Smart deletion**: Removes oldest runs when starting new training
- ✅ **Zero maintenance**: No manual cleanup required
- ✅ **Predictable usage**: Maximum ~1.5GB total storage

### Storage Per Run
- **Quick Demo**: ~15-40MB per run
- **Standard Training**: ~35-115MB per run  
- **Production Quality**: ~110-530MB per run
- **Maximum Total**: 3 × 530MB = ~1.5GB worst case

### Storage Location
```
/mnt/artifacts/launcher_results/
├── run_20241126_143022/    # Most recent run (kept)
├── run_20241126_141155/    # Second most recent (kept)  
├── run_20241126_135404/    # Third most recent (kept)
└── [older runs deleted automatically]
```

**No action required** - the system manages storage automatically!

## User Guide for Oil & Gas Experts

### Getting Started
1. **Access the Launcher**: Navigate to Launchers in Domino and find "AutoML Fuel Quality Predictor"
2. **Select Data Type**: Choose what kind of data you're working with
3. **Upload Data** (optional): Upload your file or use demo data
4. **Choose Settings**: Select training time and business priority
5. **Launch**: Click "Run" to start training

### Data Type Selection Guide

**Process Sensors (CSV)** - Use when you have:
- Historical sensor readings (temperature, pressure, flow)
- Process control data
- Laboratory analysis results
- Equipment performance metrics

**Operation Logs (Text)** - Use when you have:
- Daily operation reports
- Quality inspection notes  
- Maintenance logs
- Incident reports

**Equipment Photos (Images)** - Use when you have:
- Fuel sample photographs
- Equipment condition photos
- Control panel readings
- Visual inspection records

### Recommended Settings

**For Beginners:**
- Training Time: `Quick Demo (5 minutes)`
- Business Priority: `Best Predictions (Accuracy)`
- Data Quality Check: `Enabled`

**For Production Use:**
- Training Time: `Production Quality (1 hour)`
- Business Priority: `Best Predictions (Accuracy)` 
- Data Quality Check: `Enabled`

**For Quick Analysis:**
- Training Time: `Standard Training (15 minutes)`
- Business Priority: `Fast Results (Speed)`
- Data Quality Check: `Enabled`

## Output and Results

### Generated Files
The launcher creates the following outputs in `/mnt/artifacts/launcher_results/`:

1. **Models** (`/models/`) - Trained AutoGluon models for each target
2. **Reports** (`/reports/`) - Training reports and data quality analysis
3. **Visualizations** (`/visualizations/`) - Performance charts and feature importance plots

### Key Reports
- `automl_training_report.md` - Comprehensive training summary
- `data_quality_report.json` - Data quality analysis results
- `training_results.json` - Technical performance metrics

### Understanding Results
- **Performance Scores**: Higher is better (R² for numerical, accuracy for categorical)
- **Feature Importance**: Shows which input variables are most predictive
- **Training Time**: Actual time spent training models
- **Data Quality**: Flags potential data issues

## Troubleshooting

### Common Issues

**"Training takes too long"**
- Solution: Reduce training time to "Quick Demo" or "Standard Training"
- Check: Ensure you're using appropriate hardware tier

**"Poor model performance"**  
- Solution: Try "Production Quality" training time
- Check: Data quality report for issues
- Consider: Uploading more/better quality data

**"File upload fails"**
- Solution: Check file size (max 100MB) and format
- Ensure: File format matches data type selection
- Try: Using example files first

**"No email notification received"**
- Check: Email address format is correct
- Verify: Email notifications are enabled in Domino
- Note: Emails may take 5-10 minutes to arrive

### Getting Help

1. **Check the training report** in the results folder
2. **Review data quality report** for data issues  
3. **Try example files** to verify launcher is working
4. **Contact your Domino administrator** for platform issues

## Advanced Configuration

### Custom Model Settings
For advanced users, the launcher script can be modified to:
- Add new AutoGluon presets
- Customize feature engineering
- Implement custom evaluation metrics
- Add additional data validation rules

### Integration with Existing Workflows
The launcher can be integrated with:
- **Domino Flows** for automated retraining
- **Model APIs** for deployment
- **Monitoring dashboards** for tracking performance
- **Notification systems** for alerts

### Scaling for Production
For production deployment:
1. Increase hardware tier to "Extra Large"
2. Extend timeout to 180+ minutes
3. Implement automated data validation
4. Set up model monitoring and retraining schedules

## Security and Compliance

### Data Handling
- All data processing occurs within your Domino environment
- No data is transmitted outside your organization
- Models and results are stored in your designated storage areas

### Access Control
- Launcher access controlled by Domino permissions
- Results visible only to launcher user and authorized personnel
- Models can be shared using Domino's standard sharing mechanisms

---

**Need Support?** Contact your Domino administrator or data science team for assistance with launcher configuration or advanced use cases.

**Version**: 1.0.0 | **Last Updated**: November 2024
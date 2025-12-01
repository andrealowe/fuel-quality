# ✅ Simplified Launcher Configuration (Auto Target Selection)

This is the **simplified** launcher configuration where prediction targets are automatically selected based on data source.

## 🎯 **Automatic Target Selection**

The launcher now intelligently selects the best prediction target based on your data type:

- **Process Sensors** → `fuel_quality_score`, `cetane_number`, `sulfur_content`
- **Operation Logs** → `estimated_quality_score`, `quality_indicator` 
- **Equipment Photos** → `equipment_health`, `condition_score`
- **Multi-Modal** → `fuel_quality_score`, `overall_performance`

## 📋 **Simplified JSON Configuration**

```json
{
  "name" : "AutoML Fuel Quality Predictor",
  "description" : "Self-service AutoML training for fuel quality prediction:\n      - Numerical Data: CSV files with sensor/process data\n      - Text Data: Operation logs and quality reports  \n      - Image Data: Equipment photos and fuel sample images\n      - Multi-Modal: Combination of data types\n\nPrediction targets are automatically selected based on data type.",
  "command" : "python src/launchers/automl_fuel_quality_launcher.py --data_source ${data_source} --training_intensity ${training_intensity} --business_priority ${business_priority} --data_file ${data_file} --data_quality_check ${data_quality_check}",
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

## 🚀 **Benefits of Auto Target Selection**

### **For Oil & Gas Experts:**
- ✅ **No ML knowledge required** - system picks the right target automatically
- ✅ **Simplified interface** - one less parameter to worry about
- ✅ **Smart defaults** - targets are picked based on industry best practices
- ✅ **Always relevant** - targets match the type of data being analyzed

### **Target Selection Logic:**

**Process Sensors (CSV)**:
1. `fuel_quality_score` → Overall fuel quality rating
2. `cetane_number` → Combustion quality metric
3. `sulfur_content` → Environmental compliance
4. `viscosity_cst` → Physical properties

**Operation Logs (Text)**:
1. `estimated_quality_score` → Quality derived from text analysis
2. `process_efficiency` → Operational performance metrics  
3. `quality_indicator` → Text-based quality flags

**Equipment Photos (Images)**:
1. `equipment_health` → Equipment condition assessment
2. `condition_score` → Visual condition rating
3. `maintenance_score` → Maintenance need indicator

**Multi-Modal (Combined)**:
1. `fuel_quality_score` → Primary fuel quality metric
2. `overall_performance` → Combined performance indicator
3. `equipment_health` → Equipment status

## 📋 **Simplified Parameter Choices**

### **For CSV Files (Process Sensors):**
- **data_source**: `process_sensors` 
- **target**: `fuel_quality_score` (auto-selected)
- **files**: `refinery_sensors_sample1.csv`, `distillation_unit_sample2.csv`, `process_optimization_sample3.csv`

### **For Text Files (Operation Logs):**
- **data_source**: `operation_logs`
- **target**: `estimated_quality_score` (auto-selected) 
- **files**: `operations_log_sample1.txt`, `quality_inspection_sample2.txt`, `maintenance_log_sample3.txt`

### **For Image Files (Equipment Photos):**
- **data_source**: `equipment_photos`
- **target**: `equipment_health` (auto-selected)
- **files**: `fuel_sample_image1.txt`, `equipment_photo2.txt`, `control_panel_image3.txt`

### **For Demo (No Upload):**
- **data_source**: `process_sensors`
- **target**: `fuel_quality_score` (auto-selected from synthetic data)
- **training_intensity**: `quick_demo`
- **business_priority**: `speed`

## 🔄 **Key Changes Made:**

1. ✅ **Removed `prediction_targets` parameter** from JSON and script
2. ✅ **Added intelligent target selection** based on data source
3. ✅ **Updated command** to remove `${prediction_targets}`
4. ✅ **Enhanced user experience** - experts only need to specify data type
5. ✅ **Added fallback logic** for unknown column names

## ✨ **User Experience Improvements:**

**Before** (5 parameters):
- Data source ✓
- Prediction targets ❌ (confusing for non-ML users)
- Training intensity ✓ 
- Business priority ✓
- Data upload ✓

**After** (4 parameters):
- Data source ✓ (determines target automatically)
- Training intensity ✓
- Business priority ✓  
- Data upload ✓

This makes the launcher much more accessible for oil & gas domain experts! 🎯
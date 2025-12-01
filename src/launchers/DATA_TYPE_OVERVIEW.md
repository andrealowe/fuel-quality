# 📊 AutoML Launcher Data Type Overview

This document explains what each data type should generate when used with the AutoML Fuel Quality Predictor launcher.

## 🔧 **Key Issue with Example Files**

**Problem**: The example files are too small for AutoML training (12-25 samples), which causes "insufficient data" warnings.

**Solution**: Leave the data file upload **empty** to use synthetic data generators, which create sufficient samples for proper AutoML training.

---

## 📈 **Data Type Outputs**

### 1. **Process Sensors** (CSV Numerical Data)

**📁 Data Generated:**
- **Samples**: 500 synthetic samples
- **Features**: 6 input features + 1 target
  - `temperature` (°C) - Reactor temperature
  - `pressure` (bar) - Operating pressure  
  - `flow_rate` (m³/h) - Feed flow rate
  - `catalyst_age` (days) - Catalyst age
  - `feedstock_api` (°API) - Feed quality
  - `sulfur_content_feed` (ppm) - Feed sulfur content

**🎯 Target Selected:** `fuel_quality_score` (0-100 scale)

**🤖 AutoML Results:**
- **Models Trained**: 9 algorithms (LightGBM, XGBoost, Random Forest, CatBoost, etc.)
- **Best Model**: WeightedEnsemble_L2 
- **Performance**: R² ≈ 0.69, RMSE ≈ 2.6
- **Training Time**: ~10-12 seconds (quick mode)
- **Features Used**: All 6 input features are meaningful

**📋 Business Value:**
- Predicts overall fuel quality from process conditions
- Identifies which process parameters most impact quality
- Enables real-time quality monitoring

---

### 2. **Operation Logs** (Text Data)

**📁 Data Generated:**
- **Samples**: 200 synthetic text entries
- **Features**: 6 derived features + 1 target
  - `entry_id` - Log entry identifier
  - `text_content` - Actual log text (processed by AutoGluon NLP)
  - `word_count` - Number of words
  - `char_count` - Character count
  - `exclamation_count` - Urgency indicator
  - `question_count` - Uncertainty indicator (often dropped)

**🎯 Target Selected:** `estimated_quality_score` (0-100 scale)

**🤖 AutoML Results:**
- **Models Trained**: 9 algorithms with text processing
- **Best Model**: WeightedEnsemble_L2 (XGBoost + CatBoost)
- **Performance**: R² ≈ 0.90, RMSE ≈ 4.9
- **Training Time**: ~9-10 seconds (quick mode)
- **Text Processing**: AutoGluon automatically extracts text features (ngrams, special chars)

**📋 Business Value:**
- Predicts quality issues from operation logs
- Identifies language patterns that indicate problems
- Enables automated log analysis for quality alerts

---

### 3. **Equipment Photos** (Image Metadata)

**📁 Data Generated:**
- **Samples**: 150 synthetic image analysis results
- **Features**: 6 image analysis metrics + 1 target
  - `image_id` - Image identifier
  - `brightness_avg` - Average brightness (0-255)
  - `contrast_score` - Image contrast (0-1)
  - `color_variance` - Color distribution
  - `edge_density` - Edge detection metric
  - `blur_metric` - Image sharpness

**🎯 Target Selected:** `image_quality_score` (0-100 scale)

**🤖 AutoML Results:**
- **Models Trained**: 9 algorithms
- **Best Model**: WeightedEnsemble_L2 (NeuralNet + ExtraTrees)
- **Performance**: R² ≈ 0.76, RMSE ≈ 6.9
- **Training Time**: ~6-8 seconds (quick mode)
- **Features Used**: Image brightness and blur are most predictive

**📋 Business Value:**
- Assesses equipment condition from photos
- Automates visual inspection quality scoring
- Enables remote equipment monitoring

---

### 4. **Multi-Modal** (Combined Data Types)

**📁 Data Generated:**
- **Samples**: 100 synthetic combined samples
- **Features**: 7 mixed features + 1 target
  - `temperature`, `pressure`, `flow_rate` (from sensors)
  - `log_word_count`, `log_quality_indicator` (from text)
  - `image_brightness`, `image_quality` (from images)

**🎯 Target Selected:** `fuel_quality_score` (0-100 scale)

**🤖 AutoML Results:**
- **Models Trained**: 9 algorithms handling mixed data types
- **Best Model**: WeightedEnsemble_L2
- **Performance**: Similar to process sensors
- **Training Time**: ~8-10 seconds (quick mode)
- **Feature Integration**: AutoGluon handles different data types automatically

**📋 Business Value:**
- Combines all data sources for comprehensive quality prediction
- Leverages complementary information from sensors, logs, and images
- Provides most robust quality assessment

---

## ⚠️ **Why Example Files Don't Train Models**

| File Type | Example Size | Required Minimum | Result |
|-----------|-------------|------------------|---------|
| **CSV Files** | 20-25 rows | 50+ rows | ❌ Insufficient data warning |
| **Text Files** | 12 entries | 50+ entries | ❌ Insufficient data warning |
| **Image Files** | 3 metadata files | 50+ files | ❌ Insufficient data warning |

**🔧 Fix**: Don't upload files → Use synthetic data generators (sufficient samples)

---

## 🚀 **Recommended Usage Patterns**

### **For Demonstrations:**
```bash
# Don't upload any files - use synthetic data
Data Source: process_sensors
Training Intensity: quick  
Business Priority: speed
Data File: [Leave Empty]
Data Quality Check: ✓
```
**Result**: Fast demo with working AutoML models

### **For Production with Real Data:**
```bash  
# Upload large CSV files (100+ rows)
Data Source: process_sensors
Training Intensity: standard_training
Business Priority: accuracy  
Data File: [Upload large CSV]
Data Quality Check: ✓
```
**Result**: Production-quality models

### **For Text Analysis:**
```bash
# Use synthetic text data for demo
Data Source: operation_logs  
Training Intensity: quick
Business Priority: interpretability
Data File: [Leave Empty] 
Data Quality Check: ✓
```
**Result**: NLP-based quality prediction

---

## 📋 **Summary: What Each Type Predicts**

| Data Type | Predicts | From | Business Use Case |
|-----------|----------|------|-------------------|
| **Process Sensors** | `fuel_quality_score` | Sensor readings | Real-time quality monitoring |
| **Operation Logs** | `estimated_quality_score` | Text analysis | Automated log analysis |  
| **Equipment Photos** | `image_quality_score` | Image analysis | Visual equipment inspection |
| **Multi-Modal** | `fuel_quality_score` | Combined data | Comprehensive quality assessment |

**🎯 Key Insight**: For successful AutoML training, either upload large datasets (100+ samples) or use the synthetic data generators by leaving the file upload empty.
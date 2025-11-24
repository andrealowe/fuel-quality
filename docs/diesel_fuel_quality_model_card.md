# Diesel Fuel Quality Prediction Model

## Model Overview

**Model Name**: Diesel Fuel Quality Multi-AutoML Champion  
**Model Type**: Multi-Output Regression  
**Framework**: Automatically selected best performing framework from comprehensive comparison  
**Version**: 1.0  
**Date Created**: Generated via automated multi-AutoML pipeline  

## Business Problem

This model predicts eight critical diesel fuel quality parameters from refinery process inputs, enabling real-time quality control and process optimization in petroleum refining operations.

## Model Description

### Architecture
- **Problem Type**: Multi-output regression predicting 8 quality parameters
- **Training Approach**: Automated selection from 4 frameworks (AutoGluon, FLAML, H2O AutoML, Traditional ML)
- **Selection Criteria**: Weighted performance across all targets with emphasis on validation accuracy
- **Input Features**: 15 refinery process parameters including crude properties, distillation conditions, and hydrotreating parameters

### Target Variables
1. **Cetane Number** - Combustion quality indicator (dimensionless, target: >40)
2. **Sulfur Content** - Environmental compliance metric (ppm, target: <15 for ULSD)
3. **Kinematic Viscosity** - Flow characteristics (mm²/s, range: 1.9-4.1)
4. **Flash Point** - Safety parameter (°C, minimum: 52)
5. **Cloud Point** - Cold weather performance (°C)
6. **Aromatic Content** - Composition metric (% volume, maximum: 35)
7. **Density** - Physical property (g/cm³, range: 0.82-0.876)
8. **Quality Score** - Composite quality metric (0-100)

### Input Features
- **Crude Oil Properties**: API gravity, sulfur content, nitrogen content, total acid number
- **Distillation Parameters**: Top, middle, bottom temperatures, pressure, feed rate, reflux ratio  
- **Hydrotreating Conditions**: Temperature, pressure, hydrogen ratio, LHSV, catalyst age

## Performance Metrics

### Model Selection Process
- **Frameworks Evaluated**: AutoGluon, FLAML, H2O AutoML, Traditional ML with Optuna optimization
- **Primary Metric**: Weighted R² across all targets (70% validation, 30% test performance)
- **Secondary Metrics**: RMSE, MAE, consistency score, training efficiency
- **Validation Method**: 70/15/15 train/validation/test split with temporal ordering

### Expected Performance
- **Validation Accuracy**: R² > 0.85 across quality parameters
- **Prediction Latency**: <100ms for single sample
- **Compliance Accuracy**: >95% for ASTM D975 specification compliance

## Training Data

### Dataset Characteristics
- **Source**: Synthetic petroleum refinery process data
- **Size**: 8,000 samples with 5,600 training samples
- **Time Range**: Representative of typical refinery operations
- **Data Quality**: Comprehensive validation with quality scores >95%
- **Feature Engineering**: Automated feature selection and preprocessing

### Data Lineage
- **Generation**: Realistic process simulation based on industry standards
- **Validation**: Statistical consistency checks and domain expert review
- **Preprocessing**: Standardization, outlier detection, correlation analysis

## Model Validation

### Testing Strategy
- **Holdout Testing**: 15% reserved test set for final evaluation
- **Cross-Framework Comparison**: Systematic evaluation across multiple AutoML approaches
- **Compliance Testing**: ASTM D975 specification adherence validation
- **Robustness Testing**: Performance under varied operating conditions

### Quality Assurance
- **Automated Selection**: Best framework chosen based on comprehensive metrics
- **Performance Monitoring**: Drift detection and quality degradation alerts
- **Ground Truth Validation**: Laboratory result comparison capability

## Deployment Specifications

### Infrastructure Requirements
- **Runtime Environment**: Python 3.10+ with trained model artifacts
- **Memory Requirements**: <2GB RAM for model serving
- **CPU Requirements**: Standard compute, optimized for inference speed
- **Dependencies**: Framework-specific libraries (loaded dynamically)

### API Interface
- **Input Format**: JSON with 15 process parameters
- **Output Format**: JSON with 8 quality predictions, confidence scores, and compliance flags
- **Authentication**: Configurable token-based authentication
- **Monitoring**: Automated prediction logging for drift detection

## Usage Guidelines

### Recommended Applications
- **Real-time Process Control**: Continuous quality monitoring during production
- **Process Optimization**: Parameter tuning for quality improvement
- **Compliance Monitoring**: ASTM D975 specification verification
- **Predictive Maintenance**: Early detection of quality degradation

### Limitations
- **Scope**: Designed for conventional diesel fuel production processes
- **Operating Range**: Validated within typical refinery parameter ranges
- **Update Frequency**: Requires periodic retraining with new process data
- **Accuracy**: Performance may degrade outside training data distribution

### Model Governance
- **Monitoring**: Automated drift detection and performance tracking
- **Maintenance**: Quarterly model performance reviews recommended
- **Updates**: Retraining triggered by performance degradation or data drift
- **Compliance**: ASTM D975 standards compliance built into evaluation criteria

## Technical Specifications

### Model Artifacts
- **Champion Model**: Best performing framework-specific model files
- **Feature Preprocessing**: Standardization scalers for input normalization
- **Metadata**: Feature importance, target ranges, and validation metrics
- **Documentation**: Comprehensive training logs and performance analysis

### Integration
- **MLflow Tracking**: Complete experiment lineage and artifact management
- **Model Registry**: Versioned model deployment with metadata tags
- **Monitoring Integration**: Domino Model Monitor for production oversight
- **API Deployment**: Scalable REST endpoint for real-time predictions

## Contact Information

**Model Development Team**: Multi-AutoML Pipeline  
**Deployment Platform**: Domino Data Lab  
**Documentation Date**: Generated automatically during model training  
**Review Schedule**: Quarterly performance assessment recommended

---

*This model card was generated as part of an automated multi-AutoML pipeline designed to ensure optimal model selection and comprehensive documentation for production deployment.*
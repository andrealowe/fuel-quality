# Diesel Fuel Quality Multi-AutoML Flow

## Overview

This directory contains a comprehensive Domino Flow implementation for comparing multiple AutoML approaches on diesel fuel quality prediction. The Flow demonstrates best practices for MLOps pipelines with automated model selection and registry.

## Architecture

### Flow Structure
```
diesel_fuel_quality_automl_flow()
├── 1️⃣ data_preparation_task()           [Sequential]
├── 2️⃣ parallel_training_tasks()          [Parallel - 4 tasks]
│   ├── autogluon_training_task()
│   ├── flaml_training_task()
│   ├── h2o_training_task()
│   └── traditional_training_task()
└── 3️⃣ model_comparison_task()            [Sequential]
    └── champion_registration()
```

### MLflow Experiment Hierarchy
- **Parent Experiment**: `diesel_fuel_quality_automl_comparison`
- **Parent Runs**: One per framework (AutoGluon, FLAML, H2O, Traditional)
- **Child Runs**: Individual configuration tests within each framework
- **Comparison Run**: Final model comparison and champion selection

## Components

### 1. Data Preparation (`data_preparation.py`)
**Purpose**: Validates and prepares the 8,000-sample diesel fuel quality dataset

**Outputs**:
- `train_data.parquet` - Training dataset (70%)
- `validation_data.parquet` - Validation dataset (15%)  
- `test_data.parquet` - Test dataset (15%)
- `feature_metadata.json` - Feature definitions and statistics
- `preparation_summary.json` - Data quality report

**Key Features**:
- Comprehensive data quality validation
- Standardized train/validation/test splits
- Feature engineering metadata generation
- ASTM D975 compliance checking

### 2. AutoGluon Training (`autogluon_training.py`)
**Purpose**: Trains AutoGluon Tabular models with multiple presets

**Configurations Tested**:
- `best_quality_300s` - Best quality preset, 5-minute limit
- `best_quality_600s` - Best quality preset, 10-minute limit  
- `high_quality_300s` - High quality preset, 5-minute limit
- `high_quality_600s` - High quality preset, 10-minute limit
- `medium_quality_180s` - Medium quality preset, 3-minute limit

**Features**:
- Multi-output regression for all 8 fuel quality parameters
- Automated ensemble model creation
- Comprehensive model evaluation and artifact storage

### 3. FLAML Training (`flaml_training.py`)
**Purpose**: Trains FLAML AutoML models with Bayesian optimization

**Configurations Tested**:
- `flaml_rf_300s` - Random Forest optimization (5 min)
- `flaml_xgboost_300s` - XGBoost optimization (5 min)
- `flaml_lgbm_300s` - LightGBM optimization (5 min)
- `flaml_extra_trees_180s` - ExtraTrees optimization (3 min)
- `flaml_multi_600s` - All estimators (10 min total)

**Features**:
- Optuna-based hyperparameter optimization
- Multi-estimator evaluation and selection
- Efficient resource utilization

### 4. H2O Training (`h2o_training.py`)
**Purpose**: Trains H2O AutoML models with full algorithm suite

**Configurations Tested**:
- `h2o_fast_10min` - 15 models, 10-minute runtime
- `h2o_balanced_15min` - 25 models, 15-minute runtime
- `h2o_thorough_20min` - 40 models, 20-minute runtime

**Features**:
- Full H2O algorithm suite (GBM, RF, XGBoost, GLM, Deep Learning)
- Automated leaderboard generation
- Stacked ensemble creation

### 5. Traditional ML Training (`traditional_training.py`)
**Purpose**: Baseline traditional ML with manual hyperparameter tuning

**Configurations Tested**:
- `random_forest_tuned` - Random Forest + Optuna (100 trials)
- `xgboost_tuned` - XGBoost + Optuna (100 trials)
- `lightgbm_tuned` - LightGBM + Optuna (100 trials)
- `svr_tuned` - Support Vector Regression + Optuna (50 trials)

**Features**:
- Manual feature engineering and selection
- Optuna hyperparameter optimization
- Serves as baseline comparison

### 6. Model Comparison (`model_comparison.py`)
**Purpose**: Comprehensive model comparison and champion selection

**Comparison Methodology**:
- **Multi-objective optimization** with weighted criteria:
  - Weighted R² (50%) - Primary accuracy metric
  - Consistency Score (20%) - Performance stability
  - Training Efficiency (20%) - Time efficiency
  - Complexity Penalty (10%) - Simplicity preference
- **Statistical significance testing** (t-tests)
- **Champion model registration** in MLflow Model Registry

**Outputs**:
- Comprehensive comparison report with rankings
- Executive summary for stakeholders
- Champion model registered for production
- Performance gap analysis and recommendations

## Usage

### Prerequisites
```bash
# Install required dependencies
pip install -r requirements.txt

# Ensure MLflow is running
mlflow server --host 0.0.0.0 --port 8768
```

### Running the Complete Flow

#### Option 1: Via Domino Flows UI
1. Register the Flow in Domino
2. Launch via the Flows interface
3. Monitor progress through the Domino UI

#### Option 2: Via Flyte CLI
```bash
# Run complete pipeline
pyflyte run src/flows/diesel_fuel_quality_automl_flow.py diesel_fuel_quality_automl_workflow

# Test individual components
pyflyte run src/flows/diesel_fuel_quality_automl_flow.py test_data_preparation_workflow
pyflyte run src/flows/diesel_fuel_quality_automl_flow.py test_single_training_workflow --framework autogluon
```

#### Option 3: Standalone Execution
```bash
# Run tasks individually for testing
python src/flows/data_preparation.py
python src/flows/autogluon_training.py
python src/flows/flaml_training.py
python src/flows/h2o_training.py
python src/flows/traditional_training.py
python src/flows/model_comparison.py
```

### Expected Runtime
- **Total Runtime**: 45-60 minutes end-to-end
- **Data Preparation**: 2-3 minutes
- **Parallel Training**: 20-25 minutes (runs simultaneously)
- **Model Comparison**: 5-10 minutes

### Resource Requirements
- **CPU**: 4+ cores recommended for parallel training
- **Memory**: 8GB+ RAM for H2O and AutoGluon
- **Storage**: 2GB+ for artifacts and models

## Outputs and Artifacts

### MLflow Experiment
- Navigate to `http://localhost:8768`
- Experiment: `diesel_fuel_quality_automl_comparison`
- Complete run hierarchy with all metrics and artifacts

### Local Artifacts
```
/mnt/artifacts/flows/
├── data_preparation/
│   ├── train_dataset.parquet
│   ├── validation_dataset.parquet
│   ├── test_dataset.parquet
│   ├── feature_metadata.json
│   └── data_quality_report.json
├── autogluon_training/
│   ├── [config]_results.json
│   └── [config]_models/
├── flaml_training/
│   ├── [config]_results.json
│   └── [config]_models/
├── h2o_training/
│   ├── [config]_results.json
│   └── [config]_models/
├── traditional_training/
│   ├── [config]_results.json
│   └── [config]_models/
└── model_comparison/
    ├── comparison_report.json
    ├── comparison_summary.csv
    └── executive_summary.json
```

### Model Registry
- **Model Name**: `diesel_fuel_quality_champion`
- **Stage**: Production
- **Metadata**: Complete lineage and performance metrics
- **Access**: Via MLflow Model Registry UI

## Monitoring and Debugging

### Flow Execution Status
```python
# Check Flow execution status
from src.flows.flow_utils import MLflowManager

mlflow_mgr = MLflowManager()
# Check recent runs in experiment
```

### Common Issues and Solutions

1. **H2O Cluster Issues**
   - Ensure sufficient memory allocation
   - Check for port conflicts
   - Restart H2O cluster if needed

2. **AutoGluon FastAI Errors**
   - Install: `pip install autogluon.tabular[fastai]`
   - Or modify configuration to exclude FastAI models

3. **MLflow Connection Issues**
   - Verify MLflow server is running on port 8768
   - Check firewall and network settings

4. **Memory Issues**
   - Reduce model training time limits
   - Decrease max_models for H2O configurations
   - Use smaller dataset for testing

### Performance Tuning
- Adjust time budgets in configuration files
- Modify parallel execution settings
- Customize comparison weights in `model_comparison.py`

## Customization

### Adding New AutoML Frameworks
1. Create new training task file following the pattern
2. Implement the standard interface with FlowIOManager
3. Add to main Flow definition
4. Update model comparison logic

### Modifying Comparison Criteria
Edit weights in `model_comparison.py`:
```python
self.comparison_weights = {
    'weighted_r2': 0.6,           # Increase accuracy weight
    'consistency_score': 0.2,
    'training_efficiency': 0.1,   # Decrease efficiency weight
    'complexity_penalty': 0.1
}
```

### Custom Feature Engineering
Modify `_perform_feature_engineering()` in `traditional_training.py` to add domain-specific features.

## Best Practices

1. **Resource Management**: Monitor CPU and memory usage during parallel training
2. **Artifact Management**: Regularly clean up old experiment artifacts
3. **Version Control**: Tag important Flow executions for reproducibility
4. **Model Governance**: Review champion model selection criteria regularly
5. **Documentation**: Update configuration comments when modifying parameters

## Integration with Domino

This Flow is designed for seamless integration with Domino Data Lab:

- **Domino Apps**: Deploy champion model as Domino App
- **Domino Model APIs**: Serve champion model as REST API
- **Domino Datasets**: Use Domino Datasets for large-scale data
- **Domino Jobs**: Schedule Flow execution as Domino Job
- **Domino Launchers**: Create self-service model training interface

## Support

For questions or issues:
1. Check MLflow experiment logs
2. Review individual task execution logs
3. Verify data quality reports
4. Check model comparison recommendations

The Flow includes comprehensive error handling and logging for troubleshooting.
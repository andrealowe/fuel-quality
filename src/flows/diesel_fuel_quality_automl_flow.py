#!/usr/bin/env python3
"""
Diesel Fuel Quality Multi-AutoML Flow - Main Flow Definition

This is the main Domino Flow that orchestrates the complete multi-AutoML pipeline:

1. Data Preparation - Validates and prepares the diesel fuel quality dataset
2. Parallel Training - Trains 4 different approaches in parallel:
   - AutoGluon Tabular (multiple presets)
   - FLAML AutoML (multiple estimators)
   - H2O AutoML (multiple configurations)  
   - Traditional ML (manual hyperparameter tuning)
3. Model Comparison - Compares all approaches and selects champion
4. Model Registry - Registers champion model for production deployment

The Flow creates a comprehensive MLflow experiment with hierarchical parent-child runs
for complete lineage tracking and model governance.

Usage:
    pyflyte run diesel_fuel_quality_automl_flow.py diesel_fuel_quality_automl_workflow

Or via Domino Flows UI after registration.
"""

import sys
from flytekit import workflow, task
from flytekit.types.file import FlyteFile
from typing import Dict, Any, NamedTuple
from flytekitplugins.domino.task import DominoJobConfig, DominoJobTask

# Add project path for imports
sys.path.insert(0, '/mnt/code')

# Define output types for Flow tasks
class DataPreparationOutput(NamedTuple):
    """Output from data preparation task"""
    preparation_summary: FlyteFile
    train_data: FlyteFile
    validation_data: FlyteFile
    test_data: FlyteFile
    feature_metadata: FlyteFile

class TrainingOutput(NamedTuple):
    """Output from training tasks"""
    training_summary: FlyteFile

class ComparisonOutput(NamedTuple):
    """Output from model comparison task"""
    comparison_results: FlyteFile

@workflow
def diesel_fuel_quality_automl_workflow() -> ComparisonOutput:
    """
    Multi-AutoML Workflow for Diesel Fuel Quality Prediction
    
    This workflow demonstrates a comprehensive AutoML comparison approach by:
    1. Preparing standardized datasets for consistent evaluation
    2. Training multiple AutoML frameworks in parallel for efficiency
    3. Comparing results using multi-objective criteria
    4. Registering the champion model for production deployment
    
    Returns:
        ComparisonOutput: Final comparison results and champion model info
    """
    
    # ========================================
    # STEP 1: DATA PREPARATION (Sequential)
    # ========================================
    
    data_preparation_task = DominoJobTask(
        name="Data Preparation",
        domino_job_config=DominoJobConfig(
            Command="python src/flows/data_preparation.py --flow-mode"
        ),
        outputs={
            "preparation_summary": FlyteFile,
            "train_data": FlyteFile,
            "validation_data": FlyteFile,
            "test_data": FlyteFile,
            "feature_metadata": FlyteFile
        },
        use_latest=True,
        cache=True
    )
    
    # Execute data preparation
    data_result = data_preparation_task()
    
    # ========================================
    # STEP 2: PARALLEL TRAINING (4 Approaches)
    # ========================================
    
    # AutoGluon Training Task
    autogluon_training_task = DominoJobTask(
        name="AutoGluon Training",
        domino_job_config=DominoJobConfig(
            Command="python src/flows/autogluon_training.py --flow-mode"
        ),
        inputs={
            "train_data": FlyteFile,
            "validation_data": FlyteFile,
            "test_data": FlyteFile,
            "feature_metadata": FlyteFile
        },
        outputs={
            "training_summary": FlyteFile
        },
        use_latest=True,
        cache=True
    )
    
    # FLAML Training Task
    flaml_training_task = DominoJobTask(
        name="FLAML Training",
        domino_job_config=DominoJobConfig(
            Command="python src/flows/flaml_training.py --flow-mode"
        ),
        inputs={
            "train_data": FlyteFile,
            "validation_data": FlyteFile,
            "test_data": FlyteFile,
            "feature_metadata": FlyteFile
        },
        outputs={
            "training_summary": FlyteFile
        },
        use_latest=True,
        cache=True
    )
    
    # H2O AutoML Training Task
    h2o_training_task = DominoJobTask(
        name="H2O AutoML Training",
        domino_job_config=DominoJobConfig(
            Command="python src/flows/h2o_training.py --flow-mode"
        ),
        inputs={
            "train_data": FlyteFile,
            "validation_data": FlyteFile,
            "test_data": FlyteFile,
            "feature_metadata": FlyteFile
        },
        outputs={
            "training_summary": FlyteFile
        },
        use_latest=True,
        cache=True
    )
    
    # Traditional ML Training Task
    traditional_training_task = DominoJobTask(
        name="Traditional ML Training",
        domino_job_config=DominoJobConfig(
            Command="python src/flows/traditional_training.py --flow-mode"
        ),
        inputs={
            "train_data": FlyteFile,
            "validation_data": FlyteFile,
            "test_data": FlyteFile,
            "feature_metadata": FlyteFile
        },
        outputs={
            "training_summary": FlyteFile
        },
        use_latest=True,
        cache=True
    )
    
    # Execute all training tasks in parallel (they all depend on data_result)
    autogluon_result = autogluon_training_task(
        train_data=data_result.train_data,
        validation_data=data_result.validation_data,
        test_data=data_result.test_data,
        feature_metadata=data_result.feature_metadata
    )
    
    flaml_result = flaml_training_task(
        train_data=data_result.train_data,
        validation_data=data_result.validation_data,
        test_data=data_result.test_data,
        feature_metadata=data_result.feature_metadata
    )
    
    h2o_result = h2o_training_task(
        train_data=data_result.train_data,
        validation_data=data_result.validation_data,
        test_data=data_result.test_data,
        feature_metadata=data_result.feature_metadata
    )
    
    traditional_result = traditional_training_task(
        train_data=data_result.train_data,
        validation_data=data_result.validation_data,
        test_data=data_result.test_data,
        feature_metadata=data_result.feature_metadata
    )
    
    # ========================================
    # STEP 3: MODEL COMPARISON & REGISTRY (Sequential)
    # ========================================
    
    model_comparison_task = DominoJobTask(
        name="Model Comparison & Registry",
        domino_job_config=DominoJobConfig(
            Command="python src/flows/model_comparison.py --flow-mode"
        ),
        inputs={
            "autogluon_summary": FlyteFile,
            "flaml_summary": FlyteFile,
            "h2o_summary": FlyteFile,
            "traditional_summary": FlyteFile
        },
        outputs={
            "comparison_results": FlyteFile
        },
        use_latest=True
    )
    
    # Execute comparison (depends on all training outputs)
    comparison_result = model_comparison_task(
        autogluon_summary=autogluon_result.training_summary,
        flaml_summary=flaml_result.training_summary,
        h2o_summary=h2o_result.training_summary,
        traditional_summary=traditional_result.training_summary
    )
    
    # Return final comparison results
    return comparison_result

# Alternative workflow for testing individual components
@workflow
def test_data_preparation_workflow() -> DataPreparationOutput:
    """Test workflow for data preparation only"""
    
    data_preparation_task = DominoJobTask(
        name="Test Data Preparation",
        domino_job_config=DominoJobConfig(
            Command="python src/flows/data_preparation.py --flow-mode"
        ),
        outputs={
            "preparation_summary": FlyteFile,
            "train_data": FlyteFile,
            "validation_data": FlyteFile,
            "test_data": FlyteFile,
            "feature_metadata": FlyteFile
        },
        use_latest=True,
        cache=True
    )
    
    return data_preparation_task()

@workflow 
def test_single_training_workflow(framework: str = "autogluon") -> TrainingOutput:
    """Test workflow for a single training framework"""
    
    # Data preparation
    data_task = DominoJobTask(
        name="Data Preparation for Single Training",
        domino_job_config=DominoJobConfig(
            Command="python src/flows/data_preparation.py --flow-mode"
        ),
        outputs={
            "preparation_summary": FlyteFile,
            "train_data": FlyteFile,
            "validation_data": FlyteFile,
            "test_data": FlyteFile,
            "feature_metadata": FlyteFile
        },
        cache=True
    )
    
    data_result = data_task()
    
    # Training task based on framework
    if framework == "autogluon":
        training_command = "python src/flows/autogluon_training.py --flow-mode"
    elif framework == "flaml":
        training_command = "python src/flows/flaml_training.py --flow-mode"
    elif framework == "h2o":
        training_command = "python src/flows/h2o_training.py --flow-mode"
    elif framework == "traditional":
        training_command = "python src/flows/traditional_training.py --flow-mode"
    else:
        training_command = "python src/flows/autogluon_training.py --flow-mode"  # Default
    
    training_task = DominoJobTask(
        name=f"{framework.title()} Training Test",
        domino_job_config=DominoJobConfig(
            Command=training_command
        ),
        inputs={
            "train_data": FlyteFile,
            "validation_data": FlyteFile,
            "test_data": FlyteFile,
            "feature_metadata": FlyteFile
        },
        outputs={
            "training_summary": FlyteFile
        },
        cache=True
    )
    
    return training_task(
        train_data=data_result.train_data,
        validation_data=data_result.validation_data,
        test_data=data_result.test_data,
        feature_metadata=data_result.feature_metadata
    )

# Export the main workflow for Domino Flows
if __name__ == "__main__":
    print("Diesel Fuel Quality Multi-AutoML Flow")
    print("=" * 50)
    print()
    print("Available workflows:")
    print("1. diesel_fuel_quality_automl_workflow - Complete multi-AutoML pipeline")
    print("2. test_data_preparation_workflow - Test data preparation only")
    print("3. test_single_training_workflow - Test single framework training")
    print()
    print("Main workflow components:")
    print("- Data Preparation: Validates and prepares 8K diesel fuel samples")
    print("- AutoGluon Training: Multiple presets and time budgets")
    print("- FLAML Training: Multiple estimators with Optuna optimization")
    print("- H2O AutoML Training: Full algorithm suite with leaderboards")
    print("- Traditional Training: Manual ML with hyperparameter tuning")
    print("- Model Comparison: Multi-objective comparison and champion selection")
    print("- Model Registry: Champion model registration for production")
    print()
    print("MLflow Integration:")
    print("- Hierarchical experiment tracking with parent-child runs")
    print("- Comprehensive metric logging and artifact storage")
    print("- Model lineage and governance compliance")
    print()
    print("To run:")
    print("pyflyte run diesel_fuel_quality_automl_flow.py diesel_fuel_quality_automl_workflow")
    print()
    print("Expected runtime: 45-60 minutes end-to-end")
    print("Parallel execution: 4 training tasks run simultaneously")
    print("Champion selection: Multi-objective optimization with statistical testing")
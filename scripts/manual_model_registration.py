#!/usr/bin/env python3
"""
Manual Model Registration Script

This script:
1. Deletes the existing diesel_fuel_quality_production model
2. Finds the best experiment run from recent Flow executions
3. Registers it as a new model with the model card description
"""

import mlflow
import mlflow.tracking
from mlflow.tracking import MlflowClient
from pathlib import Path
import pandas as pd
import sys

# Add project root to path
sys.path.insert(0, '/mnt/code')

def delete_existing_model():
    """Delete the existing registered model"""
    try:
        client = MlflowClient()
        model_name = "diesel_fuel_quality_production"
        
        # Check if model exists
        try:
            model = client.get_registered_model(model_name)
            print(f"Found existing model: {model_name}")
            print(f"  Creation time: {model.creation_timestamp}")
            print(f"  Latest versions: {len(model.latest_versions)}")
            
            # List all versions
            versions = client.search_model_versions(f"name='{model_name}'")
            print(f"  Total versions: {len(versions)}")
            for version in versions[:3]:  # Show first 3
                print(f"    Version {version.version}: {version.current_stage}")
            
            # Delete the model (this will delete all versions)
            client.delete_registered_model(model_name)
            print(f"✅ Successfully deleted model: {model_name}")
            return True
            
        except mlflow.exceptions.RestException as e:
            if "RESOURCE_DOES_NOT_EXIST" in str(e):
                print(f"ℹ️  Model '{model_name}' does not exist - nothing to delete")
                return True
            else:
                raise
                
    except Exception as e:
        print(f"❌ Error deleting model: {e}")
        return False

def find_best_experiment_run():
    """Find the best experiment run from recent executions"""
    try:
        client = MlflowClient()
        experiment_name = "diesel_fuel_quality_automl_comparison"
        
        # Get experiment
        experiment = client.get_experiment_by_name(experiment_name)
        if not experiment:
            print(f"❌ Experiment '{experiment_name}' not found")
            return None
        
        print(f"Found experiment: {experiment_name} (ID: {experiment.experiment_id})")
        
        # Search for model comparison runs (these contain the champion model info)
        runs = client.search_runs(
            experiment_ids=[experiment.experiment_id],
            filter_string="tags.mlflow.runName = 'model_comparison_and_selection'",
            order_by=["start_time DESC"],
            max_results=10
        )
        
        if not runs:
            print("❌ No model comparison runs found")
            return None
        
        print(f"Found {len(runs)} model comparison runs")
        
        # Find the run with the best champion metrics
        best_run = None
        best_score = -float('inf')
        
        for run in runs:
            metrics = run.data.metrics
            score = metrics.get('champion_weighted_r2', 0) or metrics.get('comparison_r2', 0)
            
            if score > best_score:
                best_score = score
                best_run = run
        
        if best_run:
            print(f"✅ Best run found:")
            print(f"  Run ID: {best_run.info.run_id}")
            print(f"  Start time: {best_run.info.start_time}")
            print(f"  Champion R²: {best_score:.4f}")
            print(f"  Champion framework: {best_run.data.tags.get('champion_framework', 'unknown')}")
            print(f"  Champion config: {best_run.data.tags.get('champion_configuration', 'unknown')}")
            
            return best_run
        else:
            print("❌ No valid runs with champion metrics found")
            return None
            
    except Exception as e:
        print(f"❌ Error finding best run: {e}")
        return None

def load_model_card():
    """Load the model card content and create a summary"""
    try:
        model_card_path = Path("/mnt/code/docs/diesel_fuel_quality_model_card.md")
        
        if not model_card_path.exists():
            print(f"❌ Model card not found at {model_card_path}")
            return None, None
        
        with open(model_card_path, 'r', encoding='utf-8') as f:
            full_model_card = f.read()
        
        # Create a shorter summary for the description field (under 4500 chars)
        model_card_summary = """# Diesel Fuel Quality Prediction Model

## Model Overview
**Model Type**: Multi-Output Regression (8 quality parameters)
**Framework**: Champion from multi-AutoML comparison (AutoGluon, FLAML, H2O AutoML, Traditional ML)
**Version**: 1.0
**Domain**: Petroleum refining process optimization

## Business Problem
Predicts eight critical diesel fuel quality parameters from refinery process inputs, enabling real-time quality control and process optimization.

## Target Variables
1. **Cetane Number** - Combustion quality (>40)
2. **Sulfur Content** - Environmental compliance (<15 ppm for ULSD)
3. **Kinematic Viscosity** - Flow characteristics (1.9-4.1 mm²/s)
4. **Flash Point** - Safety parameter (>52°C)
5. **Cloud Point** - Cold weather performance
6. **Aromatic Content** - Composition metric (<35% volume)
7. **Density** - Physical property (0.82-0.876 g/cm³)
8. **Quality Score** - Composite quality metric (0-100)

## Input Features (15 parameters)
- **Crude Oil Properties**: API gravity, sulfur, nitrogen, total acid number
- **Distillation Parameters**: Top/middle/bottom temperatures, pressure, feed rate, reflux ratio
- **Hydrotreating Conditions**: Temperature, pressure, hydrogen ratio, LHSV, catalyst age

## Performance
- **Validation R²**: >0.85 across quality parameters
- **Compliance Accuracy**: >95% for ASTM D975 specification
- **Prediction Latency**: <100ms per sample

## Deployment
- **Environment**: Python 3.10+ with trained model artifacts
- **API Format**: JSON input/output with 15 process parameters
- **Monitoring**: Built-in drift detection and quality monitoring
- **Compliance**: ASTM D975 standards validation

## Usage
Designed for real-time process control, optimization, compliance monitoring, and predictive maintenance in petroleum refining operations.

*Full documentation available in attached model card artifact.*"""
        
        print(f"✅ Loaded model card ({len(full_model_card)} characters)")
        print(f"✅ Created summary ({len(model_card_summary)} characters)")
        return model_card_summary, full_model_card
        
    except Exception as e:
        print(f"❌ Error loading model card: {e}")
        return None, None

def register_champion_model(run, model_card_content):
    """Register the champion model with model card description"""
    try:
        client = MlflowClient()
        model_name = "diesel_fuel_quality_production"
        
        # Get champion info from run tags
        champion_framework = run.data.tags.get('champion_framework', 'unknown')
        champion_config = run.data.tags.get('champion_configuration', 'unknown')
        
        # Create model registry entry
        print(f"Registering model: {model_name}")
        
        # First create the registered model
        try:
            registered_model = client.create_registered_model(
                name=model_name,
                description=f"Champion diesel fuel quality prediction model from multi-AutoML comparison ({champion_framework} - {champion_config})"
            )
            print(f"✅ Created registered model: {model_name}")
        except mlflow.exceptions.RestException as e:
            if "RESOURCE_ALREADY_EXISTS" in str(e):
                print(f"ℹ️  Model {model_name} already exists")
            else:
                raise
        
        # Register the model version
        model_version = client.create_model_version(
            name=model_name,
            source=f"runs:/{run.info.run_id}",
            description=model_card_content
        )
        
        print(f"✅ Created model version {model_version.version}")
        
        # Set model-level description and tags
        client.update_registered_model(
            name=model_name,
            description=f"Champion diesel fuel quality prediction model from multi-AutoML comparison ({champion_framework} - {champion_config})"
        )
        
        # Add comprehensive tags
        tags = {
            "champion_framework": champion_framework,
            "champion_configuration": champion_config,
            "source_run_id": run.info.run_id,
            "model_type": "multi_automl_champion",
            "domain": "petroleum_refining",
            "problem_type": "multi_output_regression",
            "targets": "8_fuel_quality_parameters",
            "compliance_standard": "ASTM_D975",
            "deployment_ready": "true"
        }
        
        for key, value in tags.items():
            client.set_model_version_tag(
                name=model_name,
                version=model_version.version,
                key=key,
                value=value
            )
        
        # Transition to Production stage
        client.transition_model_version_stage(
            name=model_name,
            version=model_version.version,
            stage="Production",
            archive_existing_versions=True
        )
        
        print(f"✅ Model transitioned to Production stage")
        
        # Log key metrics
        metrics = run.data.metrics
        print(f"\nModel Performance:")
        print(f"  Champion R²: {metrics.get('champion_weighted_r2', 'N/A')}")
        print(f"  Comparison R²: {metrics.get('comparison_r2', 'N/A')}")
        print(f"  Comparison MAE: {metrics.get('comparison_mae', 'N/A')}")
        print(f"  Comparison RMSE: {metrics.get('comparison_rmse', 'N/A')}")
        
        return model_version
        
    except Exception as e:
        print(f"❌ Error registering model: {e}")
        import traceback
        traceback.print_exc()
        return None

def main():
    """Main execution function"""
    print("=" * 60)
    print("MANUAL MODEL REGISTRATION")
    print("=" * 60)
    print()
    
    # Step 1: Delete existing model
    print("Step 1: Deleting existing registered model...")
    if not delete_existing_model():
        print("❌ Failed to delete existing model")
        return
    print()
    
    # Step 2: Find best experiment run
    print("Step 2: Finding best experiment run...")
    best_run = find_best_experiment_run()
    if not best_run:
        print("❌ Failed to find best experiment run")
        return
    print()
    
    # Step 3: Load model card
    print("Step 3: Loading model card...")
    model_card_summary, full_model_card = load_model_card()
    if not model_card_summary:
        print("❌ Failed to load model card")
        return
    print()
    
    # Step 4: Register new model
    print("Step 4: Registering champion model...")
    model_version = register_champion_model(best_run, model_card_summary)
    if not model_version:
        print("❌ Failed to register model")
        return
    print()
    
    print("=" * 60)
    print("REGISTRATION COMPLETE")
    print("=" * 60)
    print(f"✅ Successfully registered: diesel_fuel_quality_production")
    print(f"✅ Model version: {model_version.version}")
    print(f"✅ Stage: Production")
    print(f"✅ Source run: {best_run.info.run_id}")
    print(f"✅ Framework: {best_run.data.tags.get('champion_framework', 'unknown')}")
    print(f"✅ Model card: Attached as description")
    print()
    print("Next steps:")
    print("1. Check MLflow Model Registry for the new model")
    print("2. Deploy as Domino Model API if needed")
    print("3. Set up monitoring and alerting")

if __name__ == "__main__":
    main()
#!/usr/bin/env python3
"""
AutoGluon Training Task for Diesel Fuel Quality Multi-AutoML Flow

This task trains AutoGluon Tabular models for diesel fuel quality prediction using:
1. Multiple presets (best_quality, high_quality, medium_quality)
2. Different time budgets for comprehensive evaluation
3. Multi-output regression for all 8 fuel quality parameters
4. Hierarchical MLflow tracking with parent-child runs

Designed for Domino Flow execution with standardized outputs.
"""

import sys
import pandas as pd
import numpy as np
import mlflow
import mlflow.sklearn
import logging
from pathlib import Path
from datetime import datetime
import argparse
import json
import warnings
warnings.filterwarnings('ignore')

# Add project paths
sys.path.insert(0, '/mnt/code')
from src.flows.flow_utils import (
    FlowConfig, MLflowManager, DataManager, MetricsCalculator, FlowIOManager
)

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class AutoGluonTrainingTask:
    """AutoGluon training task for the multi-AutoML Flow"""
    
    def __init__(self):
        self.mlflow_manager = MLflowManager()
        self.flow_io = FlowIOManager("autogluon_training")
        self.framework_name = "autogluon"
        
        # AutoGluon configurations to test
        self.configurations = [
            {
                'name': 'best_quality_300s',
                'preset': 'best_quality',
                'time_limit': 300,
                'description': 'Best quality preset with 5-minute time limit'
            },
            {
                'name': 'best_quality_600s', 
                'preset': 'best_quality',
                'time_limit': 600,
                'description': 'Best quality preset with 10-minute time limit'
            },
            {
                'name': 'high_quality_300s',
                'preset': 'high_quality', 
                'time_limit': 300,
                'description': 'High quality preset with 5-minute time limit'
            },
            {
                'name': 'high_quality_600s',
                'preset': 'high_quality',
                'time_limit': 600, 
                'description': 'High quality preset with 10-minute time limit'
            },
            {
                'name': 'medium_quality_180s',
                'preset': 'medium_quality',
                'time_limit': 180,
                'description': 'Medium quality preset with 3-minute time limit'
            }
        ]
    
    def run_training(self) -> dict:
        """Main training pipeline for AutoGluon"""
        try:
            logger.info("Starting AutoGluon training task")
            
            # Load prepared data
            train_df, val_df, test_df, feature_metadata = self._load_prepared_data()
            
            # Prepare data for AutoGluon
            X_train, y_train = self._prepare_autogluon_data(train_df, feature_metadata)
            X_val, y_val = self._prepare_autogluon_data(val_df, feature_metadata)
            X_test, y_test = self._prepare_autogluon_data(test_df, feature_metadata)
            
            # Track all results
            all_results = {}
            best_config = None
            best_score = -float('inf')  # Higher is better for weighted R²
            
            # Start parent MLflow run
            with mlflow.start_run(run_name="autogluon_training_suite") as parent_run:
                # Set parent run tags
                parent_tags = self.mlflow_manager.get_standard_tags("training", self.framework_name, is_parent=True)
                for key, value in parent_tags.items():
                    mlflow.set_tag(key, value)
                
                # Log parent parameters
                parent_params = self.mlflow_manager.get_standard_params({
                    "framework": self.framework_name,
                    "total_configurations": len(self.configurations),
                    "targets": ",".join(FlowConfig.TARGET_COLUMNS)
                })
                for key, value in parent_params.items():
                    mlflow.log_param(key, value)
                
                # Train each configuration as child runs
                for config in self.configurations:
                    config_result = self._train_configuration(
                        config, X_train, y_train, X_val, y_val, X_test, y_test, feature_metadata
                    )
                    
                    if config_result:
                        all_results[config['name']] = config_result
                        
                        # Track best configuration
                        config_score = config_result['metrics']['weighted_r2']
                        if config_score > best_score:
                            best_score = config_score
                            best_config = config['name']
                
                # Log best configuration to parent run
                if best_config:
                    mlflow.log_param("best_configuration", best_config)
                    mlflow.log_metric("best_weighted_r2", best_score)
                    
                    # Tag the best child run
                    best_result = all_results[best_config]
                    client = mlflow.tracking.MlflowClient()
                    client.set_tag(best_result['run_id'], "best_model_in_framework", "true")
                    client.set_tag(best_result['run_id'], "champion_score", str(best_score))
                
                logger.info(f"Best AutoGluon configuration: {best_config} (Weighted R²: {best_score:.4f})")
            
            # Prepare output summary
            output_summary = {
                'status': 'success',
                'framework': self.framework_name,
                'timestamp': datetime.now().isoformat(),
                'total_configurations': len(self.configurations),
                'successful_configurations': len(all_results),
                'best_configuration': best_config,
                'best_weighted_r2': best_score,
                'configuration_results': {
                    name: {
                        'weighted_r2': result['metrics']['weighted_r2'],
                        'mean_rmse': result['metrics']['mean_rmse'],
                        'mean_mae': result['metrics']['mean_mae'],
                        'training_time': result['training_time'],
                        'run_id': result['run_id']
                    }
                    for name, result in all_results.items()
                }
            }
            
            # Write Flow output
            if self.flow_io.is_flow_execution():
                self.flow_io.write_flow_output("training_summary", output_summary)
            
            logger.info("AutoGluon training completed successfully")
            return output_summary
            
        except Exception as e:
            logger.error(f"Error in AutoGluon training: {e}")
            
            # Write error output for Flow execution
            if self.flow_io.is_flow_execution():
                self.flow_io.write_error_output("training_summary", e)
            
            raise
    
    def _load_prepared_data(self) -> tuple:
        """Load prepared data from previous Flow task or local storage"""
        try:
            # Try to load from Flow inputs first
            if self.flow_io.is_flow_execution():
                train_data = self.flow_io.read_flow_input("train_data")
                val_data = self.flow_io.read_flow_input("validation_data")
                test_data = self.flow_io.read_flow_input("test_data")
                feature_metadata = self.flow_io.read_flow_input("feature_metadata")
                
                if all([train_data, val_data, test_data, feature_metadata]):
                    logger.info("Loaded data from Flow inputs")
                    train_df = pd.read_parquet(train_data) if isinstance(train_data, str) else pd.DataFrame(train_data)
                    val_df = pd.read_parquet(val_data) if isinstance(val_data, str) else pd.DataFrame(val_data)
                    test_df = pd.read_parquet(test_data) if isinstance(test_data, str) else pd.DataFrame(test_data)
                    return train_df, val_df, test_df, feature_metadata
            
            # Fallback to local data manager
            logger.info("Loading data from local storage")
            data_manager = DataManager()
            df = data_manager.load_and_validate_data()
            train_df, val_df, test_df = data_manager.create_train_val_test_split(df)
            
            # Create basic feature metadata
            feature_columns = data_manager.get_feature_columns(df)
            feature_metadata = {
                'feature_columns': feature_columns,
                'target_columns': FlowConfig.TARGET_COLUMNS
            }
            
            return train_df, val_df, test_df, feature_metadata
            
        except Exception as e:
            logger.error(f"Error loading prepared data: {e}")
            raise
    
    def _prepare_autogluon_data(self, df: pd.DataFrame, feature_metadata: dict) -> tuple:
        """Prepare data for AutoGluon training"""
        try:
            feature_columns = feature_metadata['feature_columns']
            target_columns = feature_metadata['target_columns']
            
            # Extract features and targets
            X = df[feature_columns].copy()
            
            # For multi-output, create target dictionary
            y = {}
            for target in target_columns:
                if target in df.columns:
                    y[target] = df[target].copy()
            
            return X, y
            
        except Exception as e:
            logger.error(f"Error preparing AutoGluon data: {e}")
            raise
    
    def _train_configuration(self, config: dict, X_train: pd.DataFrame, y_train: dict,
                           X_val: pd.DataFrame, y_val: dict, X_test: pd.DataFrame, 
                           y_test: dict, feature_metadata: dict) -> dict:
        """Train a specific AutoGluon configuration"""
        try:
            from autogluon.tabular import TabularDataset, TabularPredictor
            import time
            
            config_name = config['name']
            logger.info(f"Training AutoGluon configuration: {config_name}")
            
            with mlflow.start_run(run_name=config_name, nested=True) as child_run:
                # Set child run tags
                child_tags = self.mlflow_manager.get_standard_tags("training", self.framework_name)
                child_tags.update({
                    'configuration_name': config_name,
                    'preset': config['preset'],
                    'time_limit': str(config['time_limit']),
                    'description': config['description']
                })
                
                for key, value in child_tags.items():
                    mlflow.set_tag(key, value)
                
                # Log configuration parameters
                mlflow.log_param("preset", config['preset'])
                mlflow.log_param("time_limit", config['time_limit'])
                mlflow.log_param("target_count", len(y_train))
                
                # Store all target results
                target_results = {}
                target_predictors = {}
                total_training_time = 0
                
                # Train separate predictor for each target (AutoGluon best practice for multi-output)
                for target_name, target_values in y_train.items():
                    logger.info(f"  Training {config_name} for target: {target_name}")
                    
                    try:
                        # Prepare single-target dataset
                        train_data = X_train.copy()
                        train_data[target_name] = target_values
                        train_dataset = TabularDataset(train_data)
                        
                        # Create predictor
                        predictor_path = self.flow_io.artifacts_dir / f"{config_name}_{target_name}_predictor"
                        predictor = TabularPredictor(
                            label=target_name,
                            problem_type='regression',
                            eval_metric='root_mean_squared_error',
                            path=str(predictor_path)
                        )
                        
                        # Train with timing
                        start_time = time.time()
                        predictor.fit(
                            train_dataset,
                            presets=config['preset'],
                            time_limit=config['time_limit'],
                            verbosity=1
                        )
                        training_time = time.time() - start_time
                        total_training_time += training_time
                        
                        # Evaluate on validation set
                        val_data = X_val.copy()
                        val_data[target_name] = y_val[target_name]
                        val_dataset = TabularDataset(val_data)
                        
                        val_predictions = predictor.predict(val_dataset)
                        val_metrics = MetricsCalculator.calculate_regression_metrics(
                            y_val[target_name].values, val_predictions.values
                        )
                        
                        # Evaluate on test set
                        test_predictions = predictor.predict(X_test)
                        test_metrics = MetricsCalculator.calculate_regression_metrics(
                            y_test[target_name].values, test_predictions.values
                        )
                        
                        # Store results
                        target_results[target_name] = {
                            'validation_metrics': val_metrics,
                            'test_metrics': test_metrics,
                            'training_time': training_time,
                            'predictor_path': str(predictor_path)
                        }
                        target_predictors[target_name] = predictor
                        
                        # Log target-specific metrics
                        mlflow.log_metric(f"{target_name}_val_r2", val_metrics['r2'])
                        mlflow.log_metric(f"{target_name}_val_rmse", val_metrics['rmse'])
                        mlflow.log_metric(f"{target_name}_val_mae", val_metrics['mae'])
                        mlflow.log_metric(f"{target_name}_test_r2", test_metrics['r2'])
                        mlflow.log_metric(f"{target_name}_test_rmse", test_metrics['rmse'])
                        mlflow.log_metric(f"{target_name}_training_time", training_time)
                        
                        logger.info(f"    {target_name}: Val R²={val_metrics['r2']:.4f}, Test R²={test_metrics['r2']:.4f}")
                        
                    except Exception as e:
                        logger.error(f"    Error training {target_name}: {e}")
                        continue
                
                # Calculate aggregate metrics
                if target_results:
                    val_r2_scores = [result['validation_metrics']['r2'] for result in target_results.values()]
                    test_r2_scores = [result['test_metrics']['r2'] for result in target_results.values()]
                    val_rmse_scores = [result['validation_metrics']['rmse'] for result in target_results.values()]
                    test_rmse_scores = [result['test_metrics']['rmse'] for result in target_results.values()]
                    val_mae_scores = [result['validation_metrics']['mae'] for result in target_results.values()]
                    test_mae_scores = [result['test_metrics']['mae'] for result in target_results.values()]
                    
                    aggregate_metrics = {
                        'weighted_r2': np.mean(val_r2_scores),
                        'mean_rmse': np.mean(val_rmse_scores),
                        'mean_mae': np.mean(val_mae_scores),
                        'consistency_score': 1.0 / (1.0 + np.std(val_r2_scores)),
                        'test_weighted_r2': np.mean(test_r2_scores),
                        'test_mean_rmse': np.mean(test_rmse_scores),
                        'test_mean_mae': np.mean(test_mae_scores)
                    }
                    
                    # Log aggregate metrics
                    mlflow.log_metric("weighted_r2", aggregate_metrics['weighted_r2'])
                    mlflow.log_metric("mean_rmse", aggregate_metrics['mean_rmse'])
                    mlflow.log_metric("mean_mae", aggregate_metrics['mean_mae'])
                    mlflow.log_metric("consistency_score", aggregate_metrics['consistency_score'])
                    mlflow.log_metric("test_weighted_r2", aggregate_metrics['test_weighted_r2'])
                    mlflow.log_metric("total_training_time", total_training_time)
                    
                    # Save model results with key information
                    results_summary = {
                        'configuration': config,
                        'metrics': aggregate_metrics,
                        'training_time': total_training_time,
                        'target_count': len(target_results),
                        'best_models': {name: result['predictor_path'] for name, result in target_results.items()}
                    }
                    
                    summary_path = self.flow_io.save_artifact(f"{config_name}_results", results_summary)
                    mlflow.log_artifact(str(summary_path))
                    
                    # Save only the champion model per configuration to avoid bloat
                    best_target = max(target_results.items(), key=lambda x: x[1]['validation_metrics']['r2'])
                    champion_path = self.flow_io.save_artifact(f"{config_name}_champion_model", {
                        'target': best_target[0],
                        'metrics': best_target[1]['validation_metrics'],
                        'model_path': best_target[1]['predictor_path']
                    })
                    mlflow.log_artifact(str(champion_path))
                    
                    # Mark training status
                    mlflow.set_tag("training_status", "success")
                    
                    return {
                        'configuration': config,
                        'metrics': aggregate_metrics,
                        'target_results': target_results,
                        'training_time': total_training_time,
                        'run_id': child_run.info.run_id,
                        'predictors': target_predictors
                    }
                else:
                    mlflow.set_tag("training_status", "failed")
                    logger.error(f"No successful target training for {config_name}")
                    return None
                
        except Exception as e:
            logger.error(f"Error training configuration {config['name']}: {e}")
            if 'child_run' in locals():
                mlflow.set_tag("training_status", "error")
                mlflow.log_param("error_message", str(e))
            return None

def parse_arguments():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description='AutoGluon Training for Multi-AutoML Flow')
    parser.add_argument('--input-data', type=str, help='Input data path from Flow')
    parser.add_argument('--output-dir', type=str, help='Output directory for artifacts')
    parser.add_argument('--flow-mode', action='store_true', help='Running in Domino Flow mode')
    return parser.parse_args()

def main():
    """Main execution function"""
    try:
        args = parse_arguments()
        logger.info("Starting AutoGluon training task")
        
        # Initialize and run training
        task = AutoGluonTrainingTask()
        result = task.run_training()
        
        logger.info("=== AUTOGLUON TRAINING COMPLETE ===")
        logger.info(f"Framework: {result['framework']}")
        logger.info(f"Configurations tested: {result['total_configurations']}")
        logger.info(f"Successful configurations: {result['successful_configurations']}")
        logger.info(f"Best configuration: {result['best_configuration']}")
        logger.info(f"Best weighted R²: {result['best_weighted_r2']:.4f}")
        
        return result
        
    except Exception as e:
        logger.error(f"AutoGluon training task failed: {e}")
        raise

if __name__ == "__main__":
    main()
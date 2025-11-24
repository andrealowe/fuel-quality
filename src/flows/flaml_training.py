#!/usr/bin/env python3
"""
FLAML Training Task for Diesel Fuel Quality Multi-AutoML Flow

This task trains FLAML (Fast and Lightweight AutoML) models for diesel fuel quality prediction using:
1. Multiple estimators (Random Forest, XGBoost, LightGBM, ExtraTrees)
2. Bayesian optimization for hyperparameter tuning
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
import time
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

class FLAMLTrainingTask:
    """FLAML training task for the multi-AutoML Flow"""
    
    def __init__(self):
        self.mlflow_manager = MLflowManager()
        self.flow_io = FlowIOManager("flaml_training")
        self.framework_name = "flaml"
        
        # FLAML configurations to test
        self.configurations = [
            {
                'name': 'flaml_rf_300s',
                'estimator_list': ['rf'],
                'time_budget': 300,
                'description': 'Random Forest with 5-minute optimization'
            },
            {
                'name': 'flaml_xgboost_300s',
                'estimator_list': ['xgboost'],
                'time_budget': 300,
                'description': 'XGBoost with 5-minute optimization'
            },
            {
                'name': 'flaml_lgbm_300s',
                'estimator_list': ['lgbm'],
                'time_budget': 300,
                'description': 'LightGBM with 5-minute optimization'
            },
            {
                'name': 'flaml_extra_trees_180s',
                'estimator_list': ['extra_tree'],
                'time_budget': 180,
                'description': 'ExtraTrees with 3-minute optimization'
            },
            {
                'name': 'flaml_multi_600s',
                'estimator_list': ['rf', 'xgboost', 'lgbm', 'extra_tree'],
                'time_budget': 600,
                'description': 'All estimators with 10-minute total budget'
            }
        ]
    
    def run_training(self) -> dict:
        """Main training pipeline for FLAML"""
        try:
            logger.info("Starting FLAML training task")
            
            # Load prepared data
            train_df, val_df, test_df, feature_metadata = self._load_prepared_data()
            
            # Prepare data for FLAML
            X_train, y_train = self._prepare_flaml_data(train_df, feature_metadata)
            X_val, y_val = self._prepare_flaml_data(val_df, feature_metadata)
            X_test, y_test = self._prepare_flaml_data(test_df, feature_metadata)
            
            # Track all results
            all_results = {}
            best_config = None
            best_score = -float('inf')  # Higher is better for weighted R²
            
            # Start parent MLflow run
            with mlflow.start_run(run_name="flaml_training_suite") as parent_run:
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
                
                logger.info(f"Best FLAML configuration: {best_config} (Weighted R²: {best_score:.4f})")
            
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
            
            logger.info("FLAML training completed successfully")
            return output_summary
            
        except Exception as e:
            logger.error(f"Error in FLAML training: {e}")
            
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
    
    def _prepare_flaml_data(self, df: pd.DataFrame, feature_metadata: dict) -> tuple:
        """Prepare data for FLAML training"""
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
            logger.error(f"Error preparing FLAML data: {e}")
            raise
    
    def _train_configuration(self, config: dict, X_train: pd.DataFrame, y_train: dict,
                           X_val: pd.DataFrame, y_val: dict, X_test: pd.DataFrame, 
                           y_test: dict, feature_metadata: dict) -> dict:
        """Train a specific FLAML configuration"""
        try:
            from flaml import AutoML
            
            config_name = config['name']
            logger.info(f"Training FLAML configuration: {config_name}")
            
            with mlflow.start_run(run_name=config_name, nested=True) as child_run:
                # Set child run tags
                child_tags = self.mlflow_manager.get_standard_tags("training", self.framework_name)
                child_tags.update({
                    'configuration_name': config_name,
                    'estimators': ",".join(config['estimator_list']),
                    'time_budget': str(config['time_budget']),
                    'description': config['description']
                })
                
                for key, value in child_tags.items():
                    mlflow.set_tag(key, value)
                
                # Log configuration parameters
                mlflow.log_param("estimator_list", ",".join(config['estimator_list']))
                mlflow.log_param("time_budget", config['time_budget'])
                mlflow.log_param("target_count", len(y_train))
                
                # Store all target results
                target_results = {}
                target_models = {}
                total_training_time = 0
                
                # Train separate AutoML for each target (FLAML best practice for multi-output)
                for target_name, target_values in y_train.items():
                    logger.info(f"  Training {config_name} for target: {target_name}")
                    
                    try:
                        # Initialize FLAML AutoML
                        automl = AutoML()
                        
                        # FLAML settings
                        automl_settings = {
                            'time_budget': config['time_budget'],
                            'metric': 'r2',
                            'task': 'regression',
                            'estimator_list': config['estimator_list'],
                            'split_ratio': 0.8,  # Use part of training data for validation
                            'verbose': 0,
                            'max_iter': 1000,
                            'n_jobs': -1,
                            'eval_method': 'cv',
                            'split_type': 'time' if 'timestamp' in X_train.columns else 'uniform'
                        }
                        
                        # Train with timing
                        start_time = time.time()
                        automl.fit(
                            X_train=X_train, 
                            y_train=target_values,
                            **automl_settings
                        )
                        training_time = time.time() - start_time
                        total_training_time += training_time
                        
                        # Evaluate on validation set
                        val_predictions = automl.predict(X_val)
                        val_metrics = MetricsCalculator.calculate_regression_metrics(
                            y_val[target_name].values, val_predictions
                        )
                        
                        # Evaluate on test set
                        test_predictions = automl.predict(X_test)
                        test_metrics = MetricsCalculator.calculate_regression_metrics(
                            y_test[target_name].values, test_predictions
                        )
                        
                        # Get best model info
                        best_model_info = {
                            'best_estimator': automl.best_estimator,
                            'best_config': automl.best_config,
                            'best_loss': automl.best_loss,
                            'feature_importance': dict(zip(X_train.columns, automl.feature_importances_)) if hasattr(automl, 'feature_importances_') else {}
                        }
                        
                        # Store results
                        target_results[target_name] = {
                            'validation_metrics': val_metrics,
                            'test_metrics': test_metrics,
                            'training_time': training_time,
                            'best_model_info': best_model_info
                        }
                        target_models[target_name] = automl
                        
                        # Log target-specific metrics
                        mlflow.log_metric(f"{target_name}_val_r2", val_metrics['r2'])
                        mlflow.log_metric(f"{target_name}_val_rmse", val_metrics['rmse'])
                        mlflow.log_metric(f"{target_name}_val_mae", val_metrics['mae'])
                        mlflow.log_metric(f"{target_name}_test_r2", test_metrics['r2'])
                        mlflow.log_metric(f"{target_name}_test_rmse", test_metrics['rmse'])
                        mlflow.log_metric(f"{target_name}_training_time", training_time)
                        mlflow.log_param(f"{target_name}_best_estimator", best_model_info['best_estimator'])
                        
                        logger.info(f"    {target_name}: Val R²={val_metrics['r2']:.4f}, Test R²={test_metrics['r2']:.4f}, Best: {best_model_info['best_estimator']}")
                        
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
                    
                    # Get best estimator distribution
                    best_estimators = [result['best_model_info']['best_estimator'] for result in target_results.values()]
                    estimator_counts = {est: best_estimators.count(est) for est in set(best_estimators)}
                    most_common_estimator = max(estimator_counts, key=estimator_counts.get)
                    
                    aggregate_metrics = {
                        'weighted_r2': np.mean(val_r2_scores),
                        'mean_rmse': np.mean(val_rmse_scores),
                        'mean_mae': np.mean(val_mae_scores),
                        'consistency_score': 1.0 / (1.0 + np.std(val_r2_scores)),
                        'test_weighted_r2': np.mean(test_r2_scores),
                        'test_mean_rmse': np.mean(test_rmse_scores),
                        'test_mean_mae': np.mean(test_mae_scores),
                        'estimator_diversity': len(set(best_estimators))
                    }
                    
                    # Log aggregate metrics
                    mlflow.log_metric("weighted_r2", aggregate_metrics['weighted_r2'])
                    mlflow.log_metric("mean_rmse", aggregate_metrics['mean_rmse'])
                    mlflow.log_metric("mean_mae", aggregate_metrics['mean_mae'])
                    mlflow.log_metric("consistency_score", aggregate_metrics['consistency_score'])
                    mlflow.log_metric("test_weighted_r2", aggregate_metrics['test_weighted_r2'])
                    mlflow.log_metric("total_training_time", total_training_time)
                    mlflow.log_metric("estimator_diversity", aggregate_metrics['estimator_diversity'])
                    
                    # Log estimator selection info
                    mlflow.log_param("most_common_estimator", most_common_estimator)
                    for estimator, count in estimator_counts.items():
                        mlflow.log_param(f"estimator_{estimator}_count", count)
                    
                    # Save model artifacts
                    results_summary = {
                        'configuration': config,
                        'metrics': aggregate_metrics,
                        'target_results': {
                            name: {
                                'validation_metrics': result['validation_metrics'],
                                'test_metrics': result['test_metrics'],
                                'training_time': result['training_time'],
                                'best_estimator': result['best_model_info']['best_estimator'],
                                'best_config': result['best_model_info']['best_config']
                            }
                            for name, result in target_results.items()
                        },
                        'estimator_distribution': estimator_counts,
                        'training_time': total_training_time
                    }
                    
                    summary_path = self.flow_io.save_artifact(f"{config_name}_results", results_summary)
                    mlflow.log_artifact(str(summary_path))
                    
                    # Save individual models
                    try:
                        import joblib
                        models_dir = self.flow_io.artifacts_dir / f"{config_name}_models"
                        models_dir.mkdir(exist_ok=True)
                        
                        for target_name, model in target_models.items():
                            model_path = models_dir / f"{target_name}_flaml_model.pkl"
                            joblib.dump(model, model_path)
                            mlflow.log_artifact(str(model_path))
                            
                    except Exception as e:
                        logger.warning(f"Could not save FLAML models: {e}")
                    
                    # Mark training status
                    mlflow.set_tag("training_status", "success")
                    
                    return {
                        'configuration': config,
                        'metrics': aggregate_metrics,
                        'target_results': target_results,
                        'training_time': total_training_time,
                        'run_id': child_run.info.run_id,
                        'models': target_models,
                        'estimator_distribution': estimator_counts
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
    parser = argparse.ArgumentParser(description='FLAML Training for Multi-AutoML Flow')
    parser.add_argument('--input-data', type=str, help='Input data path from Flow')
    parser.add_argument('--output-dir', type=str, help='Output directory for artifacts')
    parser.add_argument('--flow-mode', action='store_true', help='Running in Domino Flow mode')
    return parser.parse_args()

def main():
    """Main execution function"""
    try:
        args = parse_arguments()
        logger.info("Starting FLAML training task")
        
        # Initialize and run training
        task = FLAMLTrainingTask()
        result = task.run_training()
        
        logger.info("=== FLAML TRAINING COMPLETE ===")
        logger.info(f"Framework: {result['framework']}")
        logger.info(f"Configurations tested: {result['total_configurations']}")
        logger.info(f"Successful configurations: {result['successful_configurations']}")
        logger.info(f"Best configuration: {result['best_configuration']}")
        logger.info(f"Best weighted R²: {result['best_weighted_r2']:.4f}")
        
        return result
        
    except Exception as e:
        logger.error(f"FLAML training task failed: {e}")
        raise

if __name__ == "__main__":
    main()
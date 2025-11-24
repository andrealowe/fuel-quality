#!/usr/bin/env python3
"""
H2O AutoML Training Task for Diesel Fuel Quality Multi-AutoML Flow

This task trains H2O AutoML models for diesel fuel quality prediction using:
1. Multiple algorithms (GBM, RF, XGBoost, GLM, DeepLearning, StackedEnsemble)
2. Automated model selection and hyperparameter tuning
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

class H2OTrainingTask:
    """H2O AutoML training task for the multi-AutoML Flow"""
    
    def __init__(self):
        self.mlflow_manager = MLflowManager()
        self.flow_io = FlowIOManager("h2o_training")
        self.framework_name = "h2o"
        
        # H2O AutoML configurations to test
        self.configurations = [
            {
                'name': 'h2o_fast_10min',
                'max_runtime_secs': 600,
                'max_models': 15,
                'description': 'Fast H2O AutoML with 10-minute runtime, max 15 models'
            },
            {
                'name': 'h2o_balanced_15min',
                'max_runtime_secs': 900,
                'max_models': 25,
                'description': 'Balanced H2O AutoML with 15-minute runtime, max 25 models'
            },
            {
                'name': 'h2o_thorough_20min',
                'max_runtime_secs': 1200,
                'max_models': 40,
                'description': 'Thorough H2O AutoML with 20-minute runtime, max 40 models'
            }
        ]
    
    def run_training(self) -> dict:
        """Main training pipeline for H2O AutoML"""
        try:
            logger.info("Starting H2O AutoML training task")
            
            # Initialize H2O
            self._initialize_h2o()
            
            # Load prepared data
            train_df, val_df, test_df, feature_metadata = self._load_prepared_data()
            
            # Prepare data for H2O
            h2o_train, h2o_val, h2o_test, feature_columns = self._prepare_h2o_data(
                train_df, val_df, test_df, feature_metadata
            )
            
            # Track all results
            all_results = {}
            best_config = None
            best_score = -float('inf')  # Higher is better for weighted R²
            
            # Start parent MLflow run
            with mlflow.start_run(run_name="h2o_training_suite") as parent_run:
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
                        config, h2o_train, h2o_val, h2o_test, feature_columns, feature_metadata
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
                
                logger.info(f"Best H2O configuration: {best_config} (Weighted R²: {best_score:.4f})")
            
            # Shutdown H2O
            self._shutdown_h2o()
            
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
            
            logger.info("H2O AutoML training completed successfully")
            return output_summary
            
        except Exception as e:
            logger.error(f"Error in H2O AutoML training: {e}")
            
            # Ensure H2O is shutdown
            self._shutdown_h2o()
            
            # Write error output for Flow execution
            if self.flow_io.is_flow_execution():
                self.flow_io.write_error_output("training_summary", e)
            
            raise
    
    def _initialize_h2o(self):
        """Initialize H2O cluster"""
        try:
            import h2o
            
            # Initialize H2O
            h2o.init(
                nthreads=-1,  # Use all available threads
                max_mem_size='4G',  # Allocate 4GB memory
                strict_version_check=False
            )
            
            logger.info("H2O cluster initialized successfully")
            self.h2o = h2o
            
        except Exception as e:
            logger.error(f"Error initializing H2O: {e}")
            raise
    
    def _shutdown_h2o(self):
        """Shutdown H2O cluster"""
        try:
            if hasattr(self, 'h2o'):
                self.h2o.cluster().shutdown()
                logger.info("H2O cluster shutdown successfully")
        except Exception as e:
            logger.warning(f"Error shutting down H2O: {e}")
    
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
    
    def _prepare_h2o_data(self, train_df: pd.DataFrame, val_df: pd.DataFrame, 
                         test_df: pd.DataFrame, feature_metadata: dict) -> tuple:
        """Prepare data for H2O AutoML"""
        try:
            feature_columns = feature_metadata['feature_columns']
            target_columns = feature_metadata['target_columns']
            
            # Select relevant columns
            all_columns = feature_columns + target_columns
            train_subset = train_df[all_columns].copy()
            val_subset = val_df[all_columns].copy()
            test_subset = test_df[all_columns].copy()
            
            # Convert to H2O frames
            h2o_train = self.h2o.H2OFrame(train_subset)
            h2o_val = self.h2o.H2OFrame(val_subset)
            h2o_test = self.h2o.H2OFrame(test_subset)
            
            logger.info(f"Prepared H2O data: Train={h2o_train.shape}, Val={h2o_val.shape}, Test={h2o_test.shape}")
            
            return h2o_train, h2o_val, h2o_test, feature_columns
            
        except Exception as e:
            logger.error(f"Error preparing H2O data: {e}")
            raise
    
    def _train_configuration(self, config: dict, h2o_train, h2o_val, h2o_test, 
                           feature_columns: list, feature_metadata: dict) -> dict:
        """Train a specific H2O AutoML configuration"""
        try:
            from h2o.automl import H2OAutoML
            
            config_name = config['name']
            logger.info(f"Training H2O AutoML configuration: {config_name}")
            
            with mlflow.start_run(run_name=config_name, nested=True) as child_run:
                # Set child run tags
                child_tags = self.mlflow_manager.get_standard_tags("training", self.framework_name)
                child_tags.update({
                    'configuration_name': config_name,
                    'max_runtime_secs': str(config['max_runtime_secs']),
                    'max_models': str(config['max_models']),
                    'description': config['description']
                })
                
                for key, value in child_tags.items():
                    mlflow.set_tag(key, value)
                
                # Log configuration parameters
                mlflow.log_param("max_runtime_secs", config['max_runtime_secs'])
                mlflow.log_param("max_models", config['max_models'])
                mlflow.log_param("target_count", len(feature_metadata['target_columns']))
                
                # Store all target results
                target_results = {}
                target_models = {}
                total_training_time = 0
                
                # Train separate AutoML for each target (H2O best practice for multi-output)
                for target_name in feature_metadata['target_columns']:
                    logger.info(f"  Training {config_name} for target: {target_name}")
                    
                    try:
                        # Initialize H2O AutoML
                        aml = H2OAutoML(
                            max_runtime_secs=config['max_runtime_secs'],
                            max_models=config['max_models'],
                            seed=42,
                            project_name=f"{config_name}_{target_name}",
                            sort_metric="RMSE",
                            exclude_algos=None,  # Include all algorithms
                            verbosity="warn"
                        )
                        
                        # Train with timing
                        start_time = time.time()
                        aml.train(
                            x=feature_columns,
                            y=target_name,
                            training_frame=h2o_train,
                            validation_frame=h2o_val
                        )
                        training_time = time.time() - start_time
                        total_training_time += training_time
                        
                        # Get predictions
                        val_predictions = aml.leader.predict(h2o_val).as_data_frame()['predict'].values
                        test_predictions = aml.leader.predict(h2o_test).as_data_frame()['predict'].values
                        
                        # Calculate metrics
                        val_true = h2o_val[target_name].as_data_frame()[target_name].values
                        test_true = h2o_test[target_name].as_data_frame()[target_name].values
                        
                        val_metrics = MetricsCalculator.calculate_regression_metrics(val_true, val_predictions)
                        test_metrics = MetricsCalculator.calculate_regression_metrics(test_true, test_predictions)
                        
                        # Get leaderboard info
                        leaderboard = aml.leaderboard.as_data_frame()
                        best_model_id = aml.leader.model_id
                        best_algorithm = aml.leader.__class__.__name__
                        
                        # Store results
                        target_results[target_name] = {
                            'validation_metrics': val_metrics,
                            'test_metrics': test_metrics,
                            'training_time': training_time,
                            'best_model_id': best_model_id,
                            'best_algorithm': best_algorithm,
                            'leaderboard_size': len(leaderboard),
                            'leaderboard': leaderboard.to_dict('records')
                        }
                        target_models[target_name] = aml
                        
                        # Log target-specific metrics
                        mlflow.log_metric(f"{target_name}_val_r2", val_metrics['r2'])
                        mlflow.log_metric(f"{target_name}_val_rmse", val_metrics['rmse'])
                        mlflow.log_metric(f"{target_name}_val_mae", val_metrics['mae'])
                        mlflow.log_metric(f"{target_name}_test_r2", test_metrics['r2'])
                        mlflow.log_metric(f"{target_name}_test_rmse", test_metrics['rmse'])
                        mlflow.log_metric(f"{target_name}_training_time", training_time)
                        mlflow.log_param(f"{target_name}_best_algorithm", best_algorithm)
                        mlflow.log_metric(f"{target_name}_models_trained", len(leaderboard))
                        
                        logger.info(f"    {target_name}: Val R²={val_metrics['r2']:.4f}, Test R²={test_metrics['r2']:.4f}, Best: {best_algorithm}")
                        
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
                    
                    # Get algorithm distribution
                    best_algorithms = [result['best_algorithm'] for result in target_results.values()]
                    algorithm_counts = {alg: best_algorithms.count(alg) for alg in set(best_algorithms)}
                    most_common_algorithm = max(algorithm_counts, key=algorithm_counts.get)
                    
                    # Get model training efficiency
                    total_models_trained = sum(result['leaderboard_size'] for result in target_results.values())
                    
                    aggregate_metrics = {
                        'weighted_r2': np.mean(val_r2_scores),
                        'mean_rmse': np.mean(val_rmse_scores),
                        'mean_mae': np.mean(val_mae_scores),
                        'consistency_score': 1.0 / (1.0 + np.std(val_r2_scores)),
                        'test_weighted_r2': np.mean(test_r2_scores),
                        'test_mean_rmse': np.mean(test_rmse_scores),
                        'test_mean_mae': np.mean(test_mae_scores),
                        'algorithm_diversity': len(set(best_algorithms)),
                        'total_models_trained': total_models_trained
                    }
                    
                    # Log aggregate metrics
                    mlflow.log_metric("weighted_r2", aggregate_metrics['weighted_r2'])
                    mlflow.log_metric("mean_rmse", aggregate_metrics['mean_rmse'])
                    mlflow.log_metric("mean_mae", aggregate_metrics['mean_mae'])
                    mlflow.log_metric("consistency_score", aggregate_metrics['consistency_score'])
                    mlflow.log_metric("test_weighted_r2", aggregate_metrics['test_weighted_r2'])
                    mlflow.log_metric("total_training_time", total_training_time)
                    mlflow.log_metric("algorithm_diversity", aggregate_metrics['algorithm_diversity'])
                    mlflow.log_metric("total_models_trained", total_models_trained)
                    
                    # Log algorithm selection info
                    mlflow.log_param("most_common_algorithm", most_common_algorithm)
                    for algorithm, count in algorithm_counts.items():
                        mlflow.log_param(f"algorithm_{algorithm}_count", count)
                    
                    # Save results artifacts
                    results_summary = {
                        'configuration': config,
                        'metrics': aggregate_metrics,
                        'target_results': {
                            name: {
                                'validation_metrics': result['validation_metrics'],
                                'test_metrics': result['test_metrics'],
                                'training_time': result['training_time'],
                                'best_algorithm': result['best_algorithm'],
                                'models_trained': result['leaderboard_size']
                            }
                            for name, result in target_results.items()
                        },
                        'algorithm_distribution': algorithm_counts,
                        'training_time': total_training_time,
                        'efficiency_metrics': {
                            'models_per_minute': total_models_trained / (total_training_time / 60),
                            'time_per_target': total_training_time / len(target_results)
                        }
                    }
                    
                    summary_path = self.flow_io.save_artifact(f"{config_name}_results", results_summary)
                    mlflow.log_artifact(str(summary_path))
                    
                    # Save H2O model artifacts
                    try:
                        models_dir = self.flow_io.artifacts_dir / f"{config_name}_models"
                        models_dir.mkdir(exist_ok=True)
                        
                        for target_name, aml in target_models.items():
                            model_path = models_dir / f"{target_name}_h2o_model"
                            self.h2o.save_model(aml.leader, path=str(model_path), force=True)
                            mlflow.log_artifact(str(model_path))
                            
                            # Save leaderboard
                            lb_path = models_dir / f"{target_name}_leaderboard.csv"
                            aml.leaderboard.as_data_frame().to_csv(lb_path, index=False)
                            mlflow.log_artifact(str(lb_path))
                            
                    except Exception as e:
                        logger.warning(f"Could not save H2O models: {e}")
                    
                    # Mark training status
                    mlflow.set_tag("training_status", "success")
                    
                    return {
                        'configuration': config,
                        'metrics': aggregate_metrics,
                        'target_results': target_results,
                        'training_time': total_training_time,
                        'run_id': child_run.info.run_id,
                        'models': target_models,
                        'algorithm_distribution': algorithm_counts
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
    parser = argparse.ArgumentParser(description='H2O AutoML Training for Multi-AutoML Flow')
    parser.add_argument('--input-data', type=str, help='Input data path from Flow')
    parser.add_argument('--output-dir', type=str, help='Output directory for artifacts')
    parser.add_argument('--flow-mode', action='store_true', help='Running in Domino Flow mode')
    return parser.parse_args()

def main():
    """Main execution function"""
    try:
        args = parse_arguments()
        logger.info("Starting H2O AutoML training task")
        
        # Initialize and run training
        task = H2OTrainingTask()
        result = task.run_training()
        
        logger.info("=== H2O AUTOML TRAINING COMPLETE ===")
        logger.info(f"Framework: {result['framework']}")
        logger.info(f"Configurations tested: {result['total_configurations']}")
        logger.info(f"Successful configurations: {result['successful_configurations']}")
        logger.info(f"Best configuration: {result['best_configuration']}")
        logger.info(f"Best weighted R²: {result['best_weighted_r2']:.4f}")
        
        return result
        
    except Exception as e:
        logger.error(f"H2O AutoML training task failed: {e}")
        raise

if __name__ == "__main__":
    main()
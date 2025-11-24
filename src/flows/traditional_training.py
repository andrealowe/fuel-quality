#!/usr/bin/env python3
"""
Traditional ML Training Task for Diesel Fuel Quality Multi-AutoML Flow

This task trains traditional ML models for diesel fuel quality prediction using:
1. Manual hyperparameter tuning with Optuna
2. Multiple algorithms (Random Forest, XGBoost, LightGBM, SVR)
3. Feature selection and engineering
4. Multi-output regression for all 8 fuel quality parameters
5. Hierarchical MLflow tracking with parent-child runs

This serves as a baseline comparison against the AutoML approaches.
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

class TraditionalMLTrainingTask:
    """Traditional ML training task for the multi-AutoML Flow"""
    
    def __init__(self):
        self.mlflow_manager = MLflowManager()
        self.flow_io = FlowIOManager("traditional_training")
        self.framework_name = "traditional"
        
        # Traditional ML configurations to test
        self.configurations = [
            {
                'name': 'random_forest_tuned',
                'algorithm': 'random_forest',
                'n_trials': 100,
                'description': 'Random Forest with Optuna hyperparameter tuning (100 trials)'
            },
            {
                'name': 'xgboost_tuned',
                'algorithm': 'xgboost',
                'n_trials': 100,
                'description': 'XGBoost with Optuna hyperparameter tuning (100 trials)'
            },
            {
                'name': 'lightgbm_tuned',
                'algorithm': 'lightgbm',
                'n_trials': 100,
                'description': 'LightGBM with Optuna hyperparameter tuning (100 trials)'
            },
            {
                'name': 'svr_tuned',
                'algorithm': 'svr',
                'n_trials': 50,
                'description': 'Support Vector Regression with Optuna tuning (50 trials)'
            }
        ]
    
    def run_training(self) -> dict:
        """Main training pipeline for Traditional ML"""
        try:
            logger.info("Starting Traditional ML training task")
            
            # Load prepared data
            train_df, val_df, test_df, feature_metadata = self._load_prepared_data()
            
            # Prepare data for traditional ML
            X_train, y_train = self._prepare_traditional_data(train_df, feature_metadata)
            X_val, y_val = self._prepare_traditional_data(val_df, feature_metadata)
            X_test, y_test = self._prepare_traditional_data(test_df, feature_metadata)
            
            # Perform feature engineering
            X_train, X_val, X_test, feature_names = self._perform_feature_engineering(
                X_train, X_val, X_test, feature_metadata
            )
            
            # Track all results
            all_results = {}
            best_config = None
            best_score = -float('inf')  # Higher is better for weighted R²
            
            # Start parent MLflow run
            with mlflow.start_run(run_name="traditional_training_suite") as parent_run:
                # Set parent run tags
                parent_tags = self.mlflow_manager.get_standard_tags("training", self.framework_name, is_parent=True)
                for key, value in parent_tags.items():
                    mlflow.set_tag(key, value)
                
                # Log parent parameters
                parent_params = self.mlflow_manager.get_standard_params({
                    "framework": self.framework_name,
                    "total_configurations": len(self.configurations),
                    "targets": ",".join(FlowConfig.TARGET_COLUMNS),
                    "feature_count": len(feature_names)
                })
                for key, value in parent_params.items():
                    mlflow.log_param(key, value)
                
                # Train each configuration as child runs
                for config in self.configurations:
                    config_result = self._train_configuration(
                        config, X_train, y_train, X_val, y_val, X_test, y_test, 
                        feature_names, feature_metadata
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
                
                logger.info(f"Best Traditional ML configuration: {best_config} (Weighted R²: {best_score:.4f})")
            
            # Prepare output summary
            output_summary = {
                'status': 'success',
                'framework': self.framework_name,
                'timestamp': datetime.now().isoformat(),
                'total_configurations': len(self.configurations),
                'successful_configurations': len(all_results),
                'best_configuration': best_config,
                'best_weighted_r2': best_score,
                'feature_count': len(feature_names),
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
            
            logger.info("Traditional ML training completed successfully")
            return output_summary
            
        except Exception as e:
            logger.error(f"Error in Traditional ML training: {e}")
            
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
    
    def _prepare_traditional_data(self, df: pd.DataFrame, feature_metadata: dict) -> tuple:
        """Prepare data for traditional ML training"""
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
            logger.error(f"Error preparing traditional ML data: {e}")
            raise
    
    def _perform_feature_engineering(self, X_train: pd.DataFrame, X_val: pd.DataFrame, 
                                   X_test: pd.DataFrame, feature_metadata: dict) -> tuple:
        """Perform feature engineering for traditional ML models"""
        try:
            from sklearn.preprocessing import StandardScaler, PolynomialFeatures
            from sklearn.feature_selection import SelectKBest, f_regression
            
            logger.info("Performing feature engineering")
            
            # 1. Standardization
            scaler = StandardScaler()
            X_train_scaled = pd.DataFrame(
                scaler.fit_transform(X_train),
                columns=X_train.columns,
                index=X_train.index
            )
            X_val_scaled = pd.DataFrame(
                scaler.transform(X_val),
                columns=X_val.columns,
                index=X_val.index
            )
            X_test_scaled = pd.DataFrame(
                scaler.transform(X_test),
                columns=X_test.columns,
                index=X_test.index
            )
            
            # 2. Polynomial features for key interactions
            # Select top numeric features for polynomial expansion
            numeric_features = X_train.select_dtypes(include=[np.number]).columns[:10]  # Top 10 to avoid explosion
            
            if len(numeric_features) > 1:
                poly = PolynomialFeatures(degree=2, interaction_only=True, include_bias=False)
                
                # Fit on subset of features
                X_train_subset = X_train[numeric_features]
                X_val_subset = X_val[numeric_features]
                X_test_subset = X_test[numeric_features]
                
                poly_train = poly.fit_transform(X_train_subset)
                poly_val = poly.transform(X_val_subset)
                poly_test = poly.transform(X_test_subset)
                
                # Create feature names for polynomial features
                poly_feature_names = poly.get_feature_names_out(numeric_features)
                
                # Create dataframes for polynomial features
                poly_train_df = pd.DataFrame(poly_train, columns=poly_feature_names, index=X_train.index)
                poly_val_df = pd.DataFrame(poly_val, columns=poly_feature_names, index=X_val.index)
                poly_test_df = pd.DataFrame(poly_test, columns=poly_feature_names, index=X_test.index)
                
                # Combine original scaled features with polynomial features
                X_train_final = pd.concat([X_train_scaled, poly_train_df], axis=1)
                X_val_final = pd.concat([X_val_scaled, poly_val_df], axis=1)
                X_test_final = pd.concat([X_test_scaled, poly_test_df], axis=1)
            else:
                X_train_final = X_train_scaled
                X_val_final = X_val_scaled
                X_test_final = X_test_scaled
            
            # 3. Feature selection (select top 50 features to avoid overfitting)
            # Use first target for feature selection
            first_target = list(feature_metadata['target_columns'])[0]
            if first_target in X_train.index:  # This should be in y_train, but we need a proxy
                # Use correlation-based selection instead
                correlations = X_train_scaled.corrwith(pd.Series(range(len(X_train_scaled)))).abs()
                top_features = correlations.nlargest(min(50, len(X_train_scaled.columns))).index.tolist()
                
                X_train_final = X_train_final[top_features]
                X_val_final = X_val_final[top_features]
                X_test_final = X_test_final[top_features]
                
                feature_names = top_features
            else:
                feature_names = X_train_final.columns.tolist()
            
            logger.info(f"Feature engineering complete: {len(feature_names)} features")
            
            return X_train_final, X_val_final, X_test_final, feature_names
            
        except Exception as e:
            logger.error(f"Error in feature engineering: {e}")
            # Return original data if feature engineering fails
            return X_train, X_val, X_test, X_train.columns.tolist()
    
    def _train_configuration(self, config: dict, X_train: pd.DataFrame, y_train: dict,
                           X_val: pd.DataFrame, y_val: dict, X_test: pd.DataFrame, 
                           y_test: dict, feature_names: list, feature_metadata: dict) -> dict:
        """Train a specific traditional ML configuration"""
        try:
            config_name = config['name']
            logger.info(f"Training Traditional ML configuration: {config_name}")
            
            with mlflow.start_run(run_name=config_name, nested=True) as child_run:
                # Set child run tags
                child_tags = self.mlflow_manager.get_standard_tags("training", self.framework_name)
                child_tags.update({
                    'configuration_name': config_name,
                    'algorithm': config['algorithm'],
                    'n_trials': str(config['n_trials']),
                    'description': config['description']
                })
                
                for key, value in child_tags.items():
                    mlflow.set_tag(key, value)
                
                # Log configuration parameters
                mlflow.log_param("algorithm", config['algorithm'])
                mlflow.log_param("n_trials", config['n_trials'])
                mlflow.log_param("target_count", len(y_train))
                mlflow.log_param("feature_count", len(feature_names))
                
                # Store all target results
                target_results = {}
                target_models = {}
                total_training_time = 0
                
                # Train separate model for each target
                for target_name, target_values in y_train.items():
                    logger.info(f"  Training {config_name} for target: {target_name}")
                    
                    try:
                        # Train with hyperparameter optimization
                        result = self._train_target_model(
                            config, X_train, target_values, X_val, y_val[target_name],
                            X_test, y_test[target_name], target_name
                        )
                        
                        if result:
                            target_results[target_name] = result
                            target_models[target_name] = result['model']
                            total_training_time += result['training_time']
                            
                            # Log target-specific metrics
                            val_metrics = result['validation_metrics']
                            test_metrics = result['test_metrics']
                            
                            mlflow.log_metric(f"{target_name}_val_r2", val_metrics['r2'])
                            mlflow.log_metric(f"{target_name}_val_rmse", val_metrics['rmse'])
                            mlflow.log_metric(f"{target_name}_val_mae", val_metrics['mae'])
                            mlflow.log_metric(f"{target_name}_test_r2", test_metrics['r2'])
                            mlflow.log_metric(f"{target_name}_test_rmse", test_metrics['rmse'])
                            mlflow.log_metric(f"{target_name}_training_time", result['training_time'])
                            mlflow.log_param(f"{target_name}_best_params", str(result['best_params']))
                            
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
                    
                    # Save model artifacts
                    results_summary = {
                        'configuration': config,
                        'metrics': aggregate_metrics,
                        'target_results': {
                            name: {
                                'validation_metrics': result['validation_metrics'],
                                'test_metrics': result['test_metrics'],
                                'training_time': result['training_time'],
                                'best_params': result['best_params']
                            }
                            for name, result in target_results.items()
                        },
                        'training_time': total_training_time,
                        'feature_count': len(feature_names)
                    }
                    
                    summary_path = self.flow_io.save_artifact(f"{config_name}_results", results_summary)
                    mlflow.log_artifact(str(summary_path))
                    
                    # Save individual models
                    try:
                        import joblib
                        models_dir = self.flow_io.artifacts_dir / f"{config_name}_models"
                        models_dir.mkdir(exist_ok=True)
                        
                        for target_name, model in target_models.items():
                            model_path = models_dir / f"{target_name}_traditional_model.pkl"
                            joblib.dump(model, model_path)
                            mlflow.log_artifact(str(model_path))
                            
                    except Exception as e:
                        logger.warning(f"Could not save traditional models: {e}")
                    
                    # Mark training status
                    mlflow.set_tag("training_status", "success")
                    
                    return {
                        'configuration': config,
                        'metrics': aggregate_metrics,
                        'target_results': target_results,
                        'training_time': total_training_time,
                        'run_id': child_run.info.run_id,
                        'models': target_models,
                        'feature_count': len(feature_names)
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
    
    def _train_target_model(self, config: dict, X_train: pd.DataFrame, y_train: pd.Series,
                          X_val: pd.DataFrame, y_val: pd.Series, X_test: pd.DataFrame, 
                          y_test: pd.Series, target_name: str) -> dict:
        """Train a model for a specific target with hyperparameter optimization"""
        try:
            import optuna
            from sklearn.ensemble import RandomForestRegressor
            from sklearn.svm import SVR
            import time
            
            algorithm = config['algorithm']
            n_trials = config['n_trials']
            
            # Define objective function
            def objective(trial):
                if algorithm == 'random_forest':
                    params = {
                        'n_estimators': trial.suggest_int('n_estimators', 50, 300),
                        'max_depth': trial.suggest_int('max_depth', 3, 20),
                        'min_samples_split': trial.suggest_int('min_samples_split', 2, 20),
                        'min_samples_leaf': trial.suggest_int('min_samples_leaf', 1, 10),
                        'max_features': trial.suggest_categorical('max_features', ['sqrt', 'log2', None]),
                        'random_state': 42
                    }
                    model = RandomForestRegressor(**params)
                    
                elif algorithm == 'xgboost':
                    try:
                        import xgboost as xgb
                        params = {
                            'n_estimators': trial.suggest_int('n_estimators', 50, 300),
                            'max_depth': trial.suggest_int('max_depth', 3, 10),
                            'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3),
                            'subsample': trial.suggest_float('subsample', 0.6, 1.0),
                            'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
                            'reg_alpha': trial.suggest_float('reg_alpha', 0, 10),
                            'reg_lambda': trial.suggest_float('reg_lambda', 0, 10),
                            'random_state': 42
                        }
                        model = xgb.XGBRegressor(**params)
                    except ImportError:
                        # Fallback to RandomForest if XGBoost not available
                        params = {'n_estimators': 100, 'random_state': 42}
                        model = RandomForestRegressor(**params)
                        
                elif algorithm == 'lightgbm':
                    try:
                        import lightgbm as lgb
                        params = {
                            'n_estimators': trial.suggest_int('n_estimators', 50, 300),
                            'num_leaves': trial.suggest_int('num_leaves', 10, 300),
                            'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3),
                            'feature_fraction': trial.suggest_float('feature_fraction', 0.6, 1.0),
                            'bagging_fraction': trial.suggest_float('bagging_fraction', 0.6, 1.0),
                            'bagging_freq': trial.suggest_int('bagging_freq', 1, 7),
                            'min_child_samples': trial.suggest_int('min_child_samples', 5, 100),
                            'random_state': 42,
                            'verbosity': -1
                        }
                        model = lgb.LGBMRegressor(**params)
                    except ImportError:
                        # Fallback to RandomForest if LightGBM not available
                        params = {'n_estimators': 100, 'random_state': 42}
                        model = RandomForestRegressor(**params)
                        
                elif algorithm == 'svr':
                    params = {
                        'kernel': trial.suggest_categorical('kernel', ['rbf', 'poly', 'linear']),
                        'C': trial.suggest_float('C', 0.1, 100, log=True),
                        'gamma': trial.suggest_categorical('gamma', ['scale', 'auto']),
                        'epsilon': trial.suggest_float('epsilon', 0.01, 1.0)
                    }
                    model = SVR(**params)
                
                # Train and evaluate
                model.fit(X_train, y_train)
                predictions = model.predict(X_val)
                
                # Calculate R² score (to maximize)
                from sklearn.metrics import r2_score
                return r2_score(y_val, predictions)
            
            # Run optimization
            start_time = time.time()
            
            study = optuna.create_study(direction='maximize')
            study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
            
            training_time = time.time() - start_time
            
            # Train final model with best parameters
            best_params = study.best_params
            
            if algorithm == 'random_forest':
                final_model = RandomForestRegressor(**best_params)
            elif algorithm == 'xgboost':
                try:
                    import xgboost as xgb
                    final_model = xgb.XGBRegressor(**best_params)
                except ImportError:
                    final_model = RandomForestRegressor(n_estimators=100, random_state=42)
            elif algorithm == 'lightgbm':
                try:
                    import lightgbm as lgb
                    final_model = lgb.LGBMRegressor(**best_params)
                except ImportError:
                    final_model = RandomForestRegressor(n_estimators=100, random_state=42)
            elif algorithm == 'svr':
                final_model = SVR(**best_params)
            
            final_model.fit(X_train, y_train)
            
            # Evaluate final model
            val_predictions = final_model.predict(X_val)
            test_predictions = final_model.predict(X_test)
            
            val_metrics = MetricsCalculator.calculate_regression_metrics(y_val.values, val_predictions)
            test_metrics = MetricsCalculator.calculate_regression_metrics(y_test.values, test_predictions)
            
            return {
                'model': final_model,
                'validation_metrics': val_metrics,
                'test_metrics': test_metrics,
                'training_time': training_time,
                'best_params': best_params,
                'optimization_trials': n_trials,
                'best_trial_score': study.best_value
            }
            
        except Exception as e:
            logger.error(f"Error training {algorithm} for {target_name}: {e}")
            return None

def parse_arguments():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description='Traditional ML Training for Multi-AutoML Flow')
    parser.add_argument('--input-data', type=str, help='Input data path from Flow')
    parser.add_argument('--output-dir', type=str, help='Output directory for artifacts')
    parser.add_argument('--flow-mode', action='store_true', help='Running in Domino Flow mode')
    return parser.parse_args()

def main():
    """Main execution function"""
    try:
        args = parse_arguments()
        logger.info("Starting Traditional ML training task")
        
        # Initialize and run training
        task = TraditionalMLTrainingTask()
        result = task.run_training()
        
        logger.info("=== TRADITIONAL ML TRAINING COMPLETE ===")
        logger.info(f"Framework: {result['framework']}")
        logger.info(f"Configurations tested: {result['total_configurations']}")
        logger.info(f"Successful configurations: {result['successful_configurations']}")
        logger.info(f"Best configuration: {result['best_configuration']}")
        logger.info(f"Best weighted R²: {result['best_weighted_r2']:.4f}")
        logger.info(f"Features used: {result['feature_count']}")
        
        return result
        
    except Exception as e:
        logger.error(f"Traditional ML training task failed: {e}")
        raise

if __name__ == "__main__":
    main()
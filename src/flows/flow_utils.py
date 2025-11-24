#!/usr/bin/env python3
"""
Shared utilities for Domino Flows in the Diesel Fuel Quality Multi-AutoML Pipeline

This module provides common functionality used across all Flow tasks including:
- MLflow experiment management with standardized hierarchy
- Data validation and quality checks
- Performance metric calculation and comparison
- Model metadata and artifact management
- Flow input/output handling
"""

import sys
import pandas as pd
import numpy as np
import mlflow
import mlflow.sklearn
import logging
import json
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Tuple, Any, Optional, Union
from dataclasses import dataclass
import warnings
warnings.filterwarnings('ignore')

# Add scripts directory to path
sys.path.insert(0, '/mnt/code')
from scripts.data_config import get_data_paths

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class NumpyJSONEncoder(json.JSONEncoder):
    """Custom JSON encoder that handles numpy types"""
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, pd.Timestamp):
            return obj.isoformat()
        elif hasattr(obj, '__dict__'):
            return obj.__dict__
        return super().default(obj)

@dataclass
class FlowConfig:
    """Configuration class for Flow tasks"""
    EXPERIMENT_NAME = "diesel_fuel_quality_automl_comparison"
    PROJECT_NAME = "Diesel-IQ"
    
    # Target parameters for fuel quality prediction
    TARGET_COLUMNS = [
        'cetane_number',
        'sulfur_ppm', 
        'viscosity_cst',
        'flash_point_c',
        'cloud_point_c',
        'aromatic_content',
        'density_gcc',
        'quality_score'
    ]
    
    # Feature columns (exclude targets and metadata)
    EXCLUDE_COLUMNS = TARGET_COLUMNS + ['timestamp', 'quality_pass', 'is_anomaly']
    
    # Performance metrics
    PRIMARY_METRIC = 'weighted_r2'  # Weighted R² across all targets
    SECONDARY_METRICS = ['mean_rmse', 'mean_mae', 'consistency_score']
    
    # Train/validation/test split ratios
    TRAIN_RATIO = 0.70
    VALIDATION_RATIO = 0.15
    TEST_RATIO = 0.15

class MLflowManager:
    """Manages MLflow experiment setup and run hierarchy for Flow tasks"""
    
    def __init__(self):
        self.experiment_name = FlowConfig.EXPERIMENT_NAME
        self.setup_mlflow()
    
    def setup_mlflow(self):
        """Setup MLflow tracking with experiment creation"""
        try:
            mlflow.set_tracking_uri("http://localhost:8768")
            
            # Create or get experiment
            experiment = mlflow.get_experiment_by_name(self.experiment_name)
            if experiment is None:
                experiment_id = mlflow.create_experiment(self.experiment_name)
                logger.info(f"Created MLflow experiment: {self.experiment_name}")
            else:
                experiment_id = experiment.experiment_id
                logger.info(f"Using existing MLflow experiment: {self.experiment_name}")
            
            mlflow.set_experiment(self.experiment_name)
            return experiment_id
            
        except Exception as e:
            logger.error(f"Error setting up MLflow: {e}")
            raise
    
    def get_standard_tags(self, task_type: str, framework: str = None, is_parent: bool = False) -> Dict[str, str]:
        """Get standardized MLflow tags for consistent tracking"""
        tags = {
            "project": FlowConfig.PROJECT_NAME,
            "task_type": task_type,
            "flow_execution": "diesel_fuel_quality_automl",
            "data_version": "synthetic_8k_samples",
            "execution_timestamp": datetime.now().isoformat()
        }
        
        if framework:
            tags["framework"] = framework
            
        if is_parent:
            tags["run_type"] = "parent"
            tags["flow_stage"] = task_type
        else:
            tags["run_type"] = "child"
            
        return tags
    
    def get_standard_params(self, task_specific: Dict[str, Any] = None) -> Dict[str, Any]:
        """Get standardized MLflow parameters"""
        params = {
            "target_columns": ",".join(FlowConfig.TARGET_COLUMNS),
            "train_ratio": FlowConfig.TRAIN_RATIO,
            "validation_ratio": FlowConfig.VALIDATION_RATIO,
            "test_ratio": FlowConfig.TEST_RATIO,
            "primary_metric": FlowConfig.PRIMARY_METRIC
        }
        
        if task_specific:
            params.update(task_specific)
            
        return params

class DataManager:
    """Handles data loading, validation, and preparation for Flow tasks"""
    
    def __init__(self):
        self.paths = get_data_paths('Diesel-IQ')
        self.data_path = self.paths['base_data_path'] / 'processed' / 'diesel_quality_dataset.csv'
    
    def load_and_validate_data(self) -> pd.DataFrame:
        """Load and validate the diesel fuel quality dataset"""
        try:
            if not self.data_path.exists():
                raise FileNotFoundError(f"Dataset not found at: {self.data_path}")
            
            logger.info(f"Loading dataset from: {self.data_path}")
            df = pd.read_csv(self.data_path)
            
            # Basic validation
            if df.empty:
                raise ValueError("Dataset is empty")
            
            # Check required columns
            missing_targets = [col for col in FlowConfig.TARGET_COLUMNS if col not in df.columns]
            if missing_targets:
                raise ValueError(f"Missing target columns: {missing_targets}")
            
            logger.info(f"Dataset loaded successfully: {df.shape}")
            logger.info(f"Target columns: {FlowConfig.TARGET_COLUMNS}")
            
            return df
            
        except Exception as e:
            logger.error(f"Error loading data: {e}")
            raise
    
    def create_train_val_test_split(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Create stratified train/validation/test splits"""
        try:
            # Sort by timestamp for time-series consistency if available
            if 'timestamp' in df.columns:
                df = df.sort_values('timestamp')
            
            n_total = len(df)
            n_train = int(n_total * FlowConfig.TRAIN_RATIO)
            n_val = int(n_total * FlowConfig.VALIDATION_RATIO)
            
            train_df = df.iloc[:n_train].copy()
            val_df = df.iloc[n_train:n_train + n_val].copy()
            test_df = df.iloc[n_train + n_val:].copy()
            
            logger.info(f"Data split - Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")
            
            return train_df, val_df, test_df
            
        except Exception as e:
            logger.error(f"Error creating data splits: {e}")
            raise
    
    def get_feature_columns(self, df: pd.DataFrame) -> List[str]:
        """Get feature columns (exclude targets and metadata)"""
        return [col for col in df.columns if col not in FlowConfig.EXCLUDE_COLUMNS]
    
    def validate_data_quality(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Perform comprehensive data quality validation"""
        try:
            checks = {}
            
            # Check for missing values
            missing_counts = df.isnull().sum()
            checks['missing_values'] = missing_counts[missing_counts > 0].to_dict()
            
            # Check for duplicates
            checks['duplicate_count'] = df.duplicated().sum()
            
            # Check target distributions
            target_stats = {}
            for col in FlowConfig.TARGET_COLUMNS:
                if col in df.columns:
                    target_stats[col] = {
                        'mean': float(df[col].mean()),
                        'std': float(df[col].std()),
                        'min': float(df[col].min()),
                        'max': float(df[col].max()),
                        'null_count': int(df[col].isnull().sum())
                    }
            checks['target_statistics'] = target_stats
            
            # Overall quality score
            quality_issues = len(checks['missing_values']) + (1 if checks['duplicate_count'] > 0 else 0)
            checks['quality_score'] = max(0, 100 - (quality_issues * 10))
            checks['is_valid'] = checks['quality_score'] >= 80
            
            logger.info(f"Data quality score: {checks['quality_score']}/100")
            return checks
            
        except Exception as e:
            logger.error(f"Error in data quality validation: {e}")
            return {'is_valid': False, 'error': str(e)}

class MetricsCalculator:
    """Calculates and compares performance metrics across different models"""
    
    @staticmethod
    def calculate_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
        """Calculate comprehensive regression metrics"""
        try:
            from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
            
            metrics = {
                'r2': r2_score(y_true, y_pred),
                'rmse': np.sqrt(mean_squared_error(y_true, y_pred)),
                'mae': mean_absolute_error(y_true, y_pred),
                'mape': np.mean(np.abs((y_true - y_pred) / np.maximum(np.abs(y_true), 1e-8))) * 100,
                'max_error': np.max(np.abs(y_true - y_pred))
            }
            
            return metrics
            
        except Exception as e:
            logger.error(f"Error calculating metrics: {e}")
            return {}
    
    @staticmethod
    def calculate_multi_target_metrics(y_true_dict: Dict[str, np.ndarray], 
                                     y_pred_dict: Dict[str, np.ndarray]) -> Dict[str, Any]:
        """Calculate aggregated metrics across multiple targets"""
        try:
            target_metrics = {}
            r2_scores = []
            rmse_scores = []
            mae_scores = []
            
            # Calculate metrics for each target
            for target, y_true in y_true_dict.items():
                if target in y_pred_dict:
                    y_pred = y_pred_dict[target]
                    metrics = MetricsCalculator.calculate_regression_metrics(y_true, y_pred)
                    target_metrics[target] = metrics
                    
                    r2_scores.append(metrics.get('r2', 0))
                    rmse_scores.append(metrics.get('rmse', float('inf')))
                    mae_scores.append(metrics.get('mae', float('inf')))
            
            # Calculate aggregate metrics
            aggregated = {
                'target_metrics': target_metrics,
                'weighted_r2': np.mean(r2_scores),
                'mean_rmse': np.mean(rmse_scores),
                'mean_mae': np.mean(mae_scores),
                'consistency_score': 1.0 / (1.0 + np.std(r2_scores)),  # Higher is better
                'total_targets': len(target_metrics)
            }
            
            logger.info(f"Multi-target metrics: Weighted R²={aggregated['weighted_r2']:.4f}")
            return aggregated
            
        except Exception as e:
            logger.error(f"Error calculating multi-target metrics: {e}")
            return {}

class FlowIOManager:
    """Manages Flow input/output operations and artifact handling"""
    
    def __init__(self, task_name: str):
        self.task_name = task_name
        self.paths = get_data_paths('Diesel-IQ')
        self.artifacts_dir = self.paths['artifacts_path'] / 'flows' / task_name
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        
        # Flow-specific I/O paths
        self.workflow_inputs_dir = Path("/workflow/inputs")
        self.workflow_outputs_dir = Path("/workflow/outputs")
        
        # Selective artifact saving - avoid only clear redundancies
        self.essential_only = False
    
    def is_flow_execution(self) -> bool:
        """Check if running in Flow execution environment"""
        return self.workflow_inputs_dir.exists() or self.workflow_outputs_dir.exists()
    
    def read_flow_input(self, input_name: str) -> Optional[Any]:
        """Read input from Flow execution"""
        try:
            input_path = self.workflow_inputs_dir / input_name
            if input_path.exists():
                content = input_path.read_text().strip()
                
                # Try to parse as JSON, fallback to string
                try:
                    return json.loads(content)
                except json.JSONDecodeError:
                    return content
            return None
            
        except Exception as e:
            logger.error(f"Error reading Flow input {input_name}: {e}")
            return None
    
    def write_flow_output(self, output_name: str, data: Any) -> bool:
        """Write output for Flow execution"""
        try:
            if not self.workflow_outputs_dir.exists():
                self.workflow_outputs_dir.mkdir(parents=True, exist_ok=True)
            
            output_path = self.workflow_outputs_dir / output_name
            
            # Write as JSON if dict/list, otherwise as string
            if isinstance(data, (dict, list)):
                output_path.write_text(json.dumps(data, indent=2))
            else:
                output_path.write_text(str(data))
            
            logger.info(f"✓ Wrote Flow output: {output_name}")
            return True
            
        except Exception as e:
            logger.error(f"Error writing Flow output {output_name}: {e}")
            return False
    
    def save_artifact(self, artifact_name: str, data: Union[pd.DataFrame, Dict, Any], 
                     file_format: str = 'auto', essential: bool = True) -> Path:
        """Save artifact to local storage and return path"""
        try:
            # Skip only clearly redundant artifacts (like duplicate datasets)
            redundant_patterns = ['_duplicate', '_temp', '_intermediate']
            if any(pattern in artifact_name for pattern in redundant_patterns):
                logger.debug(f"Skipping redundant artifact: {artifact_name}")
                return self.artifacts_dir / f"{artifact_name}_skipped"
            
            if file_format == 'auto':
                if isinstance(data, pd.DataFrame):
                    file_format = 'parquet'
                    artifact_path = self.artifacts_dir / f"{artifact_name}.parquet"
                    data.to_parquet(artifact_path, index=False)
                elif isinstance(data, (dict, list)):
                    file_format = 'json'
                    artifact_path = self.artifacts_dir / f"{artifact_name}.json"
                    with open(artifact_path, 'w') as f:
                        json.dump(data, f, indent=2, cls=NumpyJSONEncoder)
                else:
                    file_format = 'txt'
                    artifact_path = self.artifacts_dir / f"{artifact_name}.txt"
                    artifact_path.write_text(str(data))
            else:
                artifact_path = self.artifacts_dir / f"{artifact_name}.{file_format}"
                if file_format == 'parquet':
                    data.to_parquet(artifact_path, index=False)
                elif file_format == 'csv':
                    data.to_csv(artifact_path, index=False)
                elif file_format == 'json':
                    with open(artifact_path, 'w') as f:
                        json.dump(data, f, indent=2, cls=NumpyJSONEncoder)
            
            logger.info(f"Saved essential artifact: {artifact_path}")
            return artifact_path
            
        except Exception as e:
            logger.error(f"Error saving artifact {artifact_name}: {e}")
            raise
    
    def write_error_output(self, output_name: str, error: Exception) -> bool:
        """Write error information for Flow execution"""
        error_data = {
            'status': 'error',
            'task_name': self.task_name,
            'error_type': type(error).__name__,
            'error_message': str(error),
            'timestamp': datetime.now().isoformat()
        }
        
        return self.write_flow_output(output_name, error_data)

def get_best_runs_by_framework(experiment_name: str) -> Dict[str, Any]:
    """Get the best performing run for each framework from MLflow"""
    try:
        client = mlflow.tracking.MlflowClient()
        experiment = client.get_experiment_by_name(experiment_name)
        
        if experiment is None:
            logger.warning(f"Experiment {experiment_name} not found")
            return {}
        
        # Get all runs, ordered by primary metric
        runs = client.search_runs(
            experiment_ids=[experiment.experiment_id],
            filter_string="",
            order_by=[f"metrics.{FlowConfig.PRIMARY_METRIC} DESC"]
        )
        
        # Group by framework
        framework_runs = {}
        for run in runs:
            framework = run.data.tags.get('framework', 'unknown')
            if framework not in framework_runs:
                framework_runs[framework] = run
        
        logger.info(f"Found best runs for frameworks: {list(framework_runs.keys())}")
        return framework_runs
        
    except Exception as e:
        logger.error(f"Error getting best runs: {e}")
        return {}
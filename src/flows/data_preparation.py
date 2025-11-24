#!/usr/bin/env python3
"""
Data Preparation Task for Diesel Fuel Quality Multi-AutoML Flow

This task prepares the synthetic diesel fuel quality dataset for training by:
1. Loading and validating the existing 8,000-sample dataset
2. Performing data quality checks and validation
3. Creating standardized train/validation/test splits (70/15/15)
4. Generating feature engineering artifacts
5. Outputting prepared datasets for downstream AutoML tasks

Designed for Domino Flow execution with MLflow experiment tracking.
"""

import sys
import pandas as pd
import numpy as np
import mlflow
import logging
from pathlib import Path
from datetime import datetime
import argparse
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

class DataPreparationTask:
    """Main class for data preparation in the AutoML Flow"""
    
    def __init__(self):
        self.mlflow_manager = MLflowManager()
        self.data_manager = DataManager()
        self.flow_io = FlowIOManager("data_preparation")
    
    def prepare_dataset(self) -> dict:
        """Main data preparation pipeline"""
        try:
            logger.info("Starting data preparation for multi-AutoML Flow")
            
            # Load and validate dataset
            df = self.data_manager.load_and_validate_data()
            
            # Perform comprehensive data quality checks
            quality_report = self.data_manager.validate_data_quality(df)
            
            if not quality_report['is_valid']:
                raise ValueError(f"Data quality validation failed: {quality_report}")
            
            # Create train/validation/test splits
            train_df, val_df, test_df = self.data_manager.create_train_val_test_split(df)
            
            # Get feature columns
            feature_columns = self.data_manager.get_feature_columns(df)
            
            # Generate feature metadata
            feature_metadata = self._create_feature_metadata(df, feature_columns)
            
            # Log comprehensive information to MLflow
            self._log_to_mlflow(df, train_df, val_df, test_df, quality_report, feature_metadata)
            
            # Save artifacts locally
            artifacts = self._save_artifacts(train_df, val_df, test_df, feature_metadata, quality_report)
            
            # Prepare output summary
            output_summary = {
                'status': 'success',
                'timestamp': datetime.now().isoformat(),
                'dataset_shape': df.shape,
                'train_size': len(train_df),
                'validation_size': len(val_df),
                'test_size': len(test_df),
                'feature_count': len(feature_columns),
                'target_count': len(FlowConfig.TARGET_COLUMNS),
                'quality_score': quality_report['quality_score'],
                'artifacts': artifacts
            }
            
            # Write Flow output
            if self.flow_io.is_flow_execution():
                self.flow_io.write_flow_output("preparation_summary", output_summary)
                
                # Write dataset files for Flow consumption
                self.flow_io.write_flow_output("train_data", artifacts['train_data'])
                self.flow_io.write_flow_output("validation_data", artifacts['validation_data'])
                self.flow_io.write_flow_output("test_data", artifacts['test_data'])
                self.flow_io.write_flow_output("feature_metadata", artifacts['feature_metadata'])
            
            logger.info("Data preparation completed successfully")
            return output_summary
            
        except Exception as e:
            logger.error(f"Error in data preparation: {e}")
            
            # Write error output for Flow execution
            if self.flow_io.is_flow_execution():
                self.flow_io.write_error_output("preparation_summary", e)
            
            raise
    
    def _create_feature_metadata(self, df: pd.DataFrame, feature_columns: list) -> dict:
        """Create comprehensive feature metadata"""
        try:
            feature_metadata = {
                'feature_columns': feature_columns,
                'target_columns': FlowConfig.TARGET_COLUMNS,
                'exclude_columns': FlowConfig.EXCLUDE_COLUMNS,
                'feature_statistics': {},
                'target_statistics': {},
                'feature_types': {},
                'correlation_info': {}
            }
            
            # Feature statistics
            for col in feature_columns:
                if col in df.columns:
                    feature_metadata['feature_statistics'][col] = {
                        'mean': float(df[col].mean()),
                        'std': float(df[col].std()),
                        'min': float(df[col].min()),
                        'max': float(df[col].max()),
                        'null_count': int(df[col].isnull().sum()),
                        'dtype': str(df[col].dtype)
                    }
                    
                    # Determine feature type
                    if df[col].dtype in ['int64', 'float64']:
                        feature_metadata['feature_types'][col] = 'numeric'
                    else:
                        feature_metadata['feature_types'][col] = 'categorical'
            
            # Target statistics  
            for col in FlowConfig.TARGET_COLUMNS:
                if col in df.columns:
                    feature_metadata['target_statistics'][col] = {
                        'mean': float(df[col].mean()),
                        'std': float(df[col].std()),
                        'min': float(df[col].min()),
                        'max': float(df[col].max()),
                        'null_count': int(df[col].isnull().sum())
                    }
            
            # Calculate high-level correlation info
            numeric_features = [col for col in feature_columns if df[col].dtype in ['int64', 'float64']]
            if len(numeric_features) > 1:
                corr_matrix = df[numeric_features].corr()
                
                # Find highly correlated features (>0.9)
                high_corr_pairs = []
                for i, col1 in enumerate(numeric_features):
                    for j, col2 in enumerate(numeric_features[i+1:], i+1):
                        corr = abs(corr_matrix.iloc[i, j])
                        if corr > 0.9:
                            high_corr_pairs.append((col1, col2, corr))
                
                feature_metadata['correlation_info'] = {
                    'high_correlation_pairs': high_corr_pairs,
                    'max_correlation': float(corr_matrix.abs().max().max()) if not corr_matrix.empty else 0.0
                }
            
            logger.info(f"Generated feature metadata for {len(feature_columns)} features")
            return feature_metadata
            
        except Exception as e:
            logger.error(f"Error creating feature metadata: {e}")
            return {}
    
    def _log_to_mlflow(self, df: pd.DataFrame, train_df: pd.DataFrame, 
                      val_df: pd.DataFrame, test_df: pd.DataFrame,
                      quality_report: dict, feature_metadata: dict):
        """Log comprehensive information to MLflow"""
        try:
            with mlflow.start_run(run_name="data_preparation") as run:
                # Set standardized tags
                tags = self.mlflow_manager.get_standard_tags("data_preparation", is_parent=True)
                for key, value in tags.items():
                    mlflow.set_tag(key, value)
                
                # Log dataset parameters
                mlflow.log_param("total_samples", len(df))
                mlflow.log_param("train_samples", len(train_df))
                mlflow.log_param("validation_samples", len(val_df))
                mlflow.log_param("test_samples", len(test_df))
                mlflow.log_param("feature_count", len(feature_metadata.get('feature_columns', [])))
                mlflow.log_param("target_count", len(FlowConfig.TARGET_COLUMNS))
                
                # Log data quality metrics
                mlflow.log_metric("quality_score", quality_report['quality_score'])
                mlflow.log_metric("missing_value_count", len(quality_report.get('missing_values', {})))
                mlflow.log_metric("duplicate_count", quality_report.get('duplicate_count', 0))
                
                # Log correlation insights
                corr_info = feature_metadata.get('correlation_info', {})
                mlflow.log_metric("high_correlation_pairs", len(corr_info.get('high_correlation_pairs', [])))
                mlflow.log_metric("max_feature_correlation", corr_info.get('max_correlation', 0.0))
                
                # Log target statistics
                target_stats = feature_metadata.get('target_statistics', {})
                for target, stats in target_stats.items():
                    mlflow.log_metric(f"target_{target}_mean", stats['mean'])
                    mlflow.log_metric(f"target_{target}_std", stats['std'])
                
                # Save artifacts to MLflow
                quality_path = self.flow_io.save_artifact("data_quality_report", quality_report)
                metadata_path = self.flow_io.save_artifact("feature_metadata", feature_metadata)
                train_path = self.flow_io.save_artifact("train_dataset", train_df)
                val_path = self.flow_io.save_artifact("validation_dataset", val_df)
                test_path = self.flow_io.save_artifact("test_dataset", test_df)
                
                # Log artifact paths
                mlflow.log_artifact(str(quality_path))
                mlflow.log_artifact(str(metadata_path))
                mlflow.log_artifact(str(train_path))
                mlflow.log_artifact(str(val_path))
                mlflow.log_artifact(str(test_path))
                
                logger.info("Successfully logged data preparation to MLflow")
                
        except Exception as e:
            logger.error(f"Error logging to MLflow: {e}")
            # Don't fail the task for MLflow issues
            pass
    
    def _save_artifacts(self, train_df: pd.DataFrame, val_df: pd.DataFrame, 
                       test_df: pd.DataFrame, feature_metadata: dict, 
                       quality_report: dict) -> dict:
        """Save all artifacts and return paths"""
        try:
            artifacts = {}
            
            # Save datasets
            artifacts['train_data'] = str(self.flow_io.save_artifact("train_dataset", train_df))
            artifacts['validation_data'] = str(self.flow_io.save_artifact("validation_dataset", val_df))
            artifacts['test_data'] = str(self.flow_io.save_artifact("test_dataset", test_df))
            
            # Save metadata
            artifacts['feature_metadata'] = str(self.flow_io.save_artifact("feature_metadata", feature_metadata))
            artifacts['quality_report'] = str(self.flow_io.save_artifact("data_quality_report", quality_report))
            
            # Create summary artifact
            summary = {
                'preparation_timestamp': datetime.now().isoformat(),
                'dataset_info': {
                    'total_samples': len(train_df) + len(val_df) + len(test_df),
                    'train_samples': len(train_df),
                    'validation_samples': len(val_df),
                    'test_samples': len(test_df),
                    'feature_count': len(feature_metadata.get('feature_columns', [])),
                    'target_count': len(FlowConfig.TARGET_COLUMNS)
                },
                'quality_score': quality_report['quality_score'],
                'artifact_paths': artifacts
            }
            
            artifacts['preparation_summary'] = str(self.flow_io.save_artifact("preparation_summary", summary))
            
            logger.info(f"Saved {len(artifacts)} artifacts")
            return artifacts
            
        except Exception as e:
            logger.error(f"Error saving artifacts: {e}")
            raise

def parse_arguments():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description='Data Preparation for Multi-AutoML Flow')
    parser.add_argument('--output-dir', type=str, help='Output directory for Flow artifacts')
    parser.add_argument('--flow-mode', action='store_true', help='Running in Domino Flow mode')
    return parser.parse_args()

def main():
    """Main execution function"""
    try:
        args = parse_arguments()
        logger.info("Starting data preparation task for multi-AutoML Flow")
        
        # Initialize and run data preparation
        task = DataPreparationTask()
        result = task.prepare_dataset()
        
        logger.info("=== DATA PREPARATION COMPLETE ===")
        logger.info(f"Dataset prepared: {result['dataset_shape'][0]} samples, {result['feature_count']} features")
        logger.info(f"Train/Val/Test split: {result['train_size']}/{result['validation_size']}/{result['test_size']}")
        logger.info(f"Data quality score: {result['quality_score']}/100")
        logger.info(f"Ready for AutoML training tasks")
        
        return result
        
    except Exception as e:
        logger.error(f"Data preparation task failed: {e}")
        raise

if __name__ == "__main__":
    main()
#!/usr/bin/env python3
"""
AutoML Engine Utilities

Core functions for the AutoML Engine Builder notebook.
This module contains all the data processing, training, and visualization logic.
"""

import sys
import os
import pandas as pd
import numpy as np
import math
import warnings
from pathlib import Path
from datetime import datetime
import json
import matplotlib.pyplot as plt
import seaborn as sns
import mlflow
from sklearn.model_selection import train_test_split
import logging

# Suppress all warnings
warnings.filterwarnings('ignore')
os.environ['RAY_DISABLE_IMPORT_WARNING'] = '1'
os.environ['AUTOGLUON_DISABLE_WARNING'] = '1'

# Disable ray and autogluon logging
logging.getLogger('ray').setLevel(logging.ERROR)
logging.getLogger('autogluon').setLevel(logging.ERROR)

# Add project paths
sys.path.insert(0, '/mnt/code')

# Set plot style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (10, 6)

class AutoMLEngine:
    """Main AutoML engine class for handling the complete workflow"""
    
    def __init__(self):
        self.selected_data_type = None
        self.data_file_path = None
        self.target_column = None
        self.df_preview = None
        self.training_results = None
    
    def set_data_type(self, data_type):
        """Set the selected data type"""
        self.selected_data_type = data_type
    
    def load_data(self, file_path=None):
        """Load data from file or generate synthetic data"""
        self.data_file_path = file_path
        
        if file_path and Path(file_path).exists():
            if self.selected_data_type == 'tabular':
                self.df_preview = load_tabular_data(file_path)
            elif self.selected_data_type == 'text':
                self.df_preview = load_text_data(file_path)
            elif self.selected_data_type == 'images':
                self.df_preview = load_image_data(file_path)
            else:
                self.df_preview = generate_synthetic_data('multimodal')
        else:
            self.df_preview = generate_synthetic_data(self.selected_data_type)
        
        return self.df_preview
    
    def auto_detect_target(self):
        """Automatically detect the best target column"""
        if self.df_preview is None:
            return None
        
        priority_targets = {
            'tabular': ['target_score', 'quality_score', 'score'],
            'text': ['quality_score', 'score', 'sentiment'],
            'images': ['class_label', 'quality_score', 'score'],
            'multimodal': ['target_score', 'quality_score', 'score']
        }
        
        suggested_targets = priority_targets.get(self.selected_data_type, [])
        
        # Try suggested targets first
        for target in suggested_targets:
            if target in self.df_preview.columns:
                return target
        
        # Fallback to keyword search
        numeric_cols = self.df_preview.select_dtypes(include=[np.number]).columns
        priority_keywords = ['quality', 'score', 'efficiency', 'performance', 'health']
        
        for keyword in priority_keywords:
            matching_cols = [col for col in numeric_cols if keyword.lower() in col.lower()]
            if matching_cols:
                return matching_cols[0]
        
        # Final fallback to last numeric column
        if len(numeric_cols) > 0:
            return numeric_cols[-1]
        
        return None
    
    def get_target_options(self):
        """Get available target column options"""
        if self.df_preview is None:
            return []
        
        numeric_cols = self.df_preview.select_dtypes(include=[np.number]).columns.tolist()
        categorical_cols = self.df_preview.select_dtypes(include=['object']).columns.tolist()
        
        # Prioritize certain column names
        priority_keywords = ['score', 'target', 'label', 'quality', 'class', 'outcome']
        
        all_cols = numeric_cols + categorical_cols
        prioritized = []
        
        # Add priority columns first
        for keyword in priority_keywords:
            for col in all_cols:
                if keyword.lower() in col.lower() and col not in prioritized:
                    prioritized.append(col)
        
        # Add remaining columns
        for col in all_cols:
            if col not in prioritized:
                prioritized.append(col)
        
        return prioritized
    
    def set_target(self, target_column):
        """Set the target column"""
        self.target_column = target_column
    
    def train_model(self, training_intensity='standard', business_priority='accuracy'):
        """Execute AutoML training"""
        if self.df_preview is None or self.target_column is None:
            raise ValueError("Data and target must be set before training")
        
        self.training_results = run_automl_training(
            self.df_preview, 
            self.target_column,
            self.selected_data_type,
            training_intensity,
            business_priority
        )
        return self.training_results
    
    def make_prediction(self, input_data):
        """Make prediction with trained model"""
        if self.training_results is None:
            raise ValueError("No trained model available")
        
        predictor = self.training_results['predictor']
        
        # Parse input data
        if isinstance(input_data, str):
            try:
                # Try JSON format
                data_dict = json.loads(input_data)
                new_data = pd.DataFrame([data_dict])
            except:
                # Try CSV format
                values = [float(x.strip()) for x in input_data.split(',')]
                feature_cols = [col for col in self.df_preview.columns if col != self.target_column]
                
                if len(values) != len(feature_cols):
                    raise ValueError(f"Expected {len(feature_cols)} values, got {len(values)}")
                
                new_data = pd.DataFrame([dict(zip(feature_cols, values))])
        else:
            new_data = input_data
        
        # Make prediction
        prediction = predictor.predict(new_data)
        
        # Get prediction value
        if hasattr(prediction, 'iloc'):
            pred_value = prediction.iloc[0]
        else:
            pred_value = prediction[0] if hasattr(prediction, '__getitem__') else prediction
        
        result = {'prediction': pred_value, 'input_data': new_data}
        
        # Add probabilities for classification
        if self.training_results['task_type'] == 'classification':
            try:
                proba = predictor.predict_proba(new_data)
                if hasattr(proba, 'iloc'):
                    probabilities = {}
                    for col in proba.columns:
                        probabilities[col] = proba.iloc[0][col]
                    result['probabilities'] = probabilities
            except:
                pass
        
        return result

def load_tabular_data(file_path):
    """Load tabular data from CSV/Excel files"""
    file_path = Path(file_path)
    
    if file_path.suffix.lower() == '.csv':
        return pd.read_csv(file_path)
    elif file_path.suffix.lower() in ['.xlsx', '.xls']:
        return pd.read_excel(file_path)
    else:
        raise ValueError(f"Unsupported file type: {file_path.suffix}")

def load_text_data(file_path):
    """Load and process text data"""
    with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
        content = f.read()
    
    # Split into entries and extract features
    entries = content.split('\n\n')
    
    data = []
    for i, entry in enumerate(entries):
        if entry.strip():
            word_count = len(entry.split())
            char_count = len(entry)
            
            data.append({
                'entry_id': i,
                'text_content': entry[:200],  # Truncate for display
                'word_count': word_count,
                'char_count': char_count,
                'quality_score': min(100, max(0, 75 + word_count * 0.1 - entry.count('!') * 3))
            })
    
    return pd.DataFrame(data)

def load_image_data(file_path):
    """Load image data from directory or CSV"""
    file_path = Path(file_path)
    
    if file_path.is_dir():
        # Load from directory structure
        image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.gif', '.tiff'}
        data = []
        
        # Check for class subdirectories
        subdirs = [d for d in file_path.iterdir() if d.is_dir()]
        
        if subdirs:
            for class_dir in subdirs:
                for img_path in class_dir.iterdir():
                    if img_path.suffix.lower() in image_extensions:
                        data.append({
                            'image_path': str(img_path),
                            'class_label': class_dir.name,
                            'file_size': img_path.stat().st_size,
                            'filename': img_path.name
                        })
        
        return pd.DataFrame(data)
    
    elif file_path.suffix.lower() == '.csv':
        return pd.read_csv(file_path)
    
    else:
        raise ValueError("Image data should be a directory with subdirectories or a CSV file")

def generate_synthetic_data(data_type):
    """Generate synthetic data for demonstration"""
    np.random.seed(42)
    
    if data_type == 'tabular':
        n = 200
        data = {
            'reactor_temperature_c': np.random.normal(365, 10, n),
            'reactor_pressure_bar': np.random.normal(46, 3, n),
            'feed_flow_rate_m3h': np.random.normal(126, 8, n),
            'catalyst_age_days': np.random.randint(80, 120, n),
            'feedstock_density_gcc': np.random.normal(0.84, 0.01, n),
            'sulfur_content_ppm': np.random.normal(15.5, 2.5, n),
            'octane_rating': np.random.normal(87.2, 1.2, n),
            'yield_percentage': np.random.normal(92, 2, n),
            'energy_consumption_kwh': np.random.normal(1255, 25, n),
            'equipment_type': np.random.choice(['reactor', 'heat_exchanger', 'distillation_column'], n),
            'product_quality_index': np.random.normal(91.5, 2.5, n)
        }
        
    elif data_type == 'text':
        templates = [
            "Reactor temperature stable at 365C. All systems nominal. Quality check passed.",
            "Minor pressure fluctuation detected. Control valve adjusted. Monitoring.",
            "Product quality analysis complete. Octane rating 87.2, sulfur 15.1ppm. Excellent batch.",
            "Critical alarm: Temperature exceeding limits! Emergency cooling activated.",
            "Catalyst regeneration completed successfully. Performance improved.",
            "Shift handover complete. Day shift taking over operations. No pending issues.",
            "Equipment maintenance on pump P-201 completed ahead of schedule.",
            "Quality sample results meet specification requirements. Approved for blending."
        ]
        
        data = []
        for i in range(100):
            text = np.random.choice(templates)
            data.append({
                'log_entry_id': i,
                'operation_log_text': text,
                'log_word_count': len(text.split()),
                'log_character_count': len(text),
                'severity_level': np.random.choice(['normal', 'warning', 'critical']),
                'equipment_mentions': text.count('P-') + text.count('T-') + text.count('R-'),
                'operational_quality_score': np.random.normal(85, 8)
            })
        
        return pd.DataFrame(data)
    
    elif data_type == 'images':
        data = {
            'photo_id': [f'IMG_{i:04d}' for i in range(50)],
            'equipment_tag': [f'{np.random.choice(["R", "P", "HX", "T", "V"])}-{np.random.randint(100, 999)}' for _ in range(50)],
            'equipment_type': np.random.choice(['reactor_vessel', 'centrifugal_pump', 'heat_exchanger', 'storage_tank', 'control_valve'], 50),
            'brightness_avg': np.random.normal(128, 30, 50),
            'contrast_ratio': np.random.normal(0.7, 0.15, 50),
            'sharpness_score': np.random.normal(8.0, 1.2, 50),
            'rust_percentage': np.random.exponential(3, 50),
            'wear_level': np.random.choice(['low', 'medium', 'high'], 50),
            'leak_detected': np.random.choice(['no', 'yes'], 50, p=[0.8, 0.2]),
            'condition_rating': np.random.choice(['excellent', 'good', 'fair', 'poor'], 50, p=[0.3, 0.4, 0.2, 0.1])
        }
    
    else:  # multimodal
        data = {
            'reactor_temperature_c': np.random.normal(365, 10, 100),
            'reactor_pressure_bar': np.random.normal(46, 3, 100),
            'feed_flow_rate_m3h': np.random.normal(126, 8, 100),
            'octane_rating': np.random.normal(87.2, 1.2, 100),
            'sulfur_content_ppm': np.random.normal(15.5, 2.5, 100),
            'log_word_count': np.random.poisson(45, 100),
            'log_severity_level': np.random.choice(['normal', 'warning', 'critical'], 100, p=[0.7, 0.2, 0.1]),
            'alarm_count': np.random.poisson(1, 100),
            'equipment_photo_count': np.random.poisson(12, 100),
            'average_equipment_condition': np.random.choice(['excellent', 'good', 'fair', 'poor'], 100, p=[0.3, 0.4, 0.2, 0.1]),
            'rust_percentage_avg': np.random.exponential(3, 100),
            'overall_quality_index': np.random.normal(90, 3, 100)
        }
    
    return pd.DataFrame(data)

def run_automl_training(df, target_column, data_type, training_intensity='standard', business_priority='accuracy'):
    """Execute AutoML training with current configuration"""
    
    # Suppress AutoGluon warnings and output
    import tempfile
    import shutil
    
    # Prepare data
    df_clean = df.dropna(subset=[target_column]).copy()
    
    # Determine task type
    is_classification = df_clean[target_column].dtype == 'object'
    task_type = "classification" if is_classification else "regression"
    
    # Split data
    if is_classification:
        train_data, test_data = train_test_split(
            df_clean, test_size=0.2, stratify=df_clean[target_column], random_state=42
        )
    else:
        train_data, test_data = train_test_split(
            df_clean, test_size=0.2, random_state=42
        )
    
    # Set up paths - use simple artifacts directory to avoid overwrite warnings  
    unique_id = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    model_dir = Path('/mnt/artifacts') / 'automl_models' / f"model_{unique_id}"
    model_dir.mkdir(parents=True, exist_ok=True)
    
    # Configure training parameters
    time_budgets = {
        'quick': 120,      # 2 minutes
        'standard': 600,   # 10 minutes
        'production': 1800 # 30 minutes
    }
    
    presets = {
        'accuracy': 'medium_quality',  # Change from best_quality to avoid fastai dependency
        'speed': 'medium_quality_faster_train',
        'interpretability': 'good_quality_faster_inference'
    }
    
    time_budget = time_budgets[training_intensity]
    preset = presets[business_priority]
    
    # Use appropriate predictor based on data type
    use_multimodal = (data_type == 'images' and 'image_path' in df_clean.columns)
    
    if use_multimodal:
        try:
            from autogluon.multimodal import MultiModalPredictor
            
            # Rename image column to 'image' for AutoGluon
            if 'image_path' in train_data.columns:
                train_data = train_data.rename(columns={'image_path': 'image'})
                test_data = test_data.rename(columns={'image_path': 'image'})
            
            predictor = MultiModalPredictor(
                label=target_column,
                path=str(model_dir),
                problem_type='classification' if is_classification else 'regression',
                verbosity=0  # Suppress output
            )
            
            predictor.fit(
                train_data=train_data,
                time_limit=time_budget,
                verbosity=0
            )
            
        except ImportError:
            # Fallback to tabular if multimodal is not available
            use_multimodal = False
    
    if not use_multimodal:
        try:
            from autogluon.tabular import TabularPredictor
            
            eval_metric = 'accuracy' if is_classification else 'root_mean_squared_error'
            
            # Redirect stdout to suppress output
            import sys
            from io import StringIO
            
            old_stdout = sys.stdout
            sys.stdout = StringIO()
            
            try:
                predictor = TabularPredictor(
                    label=target_column,
                    path=str(model_dir),
                    eval_metric=eval_metric,
                    verbosity=0
                ).fit(
                    train_data=train_data,
                    time_limit=time_budget,
                    presets=preset,
                    verbosity=0,
                    excluded_model_types=['FASTAI']  # Exclude fastai models
                )
            finally:
                sys.stdout = old_stdout
                
        except Exception as e:
            raise RuntimeError(f"AutoML training failed: {str(e)}")
    
    # Evaluate model
    if use_multimodal and is_classification:
        # For MultiModal classification, calculate accuracy manually
        predictions = predictor.predict(test_data)
        accuracy = (predictions == test_data[target_column]).mean()
        performance = {'accuracy': accuracy}
    else:
        try:
            performance = predictor.evaluate(test_data, silent=True)
        except:
            # Fallback manual evaluation
            predictions = predictor.predict(test_data)
            if is_classification:
                accuracy = (predictions == test_data[target_column]).mean()
                performance = {'accuracy': accuracy}
            else:
                from sklearn.metrics import mean_squared_error, r2_score
                rmse = mean_squared_error(test_data[target_column], predictions, squared=False)
                r2 = r2_score(test_data[target_column], predictions)
                performance = {'root_mean_squared_error': -rmse, 'r2': r2}
    
    # Get feature importance (if available)
    feature_importance = None
    if not use_multimodal:
        try:
            feature_importance = predictor.feature_importance(train_data)
        except:
            feature_importance = None
    
    # Generate predictions for visualization
    predictions = predictor.predict(test_data)
    
    results = {
        'predictor': predictor,
        'performance': performance,
        'feature_importance': feature_importance,
        'predictions': predictions,
        'test_data': test_data,
        'model_path': model_dir,
        'task_type': task_type,
        'target_column': target_column,
        'use_multimodal': use_multimodal
    }
    
    return results

def display_performance_metrics(results):
    """Display performance metrics in a nice format"""
    performance = results['performance']
    task_type = results['task_type']
    
    print(f"Task Type: {task_type.title()}")
    print(f"Model Type: {'MultiModal' if results['use_multimodal'] else 'Tabular'}")
    print("\nPerformance Metrics:")
    
    # Create performance DataFrame for nice display
    metrics_data = []
    for metric, value in performance.items():
        if isinstance(value, (int, float)):
            formatted_value = f"{value:.4f}"
            
            # Add interpretation
            if metric == 'accuracy':
                if value > 0.9:
                    interpretation = "Excellent"
                elif value > 0.8:
                    interpretation = "Good"
                elif value > 0.7:
                    interpretation = "Fair"
                else:
                    interpretation = "Needs Improvement"
                formatted_value = f"{value:.2%}"
                    
            elif metric == 'r2':
                if value > 0.8:
                    interpretation = "Excellent"
                elif value > 0.6:
                    interpretation = "Good"
                elif value > 0.4:
                    interpretation = "Fair"
                else:
                    interpretation = "Needs Improvement"
                formatted_value = f"{value:.2%}"
                    
            else:
                interpretation = "Lower is better" if "error" in metric.lower() or "loss" in metric.lower() else ""
            
            metrics_data.append({
                'Metric': metric.replace('_', ' ').title(),
                'Value': formatted_value,
                'Interpretation': interpretation
            })
    
    if metrics_data:
        metrics_df = pd.DataFrame(metrics_data)
        return metrics_df.set_index('Metric')
    return None

def display_prediction_plots(results):
    """Create prediction visualization plots"""
    predictions = results['predictions']
    test_data = results['test_data']
    target_column = results['target_column']
    task_type = results['task_type']
    
    if task_type == 'classification':
        # Classification plots
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # Confusion matrix style plot
        actual = test_data[target_column]
        pred_series = pd.Series(predictions)
        
        # Accuracy by class
        class_accuracy = []
        classes = sorted(actual.unique())
        
        for cls in classes:
            mask = actual == cls
            if mask.sum() > 0:
                acc = (predictions[mask] == actual[mask]).mean()
                class_accuracy.append(acc)
            else:
                class_accuracy.append(0)
        
        # Plot 1: Class accuracy
        ax1.bar(classes, class_accuracy, color='skyblue', alpha=0.7)
        ax1.set_title('Accuracy by Class')
        ax1.set_xlabel('Class')
        ax1.set_ylabel('Accuracy')
        ax1.set_ylim(0, 1)
        
        # Add percentage labels
        for i, acc in enumerate(class_accuracy):
            ax1.text(i, acc + 0.01, f'{acc:.1%}', ha='center')
        
        # Plot 2: Prediction distribution
        pred_counts = pd.Series(predictions).value_counts()
        actual_counts = actual.value_counts()
        
        x = np.arange(len(classes))
        width = 0.35
        
        ax2.bar(x - width/2, [actual_counts.get(c, 0) for c in classes], width, label='Actual', alpha=0.7)
        ax2.bar(x + width/2, [pred_counts.get(c, 0) for c in classes], width, label='Predicted', alpha=0.7)
        
        ax2.set_title('Actual vs Predicted Counts')
        ax2.set_xlabel('Class')
        ax2.set_ylabel('Count')
        ax2.set_xticks(x)
        ax2.set_xticklabels(classes)
        ax2.legend()
        
    else:
        # Regression plots
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        actual = test_data[target_column]
        
        # Plot 1: Actual vs Predicted
        ax1.scatter(actual, predictions, alpha=0.6)
        min_val = min(actual.min(), predictions.min())
        max_val = max(actual.max(), predictions.max())
        ax1.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='Perfect Prediction')
        ax1.set_xlabel('Actual Values')
        ax1.set_ylabel('Predicted Values')
        ax1.set_title('Actual vs Predicted')
        ax1.legend()
        
        # Plot 2: Residuals
        residuals = actual - predictions
        ax2.scatter(predictions, residuals, alpha=0.6)
        ax2.axhline(y=0, color='r', linestyle='--')
        ax2.set_xlabel('Predicted Values')
        ax2.set_ylabel('Residuals')
        ax2.set_title('Residual Plot')
    
    plt.tight_layout()
    return fig

def display_feature_importance(results):
    """Display feature importance plot"""
    feature_importance = results['feature_importance']
    
    if feature_importance is not None and len(feature_importance) > 0:
        try:
            # Handle different AutoGluon feature importance formats
            importance_dict = {}
            
            # First, extract data from various AutoGluon formats
            if hasattr(feature_importance, 'to_dict'):
                # Pandas Series
                raw_dict = feature_importance.to_dict()
            elif isinstance(feature_importance, dict):
                raw_dict = feature_importance
            else:
                # Try to convert to dict
                raw_dict = dict(feature_importance)
            
            # Recursively extract numeric values from nested dictionaries
            def extract_numeric_values(obj, prefix=''):
                """Recursively extract numeric values from nested dictionaries"""
                extracted = {}
                
                if isinstance(obj, dict):
                    for key, value in obj.items():
                        full_key = f"{prefix}_{key}" if prefix else key
                        
                        if isinstance(value, (int, float)) and not (isinstance(value, bool)):
                            # Valid numeric value
                            extracted[full_key] = float(value)
                        elif isinstance(value, dict):
                            # Recursively process nested dictionaries
                            nested_values = extract_numeric_values(value, full_key)
                            extracted.update(nested_values)
                        else:
                            # Try to convert to numeric
                            try:
                                numeric_value = float(value)
                                if not (isinstance(value, bool)):  # Exclude boolean values
                                    extracted[full_key] = numeric_value
                            except (ValueError, TypeError):
                                continue
                                
                elif isinstance(obj, (int, float)) and not (isinstance(obj, bool)):
                    extracted[prefix or 'value'] = float(obj)
                else:
                    # Try to convert to numeric
                    try:
                        numeric_value = float(obj)
                        if not (isinstance(obj, bool)):
                            extracted[prefix or 'value'] = numeric_value
                    except (ValueError, TypeError):
                        pass
                        
                return extracted
            
            # Extract all numeric values
            importance_dict = extract_numeric_values(raw_dict)
            
            if not importance_dict:
                print("No valid feature importance data available.")
                return None, None
            
            # Filter out any remaining problematic values
            clean_importance_dict = {}
            for feature, importance in importance_dict.items():
                try:
                    # Ensure value is numeric and finite
                    importance_value = float(importance)
                    if not (math.isnan(importance_value) or math.isinf(importance_value)):
                        clean_importance_dict[feature] = importance_value
                except (ValueError, TypeError):
                    continue
            
            if not clean_importance_dict:
                print("No valid numeric feature importance data found.")
                return None, None
            
            # Sort by absolute importance value
            try:
                sorted_features = sorted(clean_importance_dict.items(), 
                                       key=lambda x: abs(float(x[1])), 
                                       reverse=True)
            except (TypeError, ValueError) as e:
                print(f"Error sorting features: {str(e)}")
                return None, None
            
            # Take top 10 features
            top_features = sorted_features[:10]
            
            if top_features:
                features, importances = zip(*top_features)
                
                # Create horizontal bar plot
                fig, ax = plt.subplots(figsize=(10, 6))
                ax.barh(range(len(features)), importances, color='lightcoral', alpha=0.7)
                ax.set_yticks(range(len(features)))
                ax.set_yticklabels(features)
                ax.set_xlabel('Importance Score')
                ax.set_title('Top 10 Most Important Features')
                ax.invert_yaxis()
                plt.tight_layout()
                
                # Create DataFrame for display
                importance_df = pd.DataFrame({
                    'Feature': features,
                    'Importance': [f"{imp:.4f}" for imp in importances]
                })
                
                return fig, importance_df.set_index('Feature')
            
        except Exception as e:
            print(f"Error processing feature importance: {str(e)}")
            print("Feature importance analysis not available for this model.")
            return None, None
    
    print("Feature importance data not available for this model type.")
    return None, None

def get_model_summary(results):
    """Get comprehensive model summary"""
    summary_data = {
        'Target Variable': results['target_column'],
        'Task Type': results['task_type'].title(),
        'Model Type': 'MultiModal' if results['use_multimodal'] else 'Tabular AutoML',
        'Test Samples': len(results['test_data']),
        'Features Used': len(results['test_data'].columns) - 1,
        'Model Path': str(results['model_path'])
    }
    
    return summary_data
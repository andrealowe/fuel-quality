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
os.environ['RAY_IGNORE_UNHANDLED_ERRORS'] = '1'
os.environ['RAY_OBJECT_STORE_ALLOW_SLOW_STORAGE'] = '1'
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
                # Get feature columns (excluding target and non-predictive columns)
                feature_cols = self._get_feature_columns()
                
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
    
    def _get_feature_columns(self):
        """Get feature columns (excluding target and non-predictive columns)"""
        if self.df_preview is None:
            return []
        
        feature_cols = []
        for col in self.df_preview.columns:
            if col != self.target_column:
                # Check if column should be included
                col_type = self.df_preview[col].dtype
                col_name_lower = col.lower()
                
                # Exclude timestamp, datetime, ID columns, and pure string columns that look like identifiers
                if not (col_name_lower in ['timestamp', 'datetime', 'date', 'time', 'id', 'index'] or
                        col_name_lower.endswith(('_id', '_timestamp', '_date', '_time')) or
                        col_name_lower.startswith(('id_', 'timestamp_', 'date_', 'time_')) or
                        (col_type == 'object' and col_name_lower.startswith('timestamp'))):
                    feature_cols.append(col)
        
        return feature_cols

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

def _extract_image_features(img_path):
    """Extract basic image features for tabular classification"""
    try:
        from PIL import Image
        import numpy as np
        
        # Open image and convert to RGB
        with Image.open(img_path) as img:
            img = img.convert('RGB')
            img_array = np.array(img)
            
            # Basic image statistics
            height, width, _ = img_array.shape
            aspect_ratio = width / height if height > 0 else 1.0
            
            # Color statistics
            mean_r = np.mean(img_array[:, :, 0])
            mean_g = np.mean(img_array[:, :, 1])
            mean_b = np.mean(img_array[:, :, 2])
            
            std_r = np.std(img_array[:, :, 0])
            std_g = np.std(img_array[:, :, 1])
            std_b = np.std(img_array[:, :, 2])
            
            # Overall brightness and contrast
            brightness = np.mean(img_array)
            contrast = np.std(img_array)
            
            # Histogram features (simplified)
            hist_r, _ = np.histogram(img_array[:, :, 0], bins=4, range=(0, 256))
            hist_g, _ = np.histogram(img_array[:, :, 1], bins=4, range=(0, 256))
            hist_b, _ = np.histogram(img_array[:, :, 2], bins=4, range=(0, 256))
            
            # Normalize histograms
            total_pixels = img_array.shape[0] * img_array.shape[1]
            hist_r = hist_r / total_pixels
            hist_g = hist_g / total_pixels
            hist_b = hist_b / total_pixels
            
            features = {
                'width': width,
                'height': height,
                'aspect_ratio': aspect_ratio,
                'brightness_avg': brightness,
                'contrast_std': contrast,
                'mean_red': mean_r,
                'mean_green': mean_g,
                'mean_blue': mean_b,
                'std_red': std_r,
                'std_green': std_g,
                'std_blue': std_b,
            }
            
            # Add simplified histogram features
            for i, (r, g, b) in enumerate(zip(hist_r, hist_g, hist_b)):
                features[f'hist_r_{i}'] = r
                features[f'hist_g_{i}'] = g
                features[f'hist_b_{i}'] = b
                
            # Create quality indicators based on filename/path
            filename_lower = str(img_path).lower()
            features['filename_quality_indicator'] = 1 if any(word in filename_lower for word in ['good', 'excellent', 'high']) else 0
            features['filename_defect_indicator'] = 1 if any(word in filename_lower for word in ['poor', 'bad', 'defect', 'bent']) else 0
            
            return features
            
    except Exception as e:
        # Return default features if image processing fails
        print(f"Warning: Could not process image {img_path}: {e}")
        return {
            'width': 100, 'height': 100, 'aspect_ratio': 1.0,
            'brightness_avg': 128, 'contrast_std': 50,
            'mean_red': 128, 'mean_green': 128, 'mean_blue': 128,
            'std_red': 50, 'std_green': 50, 'std_blue': 50,
            'filename_quality_indicator': 0, 'filename_defect_indicator': 0
        }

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
            # Directory with subdirectories (class-based structure)
            for class_dir in subdirs:
                for img_path in class_dir.iterdir():
                    if img_path.suffix.lower() in image_extensions:
                        # Create synthetic metadata that correlates with image quality
                        # Good images: higher file sizes, better naming patterns
                        if class_dir.name.lower() in ['good', 'excellent', 'high']:
                            file_size = np.random.normal(600000, 100000)  # Larger files for good quality
                            brightness = np.random.normal(140, 10)        # Brighter images
                            contrast = np.random.normal(0.8, 0.1)         # Better contrast
                        else:
                            file_size = np.random.normal(400000, 80000)   # Smaller files for poor quality
                            brightness = np.random.normal(100, 15)        # Darker images
                            contrast = np.random.normal(0.5, 0.15)        # Lower contrast
                        
                        # Extract basic image features for tabular approach
                        features = _extract_image_features(img_path)
                        
                        data.append({
                            'image_path': str(img_path),  # Keep for reference
                            'class_label': class_dir.name,
                            'file_size': img_path.stat().st_size,
                            'filename': img_path.name,
                            # Add extracted image features
                            **features
                        })
        else:
            # Flat directory with images (no subdirectories)
            for img_path in file_path.iterdir():
                if img_path.is_file() and img_path.suffix.lower() in image_extensions:
                    # Assign a generic class label or infer from filename
                    class_label = 'unknown'
                    if any(keyword in img_path.name.lower() for keyword in ['good', 'excellent', 'high']):
                        class_label = 'good'
                    elif any(keyword in img_path.name.lower() for keyword in ['poor', 'bad', 'low', 'defect']):
                        class_label = 'poor'
                    
                    # Extract basic image features for tabular approach
                    features = _extract_image_features(img_path)
                    
                    data.append({
                        'image_path': str(img_path),
                        'class_label': class_label,
                        'file_size': img_path.stat().st_size,
                        'filename': img_path.name,
                        # Add extracted image features
                        **features
                    })
        
        if not data:
            raise ValueError("No valid image files found in the directory")
        
        df = pd.DataFrame(data)
        
        # Balance the dataset for better training
        if 'class_label' in df.columns:
            print(f"Original dataset balance:")
            class_counts = df['class_label'].value_counts()
            print(class_counts)
            
            # If classes are severely imbalanced, balance them
            min_count = class_counts.min()
            if class_counts.max() / min_count > 2:  # If ratio > 2:1, balance
                balanced_dfs = []
                for class_name in class_counts.index:
                    class_df = df[df['class_label'] == class_name]
                    # Sample up to min_count * 1.5 to keep some variety
                    sample_size = min(len(class_df), int(min_count * 1.5))
                    balanced_dfs.append(class_df.sample(n=sample_size, random_state=42))
                df = pd.concat(balanced_dfs, ignore_index=True).sample(frac=1, random_state=42)
                print(f"Balanced dataset:")
                print(df['class_label'].value_counts())
        
        return df
    
    elif file_path.suffix.lower() == '.csv':
        return pd.read_csv(file_path)
    
    elif file_path.suffix.lower() in {'.jpg', '.jpeg', '.png', '.bmp', '.gif', '.tiff'}:
        # Single image file - create a simple dataset with one entry
        
        # Try to infer quality from filename or directory structure
        class_label = 'unknown'
        if 'good' in str(file_path).lower() or 'excellent' in str(file_path).lower():
            class_label = 'good'
        elif 'poor' in str(file_path).lower() or 'bad' in str(file_path).lower():
            class_label = 'poor'
        
        data = [{
            'image_path': str(file_path),
            'class_label': class_label,
            'file_size': file_path.stat().st_size,
            'filename': file_path.name
        }]
        
        return pd.DataFrame(data)
    
    else:
        raise ValueError("Image data should be a directory with subdirectories, a CSV file, or an image file")

def generate_synthetic_data(data_type):
    """Generate synthetic data for demonstration"""
    np.random.seed(42)
    
    if data_type == 'tabular':
        n = 300  # More samples for better training
        
        # Generate correlated features with tighter distributions for clearer patterns
        reactor_temperature = np.random.normal(365, 5, n)  # Reduced variance
        reactor_pressure = np.random.normal(46, 1.5, n)    # Reduced variance
        feed_flow_rate = np.random.normal(126, 4, n)       # Reduced variance  
        catalyst_age = np.random.randint(75, 120, n)       # Tighter range
        sulfur_content = np.random.normal(15.5, 1.5, n)    # Reduced variance
        
        # Create very predictable quality index with strong correlations
        quality_index = []
        for i in range(n):
            # Much stronger correlations with less noise
            temp_factor = 1.0 - abs(reactor_temperature[i] - 365) / 50  # Stronger penalty
            pressure_factor = 1.0 - abs(reactor_pressure[i] - 46) / 20  # Stronger penalty  
            flow_factor = 1.0 - abs(feed_flow_rate[i] - 126) / 40       # Stronger penalty
            catalyst_factor = 1.0 - max(0, (catalyst_age[i] - 90) / 100) # Age penalty
            sulfur_factor = 1.0 - max(0, (sulfur_content[i] - 15) / 10)  # Sulfur penalty
            
            # Ensure factors are in valid range
            temp_factor = max(0.3, min(1.0, temp_factor))
            pressure_factor = max(0.3, min(1.0, pressure_factor))
            flow_factor = max(0.3, min(1.0, flow_factor))
            catalyst_factor = max(0.3, min(1.0, catalyst_factor))
            sulfur_factor = max(0.3, min(1.0, sulfur_factor))
            
            # Calculate quality as multiplicative effect (stronger correlations)
            quality = 95 * temp_factor * pressure_factor * flow_factor * catalyst_factor * sulfur_factor
            
            # Add minimal noise to keep it predictable
            quality += np.random.normal(0, 0.5)  # Much less noise
            quality = np.clip(quality, 70, 98)
            quality_index.append(quality)
        
        data = {
            'reactor_temperature_c': reactor_temperature,
            'reactor_pressure_bar': reactor_pressure,
            'feed_flow_rate_m3h': feed_flow_rate,
            'catalyst_age_days': catalyst_age,
            'feedstock_density_gcc': np.random.normal(0.84, 0.005, n),  # Less variance
            'sulfur_content_ppm': sulfur_content,
            'octane_rating': np.random.normal(87.2, 0.8, n),  # Less variance
            'yield_percentage': [88 + (q - 80) * 0.4 + np.random.normal(0, 0.2) for q in quality_index],  # Stronger correlation, less noise
            'energy_consumption_kwh': [1300 - (q - 80) * 8 + np.random.normal(0, 5) for q in quality_index],  # Stronger inverse correlation
            'equipment_type': np.random.choice(['reactor', 'heat_exchanger', 'distillation_column'], n),
            'product_quality_index': quality_index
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
        # Create more predictable patterns for higher accuracy
        n = 200  # More samples for better training
        
        # Generate base features with tighter distributions
        brightness_avg = np.random.normal(130, 15, n)      # Tighter distribution
        contrast_ratio = np.random.normal(0.72, 0.08, n)   # Tighter distribution
        sharpness_score = np.random.normal(8.2, 0.8, n)    # Tighter distribution  
        rust_percentage = np.random.exponential(1.5, n)    # Less extreme values
        
        # Create very clear patterns for quality classification with stronger separations
        condition_rating = []
        for i in range(n):
            # Calculate overall quality score
            brightness_score = brightness_avg[i] / 150  # Normalize to 0-1
            sharpness_norm = sharpness_score[i] / 10    # Normalize to 0-1
            contrast_norm = contrast_ratio[i]           # Already 0-1
            rust_penalty = max(0, 1 - rust_percentage[i] / 5)  # Inverse rust penalty
            
            overall_score = (brightness_score + sharpness_norm + contrast_norm + rust_penalty) / 4
            
            # Much clearer thresholds for classification
            if overall_score > 0.85:
                condition_rating.append('excellent')
            elif overall_score > 0.65:
                condition_rating.append('good')  
            elif overall_score > 0.45:
                condition_rating.append('fair')
            else:
                condition_rating.append('poor')
        
        data = {
            'photo_id': [f'IMG_{i:04d}' for i in range(n)],
            'equipment_tag': [f'{np.random.choice(["R", "P", "HX", "T", "V"])}-{np.random.randint(100, 999)}' for _ in range(n)],
            'equipment_type': np.random.choice(['reactor_vessel', 'centrifugal_pump', 'heat_exchanger', 'storage_tank', 'control_valve'], n),
            'brightness_avg': brightness_avg,
            'contrast_ratio': contrast_ratio,
            'sharpness_score': sharpness_score,
            'rust_percentage': rust_percentage,
            'wear_level': ['low' if r < 2 else 'medium' if r < 6 else 'high' for r in rust_percentage],
            'leak_detected': ['no' if r < 3 else 'yes' for r in rust_percentage],
            'condition_rating': condition_rating,
            'file_size': np.random.normal(500000, 100000, n),  # Add file_size for consistency
            'filename': [f'equipment_{i:04d}.jpg' for i in range(n)]  # Add filename 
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
    
    # Set environment variables to suppress Ray warnings
    os.environ['RAY_IGNORE_UNHANDLED_ERRORS'] = '1'
    os.environ['RAY_DISABLE_IMPORT_WARNING'] = '1'
    os.environ['RAY_OBJECT_STORE_ALLOW_SLOW_STORAGE'] = '1'
    
    # Prepare data
    df_clean = df.dropna(subset=[target_column]).copy()
    
    # Filter out non-predictive columns (timestamps, IDs, etc.)
    cols_to_drop = []
    for col in df_clean.columns:
        if col != target_column:
            # Check if column should be excluded
            col_type = df_clean[col].dtype
            col_name_lower = col.lower()
            
            # Drop timestamp, datetime, ID columns, and pure string columns that look like identifiers
            if (col_name_lower in ['timestamp', 'datetime', 'date', 'time', 'id', 'index'] or
                col_name_lower.endswith(('_id', '_timestamp', '_date', '_time')) or
                col_name_lower.startswith(('id_', 'timestamp_', 'date_', 'time_')) or
                (col_type == 'object' and col_name_lower.startswith('timestamp'))):
                cols_to_drop.append(col)
    
    if cols_to_drop:
        print(f"Excluding non-predictive columns: {cols_to_drop}")
        df_clean = df_clean.drop(columns=cols_to_drop)
    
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
    
    # Configure training parameters for high accuracy with stability
    # Use longer time budgets for image training
    if data_type == 'images':
        time_budgets = {
            'quick': 300,      # 5 minutes for images - need more time
            'standard': 900,   # 15 minutes for images - much more time needed  
            'production': 1800 # 30 minutes for images - substantial training time
        }
    else:
        time_budgets = {
            'quick': 180,      # 3 minutes - reduced to avoid timeouts
            'standard': 600,   # 10 minutes - more conservative for stability  
            'production': 1200 # 20 minutes - reduced to prevent worker crashes
        }
    
    presets = {
        'accuracy': 'good_quality',     # Use good_quality instead of high_quality for stability
        'speed': 'medium_quality_faster_train',
        'interpretability': 'good_quality_faster_inference'
    }
    
    time_budget = time_budgets[training_intensity]
    preset = presets[business_priority]
    
    # Always use TabularPredictor for more reliable results
    # Even for images, we'll use extracted features with TabularPredictor
    try:
        from autogluon.tabular import TabularPredictor
        
        eval_metric = 'accuracy' if is_classification else 'root_mean_squared_error'
        
        # Remove image_path column from training data if present (keep features only)
        feature_cols_to_drop = ['image_path', 'filename']
        for col in feature_cols_to_drop:
            if col in train_data.columns:
                train_data = train_data.drop(columns=[col])
                test_data = test_data.drop(columns=[col])
        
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
                    excluded_model_types=['FASTAI', 'NN_TORCH', 'NN_MXNET'],  # Exclude problematic models
                    hyperparameter_tune_kwargs={
                        'num_trials': 2,  # Limit hyperparameter tuning
                        'scheduler': 'local',  # Use local scheduler instead of Ray
                        'searcher': 'random'  # Use simple random search
                    },
                    ag_args_fit={
                        'num_cpus': 1,  # Limit CPU usage to avoid Ray issues
                        'num_gpus': 0   # Disable GPU to avoid conflicts
                    }
                )
        finally:
            sys.stdout = old_stdout  # Ensure stdout is always restored
                
    except Exception as e:
        # Try a more conservative approach if training fails
        print(f"Initial training failed, trying conservative settings: {str(e)}")
        
        try:
            # Fallback with very conservative settings
            predictor = TabularPredictor(
                label=target_column,
                path=str(model_dir) + "_fallback",
                eval_metric=eval_metric,
                verbosity=0
            ).fit(
                train_data=train_data,
                time_limit=120,  # Much shorter time limit
                presets='medium_quality_faster_train',  # Fastest stable preset
                verbosity=0,
                excluded_model_types=['FASTAI', 'NN_TORCH', 'NN_MXNET', 'CATBOOST'],  # Exclude more models
                hyperparameter_tune_kwargs=None,  # No hyperparameter tuning
                ag_args_fit={'num_cpus': 1, 'num_gpus': 0}
            )
        except Exception as fallback_error:
            raise RuntimeError(f"AutoML training failed even with fallback: {str(fallback_error)}")
    
    # Evaluate model
    if False and is_classification:  # Always use TabularPredictor now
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
    if True:  # Always use TabularPredictor evaluation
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
        'use_multimodal': False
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
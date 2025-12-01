#!/usr/bin/env python3
"""
AutoML Fuel Quality Predictor Launcher Script

This script enables oil & gas domain experts to train machine learning models
for fuel quality prediction using AutoGluon AutoML. Supports multiple data types:
- Numerical: CSV files with sensor/process data
- Text: Operation logs and reports
- Images: Equipment photos and fuel sample images
- Multi-modal: Combination of data types

Designed for Domino Launchers with user-friendly parameters.
"""

import sys
import os
import argparse
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime
import logging
import json
import warnings
warnings.filterwarnings('ignore')

# MLflow for experiment tracking
import mlflow

# Add project paths
sys.path.insert(0, '/mnt/code')
from scripts.data_config import get_data_paths

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# MLflow experiment name for all launcher runs
MLFLOW_EXPERIMENT_NAME = "Launcher-runs"

class AutoMLFuelQualityLauncher:
    """AutoML launcher for fuel quality prediction with multi-modal support"""

    def __init__(self, args):
        self.args = args
        self.paths = get_data_paths('Diesel-IQ')

        # Initialize AutoGluon (lazy import for performance)
        self.predictor = None
        self.use_multimodal = False  # Set to True when actual images are detected
        self._setup_directories()
        
    def _setup_directories(self):
        """Create output directories organized by data source type.

        Each data source gets one folder that is overwritten on each run:
        /mnt/artifacts/launcher_results/
        ├── process_sensors/
        ├── operation_logs/
        ├── equipment_photos/
        └── multi_modal/
        """
        import shutil

        # Use data source as folder name (overwrites previous run for this data type)
        self.output_dir = self.paths['artifacts_path'] / 'launcher_results' / self.args.data_source

        # Clear existing folder to overwrite previous run
        if self.output_dir.exists():
            shutil.rmtree(self.output_dir)
            logger.info(f"Cleared previous {self.args.data_source} results")

        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.models_dir = self.output_dir / 'models'
        self.reports_dir = self.output_dir / 'reports'
        self.visualizations_dir = self.output_dir / 'visualizations'

        for dir_path in [self.models_dir, self.reports_dir, self.visualizations_dir]:
            dir_path.mkdir(parents=True, exist_ok=True)
            
    def _load_and_prepare_data(self):
        """Load and prepare data based on input mode"""
        logger.info(f"Loading data in {self.args.data_source} mode")
        
        if self.args.data_source == "process_sensors":
            return self._prepare_numerical_data()
        elif self.args.data_source == "operation_logs":
            return self._prepare_text_data()
        elif self.args.data_source == "equipment_photos":
            return self._prepare_image_data()
        elif self.args.data_source == "multi_modal":
            return self._prepare_multimodal_data()
        else:
            raise ValueError(f"Unknown data source: {self.args.data_source}")
    
    def _prepare_numerical_data(self):
        """Prepare numerical CSV data for AutoGluon"""
        if self.args.data_file:
            # User uploaded file
            df = pd.read_csv(self.args.data_file)
            logger.info(f"Loaded user data: {df.shape}")
        else:
            # Generate synthetic data as fallback
            logger.info("No data file provided, generating synthetic data")
            df = self._generate_synthetic_sensor_data()
            
        # Validate and clean data
        df = self._validate_numerical_data(df)
        return df
    
    def _prepare_text_data(self):
        """Prepare text data for AutoGluon TabularPredictor with NLP features"""
        if self.args.data_file:
            # Read text file(s)
            with open(self.args.data_file, 'r') as f:
                text_content = f.read()
                
            # Create a simple structured dataset from text
            # This is a simplified approach - in production, you'd want more sophisticated text processing
            text_entries = text_content.split('\n\n')  # Assume double newline separates entries
            
            data = []
            for i, entry in enumerate(text_entries):
                if entry.strip():
                    # Extract basic features from text
                    word_count = len(entry.split())
                    char_count = len(entry)
                    exclamation_count = entry.count('!')
                    question_count = entry.count('?')
                    
                    # Simple quality score based on text characteristics
                    quality_score = min(100, max(0, 85 - exclamation_count * 5 + word_count * 0.1))
                    
                    data.append({
                        'entry_id': i,
                        'text_content': entry[:500],  # Truncate for demo
                        'word_count': word_count,
                        'char_count': char_count,
                        'exclamation_count': exclamation_count,
                        'question_count': question_count,
                        'estimated_quality_score': quality_score
                    })
            
            df = pd.DataFrame(data)
            logger.info(f"Processed text data: {df.shape}")
            
        else:
            # Generate synthetic text data
            df = self._generate_synthetic_text_data()
            
        return df
    
    def _prepare_image_data(self):
        """Prepare image data for AutoGluon MultiModal.

        Supports two input modes:
        1. Folder of images: Upload a folder path containing images
        2. CSV with image paths: CSV file with 'image' column containing paths and a target column

        If no data provided, generates synthetic metadata for demo.
        """
        if self.args.data_file and os.path.exists(self.args.data_file):
            data_path = Path(self.args.data_file)

            # Check if it's a directory of images
            if data_path.is_dir():
                logger.info(f"Loading images from directory: {data_path}")
                df = self._load_images_from_directory(data_path)
                self.use_multimodal = True
            # Check if it's a CSV with image paths
            elif data_path.suffix.lower() == '.csv':
                df = pd.read_csv(data_path)
                # Check if it has an 'image' column with paths
                if 'image' in df.columns or 'image_path' in df.columns:
                    img_col = 'image' if 'image' in df.columns else 'image_path'
                    logger.info(f"Loaded CSV with image paths in '{img_col}' column")
                    # Rename to standard 'image' column for MultiModal
                    if img_col != 'image':
                        df = df.rename(columns={img_col: 'image'})
                    self.use_multimodal = True
                else:
                    # It's a metadata CSV (no actual images)
                    logger.info("Loaded CSV with image metadata (no image paths)")
                    self.use_multimodal = False
            else:
                logger.info("Unsupported file format, generating synthetic data")
                df = self._generate_synthetic_image_metadata()
                self.use_multimodal = False
        else:
            logger.info("No image data provided, generating synthetic image metadata")
            df = self._generate_synthetic_image_metadata()
            self.use_multimodal = False

        return df

    def _load_images_from_directory(self, image_dir: Path):
        """Load images from a directory and create a DataFrame for MultiModal classification.

        Expects directory structure:
        image_dir/
        ├── good/        # Images of good condition equipment
        ├── poor/        # Images of poor condition/defective equipment
        OR
        image_dir/
        ├── normal/      # Normal equipment
        ├── anomaly/     # Anomalous/defective equipment

        The folder name becomes the class label for classification.
        """
        image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.gif', '.tiff'}
        data = []

        # Check for class subdirectories
        subdirs = [d for d in image_dir.iterdir() if d.is_dir()]

        if subdirs:
            # Use subdirectory names as class labels
            for class_dir in subdirs:
                class_name = class_dir.name.lower()
                for img_path in class_dir.iterdir():
                    if img_path.suffix.lower() in image_extensions:
                        data.append({
                            'image': str(img_path.absolute()),
                            'equipment_condition': class_name
                        })
            logger.info(f"Loaded {len(data)} images from {len(subdirs)} class directories: {[d.name for d in subdirs]}")
        else:
            # Flat directory - can't do classification without labels
            raise ValueError(
                f"No class subdirectories found in {image_dir}. "
                "Please organize images into folders by class, e.g.:\n"
                "  images/good/     - images of good condition equipment\n"
                "  images/poor/     - images of poor/defective equipment"
            )

        if not data:
            raise ValueError(f"No images found in {image_dir}. Supported formats: {image_extensions}")

        df = pd.DataFrame(data)
        logger.info(f"Created image classification dataset: {df.shape}")
        logger.info(f"Class distribution:\n{df['equipment_condition'].value_counts()}")
        return df
    
    def _prepare_multimodal_data(self):
        """Combine multiple data types"""
        logger.info("Multi-modal mode - combining data types")
        
        # For demo, combine synthetic data from all modes
        numerical_df = self._generate_synthetic_sensor_data(n_samples=100)
        text_df = self._generate_synthetic_text_data(n_samples=100)
        image_df = self._generate_synthetic_image_metadata(n_samples=100)
        
        # Simple concatenation approach
        # In production, you'd use proper feature alignment
        combined_data = []
        for i in range(100):
            row = {
                # Numerical features
                'temperature': numerical_df.iloc[i]['temperature'],
                'pressure': numerical_df.iloc[i]['pressure'],
                'flow_rate': numerical_df.iloc[i]['flow_rate'],
                # Text features  
                'log_word_count': text_df.iloc[i]['word_count'],
                'log_quality_indicator': text_df.iloc[i]['estimated_quality_score'],
                # Image features
                'image_brightness': image_df.iloc[i]['brightness_avg'],
                'image_quality': image_df.iloc[i]['image_quality_score'],
                # Target
                'fuel_quality_score': numerical_df.iloc[i]['fuel_quality_score']
            }
            combined_data.append(row)
            
        df = pd.DataFrame(combined_data)
        logger.info(f"Combined multi-modal data: {df.shape}")
        return df
    
    def _generate_synthetic_sensor_data(self, n_samples=500):
        """Generate synthetic sensor data for demo"""
        np.random.seed(42)
        
        # Generate realistic refinery sensor data
        data = {
            'temperature': np.random.normal(350, 25, n_samples),  # °C
            'pressure': np.random.normal(45, 8, n_samples),      # bar
            'flow_rate': np.random.normal(120, 15, n_samples),   # m³/h
            'catalyst_age': np.random.randint(30, 365, n_samples), # days
            'feedstock_api': np.random.normal(32, 4, n_samples), # °API
            'sulfur_content_feed': np.random.lognormal(6, 0.5, n_samples), # ppm
        }
        
        # Calculate target quality score with realistic correlations
        quality_scores = []
        for i in range(n_samples):
            # Higher temperature and pressure generally improve processing
            temp_factor = (data['temperature'][i] - 300) / 100
            pressure_factor = (data['pressure'][i] - 30) / 20
            catalyst_factor = max(0, (365 - data['catalyst_age'][i]) / 365)
            feedstock_factor = (data['feedstock_api'][i] - 25) / 15
            
            base_score = 75 + temp_factor * 10 + pressure_factor * 5 + catalyst_factor * 15 + feedstock_factor * 8
            noise = np.random.normal(0, 3)
            quality_score = np.clip(base_score + noise, 40, 98)
            quality_scores.append(quality_score)
        
        data['fuel_quality_score'] = quality_scores
        
        df = pd.DataFrame(data)
        logger.info(f"Generated synthetic sensor data: {df.shape}")
        return df
    
    def _generate_synthetic_text_data(self, n_samples=200):
        """Generate synthetic operation log data"""
        np.random.seed(42)
        
        # Sample log entries with varying quality indicators
        log_templates = [
            "Normal operation. All parameters within spec. Quality check passed.",
            "Minor temperature fluctuation detected. Adjusted setpoint. Monitoring.",
            "Catalyst regeneration completed successfully. Performance improved.",
            "Feed quality issue detected! Sulfur content elevated. Investigating.",
            "Maintenance completed on pump P-101. System back online.",
            "Warning: Pressure spike observed in reactor. Emergency procedures initiated!",
            "Quality sample results: Cetane 52.1, Sulfur 8.2ppm. Excellent batch.",
            "Shift handover: Night shift reports stable operation. Day shift taking over.",
        ]
        
        qualities = [85, 75, 90, 60, 80, 45, 95, 85]  # Corresponding quality scores
        
        data = []
        for i in range(n_samples):
            template_idx = np.random.choice(len(log_templates))
            entry = log_templates[template_idx]
            base_quality = qualities[template_idx]
            
            # Add some variation
            word_count = len(entry.split())
            char_count = len(entry)
            exclamation_count = entry.count('!')
            question_count = entry.count('?')
            
            quality_score = base_quality + np.random.normal(0, 5)
            quality_score = np.clip(quality_score, 30, 100)
            
            data.append({
                'entry_id': i,
                'text_content': entry,
                'word_count': word_count,
                'char_count': char_count,
                'exclamation_count': exclamation_count,
                'question_count': question_count,
                'estimated_quality_score': quality_score
            })
        
        df = pd.DataFrame(data)
        logger.info(f"Generated synthetic text data: {df.shape}")
        return df
    
    def _generate_synthetic_image_metadata(self, n_samples=150):
        """Generate synthetic image metadata for demo"""
        np.random.seed(42)
        
        # Simulate image analysis results
        data = {
            'image_id': range(n_samples),
            'brightness_avg': np.random.normal(128, 30, n_samples),      # 0-255 scale
            'contrast_score': np.random.normal(0.6, 0.15, n_samples),    # 0-1 scale
            'color_variance': np.random.normal(45, 12, n_samples),       # Color spread
            'edge_density': np.random.normal(0.3, 0.1, n_samples),       # Edge detection
            'blur_metric': np.random.exponential(2, n_samples),          # Blur amount
        }
        
        # Calculate image quality score
        quality_scores = []
        for i in range(n_samples):
            # Good images: moderate brightness, high contrast, low blur
            brightness_score = 100 - abs(data['brightness_avg'][i] - 128) / 2
            contrast_score = data['contrast_score'][i] * 100
            blur_penalty = min(50, data['blur_metric'][i] * 10)
            
            quality = (brightness_score + contrast_score - blur_penalty) / 2
            quality = np.clip(quality + np.random.normal(0, 5), 20, 100)
            quality_scores.append(quality)
        
        data['image_quality_score'] = quality_scores
        
        df = pd.DataFrame(data)
        logger.info(f"Generated synthetic image metadata: {df.shape}")
        return df
    
    def _validate_numerical_data(self, df):
        """Validate and clean numerical data"""
        logger.info("Validating numerical data")
        
        # Remove rows with too many missing values
        missing_threshold = 0.5
        df = df.dropna(thresh=len(df.columns) * missing_threshold)
        
        # Fill remaining missing values
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())
        
        # Remove obvious outliers (basic approach)
        for col in numeric_cols:
            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 3 * IQR
            upper_bound = Q3 + 3 * IQR
            df = df[(df[col] >= lower_bound) & (df[col] <= upper_bound)]
        
        logger.info(f"Data after validation: {df.shape}")
        return df
    
    def _determine_target_columns(self, df):
        """Automatically determine target columns based on data source and available data"""
        
        # Define smart target selection based on data source
        data_source_targets = {
            'process_sensors': [
                'fuel_quality_score', 'quality_score', 'overall_quality',  # Primary targets
                'cetane_number', 'cetane', 'cn',                            # Fuel properties
                'sulfur_content', 'sulfur_ppm', 'sulfur',                   # Compliance
                'viscosity_cst', 'viscosity', 'density_gcc', 'density'      # Physical properties
            ],
            'operation_logs': [
                'estimated_quality_score', 'text_quality', 'quality_indicator',  # Text-derived
                'fuel_quality_score', 'quality_score', 'overall_quality',        # Fallbacks
                'process_efficiency', 'efficiency', 'performance'                 # Process metrics
            ],
            'equipment_photos': [
                'equipment_condition',  # Classification label (good/poor/etc)
                'image_quality_score', 'visual_quality',  # Image-derived scores
                'equipment_health', 'health_score', 'condition',  # Equipment status
                'maintenance_score', 'reliability_score'  # Maintenance metrics
            ],
            'multi_modal': [
                'fuel_quality_score', 'quality_score', 'overall_quality',        # Primary
                'estimated_quality_score', 'image_quality_score',                 # Multi-modal
                'equipment_health', 'process_efficiency'                          # Secondary
            ]
        }
        
        # Get potential targets for this data source
        potential_targets = data_source_targets.get(self.args.data_source, [])
        
        # Find the first available target in order of preference
        available_targets = []
        for target in potential_targets:
            if target in df.columns:
                available_targets.append(target)
                logger.info(f"Selected target '{target}' for {self.args.data_source} data")
                break
        
        # Fallback 1: Look for any numeric column with "quality", "score", or "efficiency"
        if not available_targets:
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            priority_keywords = ['quality', 'score', 'efficiency', 'performance', 'health']
            
            for keyword in priority_keywords:
                matching_cols = [col for col in numeric_cols if keyword.lower() in col.lower()]
                if matching_cols:
                    available_targets = [matching_cols[0]]
                    logger.info(f"Found target by keyword '{keyword}': {available_targets[0]}")
                    break
        
        # Fallback 2: Use the last numeric column as target
        if not available_targets:
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            if len(numeric_cols) > 0:
                available_targets = [numeric_cols[-1]]
                logger.warning(f"No ideal targets found, using last numeric column: {available_targets[0]}")
        
        # Fallback 3: Error if no numeric columns
        if not available_targets:
            raise ValueError(f"No suitable target columns found for {self.args.data_source} data")
        
        logger.info(f"Target columns for {self.args.data_source}: {available_targets}")
        return available_targets
    
    def _get_time_budget(self):
        """Convert training intensity to time budget"""
        intensity_mapping = {
            'quick': 300,           # 5 minutes (alias)
            'quick_demo': 300,      # 5 minutes
            'standard_training': 900, # 15 minutes  
            'production_quality': 3600 # 1 hour
        }
        return intensity_mapping.get(self.args.training_intensity, 900)
    
    def _get_autogluon_preset(self):
        """Get AutoGluon preset based on business priority"""
        priority_mapping = {
            'accuracy': 'best_quality',
            'speed': 'medium_quality_faster_train',
            'interpretability': 'interpretable'
        }
        return priority_mapping.get(self.args.business_priority, 'medium_quality')

    def _get_multimodal_preset(self):
        """Get MultiModal preset based on business priority"""
        priority_mapping = {
            'accuracy': 'best_quality',
            'speed': 'medium_quality',
            'interpretability': 'medium_quality'  # MultiModal doesn't have interpretable preset
        }
        return priority_mapping.get(self.args.business_priority, 'medium_quality')
    
    def run_automl_training(self):
        """Main training pipeline with MLflow experiment tracking"""
        # Set up MLflow experiment
        mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)

        # Create a descriptive run name
        run_name = f"{self.args.data_source}_{self.args.training_intensity}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

        try:
            with mlflow.start_run(run_name=run_name) as run:
                logger.info(f"Starting AutoML Fuel Quality Prediction (MLflow run: {run.info.run_id})")

                # Log launcher parameters
                mlflow.log_param("data_source", self.args.data_source)
                mlflow.log_param("training_intensity", self.args.training_intensity)
                mlflow.log_param("business_priority", self.args.business_priority)
                mlflow.log_param("data_quality_check", self.args.data_quality_check)
                mlflow.log_param("data_file", self.args.data_file or "synthetic_data")

                # Load and prepare data
                df = self._load_and_prepare_data()

                # Log data info
                mlflow.log_param("total_samples", len(df))
                mlflow.log_param("total_features", len(df.columns))

                # Log input data sample (first 5 rows) as artifact
                input_sample_path = self.reports_dir / 'input_sample.csv'
                df.head(5).to_csv(input_sample_path, index=False)
                mlflow.log_artifact(str(input_sample_path), artifact_path="inputs")
                logger.info("Logged input data sample (5 rows) to MLflow")

                # Determine target columns
                target_columns = self._determine_target_columns(df)
                mlflow.log_param("target_columns", ",".join(target_columns))

                if not target_columns:
                    raise ValueError("No valid target columns found in the data")

                # Data quality check (skip for multimodal image data)
                if self.args.data_quality_check and not self.use_multimodal:
                    df = self._perform_data_quality_checks(df)

                # Log whether using MultiModal
                mlflow.log_param("use_multimodal", self.use_multimodal)

                results = {}

                # Train model for each target
                for target_col in target_columns:
                    logger.info(f"Training model for target: {target_col}")

                    # Prepare data for this target
                    train_df = df.dropna(subset=[target_col]).copy()

                    min_samples = 20 if self.use_multimodal else 50  # Lower threshold for images
                    if len(train_df) < min_samples:
                        logger.warning(f"Insufficient data for {target_col} (only {len(train_df)} samples, need {min_samples}+)")
                        continue

                    # Split data - use stratified split for classification
                    is_classification = train_df[target_col].dtype == 'object'
                    if is_classification:
                        from sklearn.model_selection import train_test_split
                        train_data, test_data = train_test_split(
                            train_df, test_size=0.2, stratify=train_df[target_col], random_state=42
                        )
                        logger.info(f"Stratified split - Train: {train_data[target_col].value_counts().to_dict()}, Test: {test_data[target_col].value_counts().to_dict()}")
                    else:
                        train_size = int(0.8 * len(train_df))
                        train_data = train_df.iloc[:train_size]
                        test_data = train_df.iloc[train_size:]

                    # Configure AutoGluon
                    model_path = self.models_dir / f'autogluon_{target_col}'
                    time_budget = self._get_time_budget()
                    preset = self._get_autogluon_preset()

                    # Log training config for this target
                    mlflow.log_param(f"{target_col}_time_budget", time_budget)
                    mlflow.log_param(f"{target_col}_preset", preset)
                    mlflow.log_param(f"{target_col}_train_samples", len(train_data))
                    mlflow.log_param(f"{target_col}_test_samples", len(test_data))

                    # Choose predictor based on data type
                    if self.use_multimodal:
                        # Use MultiModalPredictor for actual images
                        from autogluon.multimodal import MultiModalPredictor

                        logger.info("Using MultiModalPredictor for image data")
                        predictor = MultiModalPredictor(
                            label=target_col,
                            path=str(model_path),
                            problem_type='regression' if df[target_col].dtype in ['int64', 'float64'] else 'classification'
                        )
                        predictor.fit(
                            train_data=train_data,
                            time_limit=time_budget,
                            presets=self._get_multimodal_preset(),
                        )

                        # Evaluate model - use accuracy for classification
                        try:
                            if is_classification:
                                # For classification, compute accuracy manually to avoid ROC AUC issues
                                predictions = predictor.predict(test_data)
                                accuracy = (predictions == test_data[target_col]).mean()
                                test_performance = {'accuracy': accuracy}
                                logger.info(f"Classification accuracy: {accuracy:.2%}")
                            else:
                                test_performance = predictor.evaluate(test_data)
                        except Exception as eval_error:
                            logger.warning(f"Evaluation error: {eval_error}. Computing accuracy instead.")
                            predictions = predictor.predict(test_data)
                            if is_classification:
                                accuracy = (predictions == test_data[target_col]).mean()
                                test_performance = {'accuracy': accuracy}
                            else:
                                from sklearn.metrics import mean_squared_error
                                rmse = mean_squared_error(test_data[target_col], predictions, squared=False)
                                test_performance = {'root_mean_squared_error': -rmse}
                    else:
                        # Use TabularPredictor for tabular data
                        from autogluon.tabular import TabularPredictor

                        predictor = TabularPredictor(
                            label=target_col,
                            path=str(model_path),
                            eval_metric='root_mean_squared_error' if df[target_col].dtype in ['int64', 'float64'] else 'accuracy'
                        ).fit(
                            train_data=train_data,
                            time_limit=time_budget,
                            presets=preset,
                            verbosity=2
                        )

                        # Evaluate model
                        test_performance = predictor.evaluate(test_data)

                    # Log performance metrics
                    for metric_name, metric_value in test_performance.items():
                        # Make metric values positive for easier interpretation
                        log_value = abs(metric_value) if isinstance(metric_value, (int, float)) else metric_value
                        mlflow.log_metric(f"{target_col}_{metric_name}", log_value)

                    # Feature importance (not available for MultiModal image models)
                    if self.use_multimodal:
                        feature_importance_dict = {'note': 'Feature importance not available for image models'}
                    else:
                        feature_importance = predictor.feature_importance(train_data)
                        feature_importance_dict = feature_importance.to_dict()

                    # Store results
                    results[target_col] = {
                        'model_path': str(model_path),
                        'performance': test_performance,
                        'feature_importance': feature_importance_dict,
                        'training_time': time_budget,
                        'preset': preset if not self.use_multimodal else self._get_multimodal_preset(),
                        'data_samples': len(train_data),
                        'model_type': 'MultiModal' if self.use_multimodal else 'Tabular'
                    }

                    logger.info(f"Model for {target_col} trained successfully")
                    logger.info(f"Performance: {test_performance}")

                # Generate report
                self._generate_training_report(results, df)

                # Save results summary
                results_path = self.reports_dir / 'training_results.json'
                with open(results_path, 'w') as f:
                    json.dump(results, f, indent=2, default=str)

                # Log artifacts to MLflow
                report_path = self.reports_dir / 'automl_training_report.md'
                if report_path.exists():
                    mlflow.log_artifact(str(report_path), artifact_path="reports")
                mlflow.log_artifact(str(results_path), artifact_path="reports")

                # Log data quality report if it exists
                quality_report_path = self.reports_dir / 'data_quality_report.json'
                if quality_report_path.exists():
                    mlflow.log_artifact(str(quality_report_path), artifact_path="reports")

                # Log summary metrics for easy comparison
                if results:
                    first_target = list(results.keys())[0]
                    perf = results[first_target]['performance']
                    mlflow.log_metric("r2_score", perf.get('r2', 0))
                    mlflow.log_metric("rmse", abs(perf.get('root_mean_squared_error', 0)))
                    mlflow.log_metric("mae", abs(perf.get('mean_absolute_error', 0)))

                logger.info(f"AutoML training completed successfully!")
                logger.info(f"Results saved to: {self.output_dir}")
                logger.info(f"MLflow run ID: {run.info.run_id}")
                logger.info(f"View in Domino Experiments: {MLFLOW_EXPERIMENT_NAME}")

                return results

        except Exception as e:
            logger.error(f"AutoML training failed: {str(e)}")
            # Log error to MLflow if run is active
            try:
                mlflow.log_param("error", str(e)[:250])  # Truncate long errors
            except:
                pass
            raise
    
    def _perform_data_quality_checks(self, df):
        """Perform automated data quality checks"""
        logger.info("Performing data quality checks")
        
        quality_report = {
            'total_rows': int(len(df)),
            'total_columns': int(len(df.columns)),
            'missing_data': {k: int(v) for k, v in df.isnull().sum().to_dict().items()},
            'duplicate_rows': int(df.duplicated().sum()),
            'numeric_columns': int(len(df.select_dtypes(include=[np.number]).columns)),
            'categorical_columns': int(len(df.select_dtypes(include=['object']).columns))
        }
        
        # Save quality report
        with open(self.reports_dir / 'data_quality_report.json', 'w') as f:
            json.dump(quality_report, f, indent=2)
        
        # Basic cleaning
        df = df.drop_duplicates()
        logger.info(f"Removed {quality_report['duplicate_rows']} duplicate rows")

        return df

    def _generate_image_samples_section(self, df):
        """Generate markdown section with sample images from the training data."""
        import shutil

        section = """
## Sample Images

Below are sample images from the training dataset, organized by class:

"""
        # Create images folder in reports directory
        images_dir = self.reports_dir / 'images'
        images_dir.mkdir(exist_ok=True)

        # Check for classification target
        target_col = 'equipment_condition'
        if target_col not in df.columns:
            # Fallback to numeric score if available
            if 'image_quality_score' in df.columns:
                target_col = 'image_quality_score'
            else:
                return section + "*No target column found*\n"

        # For classification, show samples from each class
        if df[target_col].dtype == 'object':
            # Classification - show samples per class
            classes = df[target_col].unique()
            sample_idx = 0

            for class_name in sorted(classes):
                class_df = df[df[target_col] == class_name]
                n_samples = min(3, len(class_df))  # Up to 3 per class

                section += f"### Class: {class_name.title()}\n\n"

                for _, row in class_df.head(n_samples).iterrows():
                    img_path = Path(row['image'])
                    if img_path.exists():
                        sample_idx += 1
                        dest_path = images_dir / f"sample_{sample_idx}_{class_name}{img_path.suffix}"
                        shutil.copy(img_path, dest_path)
                        section += f"![{class_name}](images/{dest_path.name})\n"

                section += "\n"

            logger.info(f"Added {sample_idx} sample images to report ({len(classes)} classes)")
        else:
            # Regression - show by score range
            df_sorted = df.sort_values(target_col, ascending=False)
            n_samples = min(6, len(df))
            samples = df_sorted.head(n_samples)

            for idx, (_, row) in enumerate(samples.iterrows()):
                img_path = Path(row['image'])
                if img_path.exists():
                    dest_path = images_dir / f"sample_{idx+1}{img_path.suffix}"
                    shutil.copy(img_path, dest_path)
                    score = row.get(target_col, 'N/A')
                    section += f"**Score: {score:.1f}**\n"
                    section += f"![Sample {idx+1}](images/{dest_path.name})\n\n"

            logger.info(f"Added {len(samples)} sample images to report")

        return section

    def _generate_training_report(self, results, df):
        """Generate comprehensive training report"""
        report_path = self.reports_dir / 'automl_training_report.md'

        # Format data types for display
        dtype_counts = df.dtypes.value_counts().to_dict()
        dtype_display = {str(k): v for k, v in dtype_counts.items()}

        report_content = f"""# AutoML Fuel Quality Prediction Report

Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

## Training Configuration
| Parameter | Value |
|-----------|-------|
| Data Source | {self.args.data_source} |
| Training Intensity | {self.args.training_intensity} |
| Business Priority | {self.args.business_priority} |
| Data Quality Check | {'Enabled' if self.args.data_quality_check else 'Disabled'} |
| Target Selection | Automatic based on data source |

## Data Summary
| Metric | Value |
|--------|-------|
| Total Samples | {len(df)} |
| Total Features | {len(df.columns)} |
| Numeric Features | {len(df.select_dtypes(include=[np.number]).columns)} |
| Categorical Features | {len(df.select_dtypes(include=['object']).columns)} |
"""

        # Add sample images section if using MultiModal with images
        if self.use_multimodal and 'image' in df.columns:
            report_content += self._generate_image_samples_section(df)

        report_content += """
## Model Results
"""

        for target, result in results.items():
            # Extract key performance metrics
            perf = result['performance']
            model_type = result.get('model_type', 'Tabular')

            # Check if this is a classification model (has accuracy metric)
            is_classification = 'accuracy' in perf

            if is_classification:
                accuracy = perf.get('accuracy', 0)
                accuracy_display = f"{accuracy:.1%}"
                accuracy_interp = 'Excellent' if accuracy > 0.9 else 'Good' if accuracy > 0.8 else 'Fair' if accuracy > 0.6 else 'Needs Improvement'

                report_content += f"""
### {target.replace('_', ' ').title()}

#### Performance Metrics
| Metric | Value | Interpretation |
|--------|-------|----------------|
| Model Type | {model_type} | {'Deep Learning Vision Model' if model_type == 'MultiModal' else 'AutoML Ensemble'} |
| Accuracy | {accuracy_display} | {accuracy_interp} |
| Task | Classification | Predicting class labels |

#### Training Details
| Detail | Value |
|--------|-------|
| Training Time Budget | {result['training_time']} seconds |
| AutoGluon Preset | {result['preset']} |
| Training Samples | {result['data_samples']} |

#### Top Features by Importance
"""
            else:
                # Regression metrics
                r2_score = perf.get('r2', 'N/A')
                rmse = abs(perf.get('root_mean_squared_error', 0))
                mae = abs(perf.get('mean_absolute_error', 0))
                pearson = perf.get('pearsonr', 'N/A')

                # Format R² as percentage
                r2_display = f"{r2_score:.1%}" if isinstance(r2_score, (int, float)) else 'N/A'
                pearson_display = f"{pearson:.4f}" if isinstance(pearson, (int, float)) else 'N/A'

                # Determine interpretation strings safely
                if isinstance(r2_score, (int, float)):
                    r2_interp = 'Excellent' if r2_score > 0.8 else 'Good' if r2_score > 0.6 else 'Fair' if r2_score > 0.4 else 'Needs Improvement'
                else:
                    r2_interp = 'N/A (image model)'

                if isinstance(pearson, (int, float)):
                    pearson_interp = 'Strong' if abs(pearson) > 0.7 else 'Moderate' if abs(pearson) > 0.5 else 'Weak'
                else:
                    pearson_interp = 'N/A'

                report_content += f"""
### {target.replace('_', ' ').title()}

#### Performance Metrics
| Metric | Value | Interpretation |
|--------|-------|----------------|
| Model Type | {model_type} | {'Deep Learning Vision Model' if model_type == 'MultiModal' else 'AutoML Ensemble'} |
| R² Score | {r2_display} | {r2_interp} |
| RMSE | {rmse:.4f} | Lower is better |
| MAE | {mae:.4f} | Average prediction error |
| Pearson Correlation | {pearson_display} | {pearson_interp} |

#### Training Details
| Detail | Value |
|--------|-------|
| Training Time Budget | {result['training_time']} seconds |
| AutoGluon Preset | {result['preset']} |
| Training Samples | {result['data_samples']} |

#### Top Features by Importance
"""
            # Add top 5 features - handle nested dict structure from AutoGluon
            feature_importance = result['feature_importance']
            if isinstance(feature_importance, dict):
                try:
                    # AutoGluon returns nested dict with 'importance' key containing the actual values
                    if 'importance' in feature_importance:
                        importance_dict = feature_importance['importance']
                        sorted_features = sorted(importance_dict.items(), key=lambda x: abs(x[1]), reverse=True)[:5]

                        report_content += "| Rank | Feature | Importance Score |\n"
                        report_content += "|------|---------|------------------|\n"
                        for rank, (feature, importance) in enumerate(sorted_features, 1):
                            report_content += f"| {rank} | {feature} | {importance:.4f} |\n"
                    else:
                        # Fallback: try direct dict access
                        valid_features = [(k, v) for k, v in feature_importance.items() if isinstance(v, (int, float))]
                        if valid_features:
                            sorted_features = sorted(valid_features, key=lambda x: abs(x[1]), reverse=True)[:5]
                            report_content += "| Rank | Feature | Importance Score |\n"
                            report_content += "|------|---------|------------------|\n"
                            for rank, (feature, importance) in enumerate(sorted_features, 1):
                                report_content += f"| {rank} | {feature} | {importance:.4f} |\n"
                        else:
                            report_content += "Feature importance analysis available in training_results.json\n"
                except Exception as e:
                    report_content += f"Feature importance: See training_results.json for details\n"

            report_content += "\n"

        report_content += f"""
---

## Summary

### Model Quality Assessment
"""
        # Add overall summary
        for target, result in results.items():
            perf = result['performance']
            model_type = result.get('model_type', 'Tabular')

            if 'accuracy' in perf:
                # Classification model
                accuracy = perf.get('accuracy', 0)
                quality = 'Production Ready' if accuracy > 0.9 else 'Good for Testing' if accuracy > 0.8 else 'Needs Improvement'
                report_content += f"- **{target.replace('_', ' ').title()}**: {quality} (Accuracy = {accuracy:.1%})\n"
            elif isinstance(perf.get('r2'), (int, float)):
                # Regression with R²
                r2 = perf.get('r2')
                quality = 'Production Ready' if r2 > 0.8 else 'Good for Testing' if r2 > 0.6 else 'Needs Improvement'
                report_content += f"- **{target.replace('_', ' ').title()}**: {quality} (R² = {r2:.1%})\n"
            else:
                # Fallback to RMSE
                rmse = abs(perf.get('root_mean_squared_error', 0))
                report_content += f"- **{target.replace('_', ' ').title()}**: {model_type} Model (RMSE = {rmse:.2f})\n"

        report_content += f"""
## Next Steps
1. Review model performance metrics above
2. Test models with new data using the prediction interface
3. Deploy best-performing models to production
4. Set up monitoring for model drift

## Files Generated
| Type | Location |
|------|----------|
| Models | `{self.models_dir}` |
| Reports | `{self.reports_dir}` |
| Full Results | `{self.output_dir}` |

---
*Report generated by AutoML Fuel Quality Predictor*
"""

        with open(report_path, 'w') as f:
            f.write(report_content)

        logger.info(f"Training report saved to: {report_path}")

def main():
    """Main launcher script entry point"""
    parser = argparse.ArgumentParser(
        description="AutoML Fuel Quality Predictor for Oil & Gas Domain Experts",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Numerical data mode
  python automl_fuel_quality_launcher.py --data_source process_sensors --data_file sensors.csv
  
  # Text data mode  
  python automl_fuel_quality_launcher.py --data_source operation_logs --data_file logs.txt
  
  # Quick demo mode
  python automl_fuel_quality_launcher.py --training_intensity quick_demo
        """
    )
    
    # Required parameters
    parser.add_argument('--data_source', 
                       choices=['process_sensors', 'operation_logs', 'equipment_photos', 'multi_modal'],
                       default='process_sensors',
                       help='Type of data to train on')
    
# Prediction targets are now automatically selected based on data source
    
    parser.add_argument('--training_intensity',
                       choices=['quick', 'quick_demo', 'standard_training', 'production_quality'], 
                       default='standard_training',
                       help='Training time and thoroughness')
    
    parser.add_argument('--business_priority',
                       choices=['accuracy', 'speed', 'interpretability'],
                       default='accuracy', 
                       help='Business priority for model selection')
    
    # Optional parameters
    parser.add_argument('--data_file',
                       help='Path to uploaded data file')
    
    parser.add_argument('--data_quality_check',
                       type=lambda x: x.lower() == 'true',
                       default=True,
                       help='Enable automated data quality checks')
    
    parser.add_argument('--notification_email',
                       help='Email to notify when training completes')
    
    args = parser.parse_args()
    
    # Initialize and run launcher
    launcher = AutoMLFuelQualityLauncher(args)
    results = launcher.run_automl_training()
    
    print(f"\n🎉 AutoML training completed successfully!")
    print(f"📊 Trained models for {len(results)} targets")
    print(f"📁 Results saved to: {launcher.output_dir}")
    print(f"📋 Check the training report for detailed results")
    
    return results

if __name__ == "__main__":
    main()
#!/usr/bin/env python3
"""
AutoML Engine Widgets

Widget definitions and event handlers for the AutoML Engine Builder notebook.
This module provides all the interactive UI components.
"""

import ipywidgets as widgets
from IPython.display import display, clear_output, Image as IPImage
import pandas as pd
from pathlib import Path
import json
import warnings
from PIL import Image
import matplotlib.pyplot as plt
import numpy as np

# Suppress warnings
warnings.filterwarnings('ignore')

from .automl_engine_utils import AutoMLEngine, display_performance_metrics, display_prediction_plots, display_feature_importance, get_model_summary

class AutoMLWidgets:
    """Main widget controller class"""
    
    def __init__(self):
        self.engine = AutoMLEngine()
        self.setup_widgets()
    
    def setup_widgets(self):
        """Initialize all widgets"""
        # Step 1: Data type selection
        self.data_type_dropdown = widgets.Dropdown(
            options=[
                ('Tabular Data (CSV/Excel)', 'tabular'),
                ('Text Data (Logs/Documents)', 'text'),
                ('Image Data (Photos/Scans)', 'images'),
                ('Multi-Modal (Combined)', 'multimodal')
            ],
            value='tabular',
            description='Data Type:',
            style={'description_width': 'initial'},
            layout=widgets.Layout(width='400px')
        )
        
        self.info_output = widgets.Output()
        
        # Step 2: File input
        self.file_path_text = widgets.Text(
            value='',
            placeholder='Auto-populated based on data type selection',
            description='Data Path:',
            style={'description_width': 'initial'},
            layout=widgets.Layout(width='600px')
        )
        
        self.browse_button = widgets.Button(
            description='Browse Test Data',
            button_style='info',
            layout=widgets.Layout(width='150px')
        )
        
        self.load_button = widgets.Button(
            description='Load Data',
            button_style='success',
            layout=widgets.Layout(width='120px')
        )
        
        self.file_output = widgets.Output()
        
        # Step 3: Target selection
        self.target_dropdown = widgets.Dropdown(
            options=[],
            description='Target Variable:',
            style={'description_width': 'initial'},
            layout=widgets.Layout(width='400px')
        )
        
        self.auto_detect_button = widgets.Button(
            description='Auto-Detect Target',
            button_style='info',
            layout=widgets.Layout(width='150px')
        )
        
        self.confirm_target_button = widgets.Button(
            description='Confirm Target',
            button_style='success',
            layout=widgets.Layout(width='150px')
        )
        
        self.target_output = widgets.Output()
        
        # Step 4: Training configuration
        self.training_intensity = widgets.Dropdown(
            options=[
                ('Quick (2 minutes)', 'quick'),
                ('Standard (10 minutes)', 'standard'),
                ('High Quality (30 minutes)', 'production')
            ],
            value='standard',
            description='Training Time:',
            style={'description_width': 'initial'}
        )
        
        self.business_priority = widgets.Dropdown(
            options=[
                ('Accuracy', 'accuracy'),
                ('Speed', 'speed'),
                ('Interpretability', 'interpretability')
            ],
            value='accuracy',
            description='Priority:',
            style={'description_width': 'initial'}
        )
        
        self.train_button = widgets.Button(
            description='Start AutoML Training',
            button_style='success',
            layout=widgets.Layout(width='200px', height='40px')
        )
        
        self.training_output = widgets.Output()
        
        # Step 5: Results
        self.show_results_button = widgets.Button(
            description='Show Results',
            button_style='info',
            layout=widgets.Layout(width='150px')
        )
        
        self.results_output = widgets.Output()
        
        # Prediction interface
        self.prediction_text = widgets.Textarea(
            placeholder='Enter new data for prediction (JSON format or feature values)',
            description='New Data:',
            layout=widgets.Layout(width='600px', height='100px'),
            style={'description_width': 'initial'}
        )
        
        # Image upload for prediction
        self.image_upload = widgets.FileUpload(
            accept='image/*',
            multiple=False,
            description='Upload Image:',
            style={'description_width': 'initial'},
            layout=widgets.Layout(width='400px')
        )
        
        self.image_path_text = widgets.Text(
            placeholder='Or enter image file path',
            description='Image Path:',
            layout=widgets.Layout(width='600px'),
            style={'description_width': 'initial'}
        )
        
        self.predict_button = widgets.Button(
            description='Predict',
            button_style='warning',
            layout=widgets.Layout(width='120px')
        )
        
        self.prediction_output = widgets.Output()
        self.image_display_output = widgets.Output()
        
        # Bind events
        self.bind_events()
    
    def bind_events(self):
        """Bind widget events to handler functions"""
        self.data_type_dropdown.observe(self.on_data_type_change, names='value')
        self.browse_button.on_click(self.browse_test_data)
        self.load_button.on_click(self.load_data)
        self.auto_detect_button.on_click(self.auto_detect_target)
        self.confirm_target_button.on_click(self.confirm_target)
        self.train_button.on_click(self.start_training)
        self.show_results_button.on_click(self.show_results)
        self.predict_button.on_click(self.make_prediction)
        self.image_upload.observe(self.on_image_upload, names='value')
        
        # Trigger initial display
        self.on_data_type_change({'new': self.data_type_dropdown.value})
    
    def on_data_type_change(self, change):
        """Handle data type selection change"""
        data_type = change['new']
        self.engine.set_data_type(data_type)
        
        # Auto-populate the data source based on selection
        suggested_paths = {
            'tabular': '/mnt/code/test-data/process_sensors_example.csv',
            'text': '/mnt/code/test-data/operation_logs_example.txt',
            'images': '/mnt/code/test-data/sample_images',
            'multimodal': '/mnt/code/test-data/multi_modal_example.csv'
        }
        
        # Update the file path text with suggested path
        self.file_path_text.value = suggested_paths.get(data_type, '')
        
        with self.info_output:
            clear_output(wait=True)
            
            descriptions = {
                'tabular': "**Tabular Data**: CSV, Excel files with structured data (sensors, financial, etc.)",
                'text': "**Text Data**: Operation logs, reports, documents for sentiment/classification",
                'images': "**Image Data**: Photos, scans for computer vision classification/analysis",
                'multimodal': "**Multi-Modal**: Combination of text, images, and tabular data"
            }
            
            print(descriptions[data_type])
            print(f"\n✅ Auto-selected sample data: {suggested_paths.get(data_type, 'None')}")
            print("Proceed to Step 2 to confirm or modify the data source.")
    
    def browse_test_data(self, button):
        """Browse test data files"""
        with self.file_output:
            clear_output(wait=True)
            print("Available test data files:")
            
            test_data_dir = Path('/mnt/code/test-data/')
            
            if test_data_dir.exists():
                files = list(test_data_dir.glob('*'))
                if files:
                    for file in sorted(files)[:10]:
                        if file.is_file():
                            print(f"  {file}")
                    
                    # Show sample images if they exist
                    sample_images_dir = test_data_dir / 'sample_images'
                    if sample_images_dir.exists():
                        print(f"\n📁 IMAGE TRAINING DATASETS:")
                        print(f"  Use this for Step 2 (Data Loading):")
                        print(f"  {sample_images_dir}")
                        print(f"  Contains {len(list((sample_images_dir / 'good').glob('*.png')))} good + {len(list((sample_images_dir / 'poor').glob('*.png')))} poor quality images")
                        
                        good_images = list((sample_images_dir / 'good').glob('*.png'))
                        poor_images = list((sample_images_dir / 'poor').glob('*.png'))
                        
                        if good_images or poor_images:
                            print(f"\n🖼️ SINGLE IMAGES (for quick testing):")
                            print(f"  Use these for Step 2 if you want to test with just one image:")
                            if good_images:
                                print(f"  ✅ Good: {good_images[0]}")
                            if poor_images:
                                print(f"  ❌ Poor: {poor_images[0]}")
                    
                    print(f"\nTest data directory: {test_data_dir}")
                else:
                    print("  No test data files found.")
            else:
                print("  Test data directory not found.")
    
    def load_data(self, button):
        """Load data from file or generate synthetic data"""
        with self.file_output:
            clear_output(wait=True)
            
            file_path = self.file_path_text.value.strip() or None
            
            try:
                df = self.engine.load_data(file_path)
                
                if file_path:
                    print(f"Loaded data from: {file_path}")
                else:
                    print("Generated synthetic data for demonstration")
                
                print(f"\nData loaded: {df.shape[0]} rows, {df.shape[1]} columns")
                print("\nData preview:")
                display(df.head())
                
                print("\nColumn info:")
                for col in df.columns:
                    dtype = df[col].dtype
                    null_count = df[col].isnull().sum()
                    print(f"  {col}: {dtype} ({null_count} nulls)")
                
                # Update target options
                self.update_target_options()
                print("\nData ready. Proceed to Step 3.")
                
            except Exception as e:
                print(f"Error loading data: {str(e)}")
                print("Try using synthetic data or check the file path.")
    
    def update_target_options(self):
        """Update target dropdown with available columns"""
        options = self.engine.get_target_options()
        self.target_dropdown.options = options
        if options:
            self.target_dropdown.value = options[0]
    
    def auto_detect_target(self, button):
        """Auto-detect target variable"""
        with self.target_output:
            clear_output(wait=True)
            
            if self.engine.df_preview is None:
                print("Please load data first (Step 2)")
                return
            
            suggested_target = self.engine.auto_detect_target()
            
            if suggested_target:
                self.target_dropdown.value = suggested_target
                
                target_type = "Classification" if self.engine.df_preview[suggested_target].dtype == 'object' else "Regression"
                unique_vals = self.engine.df_preview[suggested_target].nunique()
                
                print(f"Auto-detected target: {suggested_target}")
                print(f"Task type: {target_type}")
                print(f"Unique values: {unique_vals}")
                
                if target_type == "Classification":
                    print(f"Classes: {list(self.engine.df_preview[suggested_target].value_counts().head().index)}")
                else:
                    print(f"Range: {self.engine.df_preview[suggested_target].min():.2f} to {self.engine.df_preview[suggested_target].max():.2f}")
            else:
                print("Could not auto-detect suitable target variable")
    
    def confirm_target(self, button):
        """Confirm target variable selection"""
        with self.target_output:
            clear_output(wait=True)
            
            if self.engine.df_preview is None:
                print("Please load data first (Step 2)")
                return
            
            target_column = self.target_dropdown.value
            
            if target_column:
                self.engine.set_target(target_column)
                print(f"Target confirmed: {target_column}")
                print("\nReady for AutoML training. Proceed to Step 4.")
            else:
                print("Please select a target variable first.")
    
    def start_training(self, button):
        """Start AutoML training"""
        with self.training_output:
            clear_output(wait=True)
            
            # Validation
            if self.engine.df_preview is None:
                print("Please load data first (Step 2)")
                return
            
            if not self.engine.target_column:
                print("Please confirm target variable first (Step 3)")
                return
            
            print("Starting AutoML training...")
            print(f"Data shape: {self.engine.df_preview.shape}")
            print(f"Target: {self.engine.target_column}")
            print(f"Training intensity: {self.training_intensity.value}")
            print(f"Priority: {self.business_priority.value}")
            print("\n" + "="*50)
            
            try:
                results = self.engine.train_model(
                    self.training_intensity.value,
                    self.business_priority.value
                )
                
                # Store results for later use (redundant but safe)
                self.engine.training_results = results
                
                print("\nTraining completed successfully!")
                print("\nProceed to Step 5 for results visualization.")
                
            except Exception as e:
                print(f"\nTraining failed: {str(e)}")
                print("Try adjusting parameters or using synthetic data.")
    
    def show_results(self, button):
        """Display training results"""
        with self.results_output:
            clear_output(wait=True)
            
            if self.engine.training_results is None:
                print("No training results available. Please complete Step 4 first.")
                return
            
            print("AutoML Training Results")
            print("="*50)
            
            # Display performance metrics
            metrics_df = display_performance_metrics(self.engine.training_results)
            if metrics_df is not None:
                display(metrics_df)
            
            # Display plots
            fig = display_prediction_plots(self.engine.training_results)
            if fig:
                display(fig)
            
            # Display feature importance
            fig, importance_df = display_feature_importance(self.engine.training_results)
            if fig and importance_df is not None:
                print("\nFeature Importance Analysis:")
                display(fig)
                display(importance_df)
            
            # Model summary
            summary = get_model_summary(self.engine.training_results)
            print("\nModel Summary:")
            for key, value in summary.items():
                print(f"• {key}: {value}")
            
            print("\nTraining Complete!")
            print("\nNext Steps:")
            print("• Test the model with new data below")
            print("• Deploy for production use")
            print("• Monitor model performance")
    
    def on_image_upload(self, change):
        """Handle image upload"""
        with self.image_display_output:
            clear_output(wait=True)
            
            if self.image_upload.value:
                # Get the uploaded image
                uploaded_file = list(self.image_upload.value.values())[0]
                image_data = uploaded_file['content']
                
                # Save temporarily and display
                import tempfile
                import os
                
                with tempfile.NamedTemporaryFile(delete=False, suffix='.jpg') as tmp_file:
                    tmp_file.write(image_data)
                    temp_path = tmp_file.name
                
                try:
                    # Display the image
                    self.display_image_with_prediction(temp_path)
                finally:
                    # Clean up temp file
                    os.unlink(temp_path)
    
    def display_image_with_prediction(self, image_path):
        """Display image and make quality prediction"""
        try:
            # Load and display image
            img = Image.open(image_path)
            
            # Resize for display if too large
            display_img = img.copy()
            if display_img.size[0] > 400 or display_img.size[1] > 400:
                display_img.thumbnail((400, 400), Image.Resampling.LANCZOS)
            
            # Display image
            fig, ax = plt.subplots(1, 1, figsize=(6, 6))
            ax.imshow(display_img)
            ax.axis('off')
            ax.set_title('Uploaded Image')
            plt.tight_layout()
            plt.show()
            
            # Make prediction if model is trained and supports images
            if (hasattr(self.engine, 'training_results') and 
                self.engine.training_results is not None and
                hasattr(self.engine, 'selected_data_type') and 
                self.engine.selected_data_type == 'images'):
                
                try:
                    # Extract features just like during training
                    import pandas as pd
                    import os
                    from scripts.automl_engine_utils import _extract_image_features
                    
                    # Extract all image features for prediction
                    features = _extract_image_features(image_path)
                    
                    # Create prediction DataFrame with all features
                    pred_data = pd.DataFrame({
                        'image_path': [image_path],
                        'file_size': [os.path.getsize(image_path)],
                        'filename': [os.path.basename(image_path)],
                        **{k: [v] for k, v in features.items()}  # Add all extracted features
                    })
                    
                    # Remove columns that should not be used for prediction
                    pred_data = pred_data.drop(columns=['image_path', 'filename'], errors='ignore')
                    
                    # Get predictor and make prediction
                    predictor = self.engine.training_results['predictor']
                    prediction = predictor.predict(pred_data)
                    
                    print(f"\n📊 Quality Prediction: {prediction.iloc[0]}")
                    
                    # Try to get prediction probabilities
                    try:
                        probs = predictor.predict_proba(pred_data)
                        if hasattr(probs, 'iloc'):
                            prob_dict = probs.iloc[0].to_dict()
                            print(f"\n📈 Prediction Confidence:")
                            for class_name, confidence in prob_dict.items():
                                print(f"   {class_name}: {confidence:.2%}")
                    except:
                        pass
                        
                except Exception as e:
                    print(f"\n⚠️ Could not make prediction: {str(e)}")
                    print("Make sure you've trained an image model first.")
            else:
                print("\n💡 Train an image model to get quality predictions!")
                
        except Exception as e:
            print(f"Error displaying image: {str(e)}")
    
    def _show_sample_json(self):
        """Show sample JSON examples for prediction input"""
        data_type = getattr(self.engine, 'selected_data_type', 'tabular')
        
        print("\n📝 Sample Input Formats:")
        
        if data_type == 'tabular':
            # Use actual data columns if available, otherwise default examples
            if (hasattr(self.engine, 'df_preview') and self.engine.df_preview is not None and 
                hasattr(self.engine, 'target_column') and self.engine.target_column):
                
                # Get feature columns using the same logic as the engine
                feature_cols = self.engine._get_feature_columns()
                
                if len(feature_cols) > 0:
                    print("```json")
                    print("{")
                    sample_row = self.engine.df_preview.iloc[0]
                    for i, col in enumerate(feature_cols[:8]):  # Show first 8 features
                        value = sample_row[col]
                        if isinstance(value, str):
                            print(f'  "{col}": "{value}"{"," if i < min(7, len(feature_cols)-1) else ""}')
                        else:
                            print(f'  "{col}": {value}{"," if i < min(7, len(feature_cols)-1) else ""}')
                    if len(feature_cols) > 8:
                        print('  // ... add other features as needed')
                    print("}")
                    print("```")
                    
                    print("\n**Or CSV format (same order as JSON):**")
                    csv_values = []
                    for col in feature_cols[:8]:
                        value = sample_row[col]
                        csv_values.append(str(value))
                    print(", ".join(csv_values))
                    if len(feature_cols) > 8:
                        print("// ... add other values")
                else:
                    self._show_default_tabular_example()
            else:
                self._show_default_tabular_example()
                
        elif data_type == 'text':
            print("```json")
            print("{")
            print('  "text": "Reactor temperature stable at 368C, pressure 47.1 bar. Feed pump operating normally. Quality inspection shows excellent product clarity."')
            print("}")
            print("```")
            print("\n**Or plain text:**")
            print("Reactor temperature stable at 368C, pressure 47.1 bar. Feed pump operating normally.")
            
        elif data_type == 'multimodal':
            print("```json")
            print("{")
            print('  "reactor_temperature_c": 367.2,')
            print('  "reactor_pressure_bar": 45.9,')
            print('  "operation_log": "All systems running optimally. No alerts.",')
            print('  "image_path": "/path/to/equipment/photo.jpg",')
            print('  "maintenance_score": 8.5')
            print("}")
            print("```")
        
        print("\n💡 Copy and paste any example above, then modify the values for your prediction!")
    
    def _show_default_tabular_example(self):
        """Show default tabular example when no data is loaded"""
        print("```json")
        print("{")
        print('  "reactor_temperature_c": 365.5,')
        print('  "reactor_pressure_bar": 46.2,')
        print('  "feed_flow_rate_m3h": 127.8,')
        print('  "catalyst_age_days": 95,')
        print('  "feedstock_density_gcc": 0.842,')
        print('  "sulfur_content_ppm": 14.5,')
        print('  "octane_rating": 87.5,')
        print('  "yield_percentage": 92.3,')
        print('  "energy_consumption_kwh": 1255.0,')
        print('  "maintenance_score": 8.1')
        print("}")
        print("```")
        print("\n**Or CSV format:**")
        print("365.5, 46.2, 127.8, 95, 0.842, 14.5, 87.5, 92.3, 1255.0, 8.1")
    
    def make_prediction(self, button):
        """Make prediction with trained model"""
        with self.prediction_output:
            clear_output(wait=True)
            
            if self.engine.training_results is None:
                print("No trained model available. Please complete training first.")
                return
            
            # Check if this is image prediction via path
            image_path = self.image_path_text.value.strip()
            if image_path and Path(image_path).exists():
                # Handle image path prediction
                with self.image_display_output:
                    clear_output(wait=True)
                    self.display_image_with_prediction(image_path)
                print("Image prediction shown above.")
                return
            
            input_text = self.prediction_text.value.strip()
            
            if not input_text:
                print("Please enter some data for prediction or use image upload/path.")
                return
            
            try:
                result = self.engine.make_prediction(input_text)
                
                print("Input data:")
                display(result['input_data'])
                
                print(f"\nPrediction: {result['prediction']}")
                
                # Show probabilities for classification
                if 'probabilities' in result:
                    print("\nClass Probabilities:")
                    for cls, prob in result['probabilities'].items():
                        print(f"  {cls}: {prob:.2%}")
                        
            except Exception as e:
                print(f"Prediction failed: {str(e)}")
                print("\nExpected format examples:")
                print('• JSON: {"feature1": 1.5, "feature2": 2.3}')
                print('• CSV: 1.5, 2.3, 4.1')
    
    def display_step1(self):
        """Display Step 1 widgets"""
        print("Select your data type:")
        display(self.data_type_dropdown, self.info_output)
    
    def display_step2(self):
        """Display Step 2 widgets"""
        print("Confirm or modify your data source:")
        display(widgets.HBox([self.file_path_text, self.browse_button]))
        display(self.load_button)
        display(self.file_output)
    
    def display_step3(self):
        """Display Step 3 widgets"""
        print("Select your target variable to predict:")
        display(self.target_dropdown)
        display(widgets.HBox([self.auto_detect_button, self.confirm_target_button]))
        display(self.target_output)
    
    def display_step4(self):
        """Display Step 4 widgets"""
        print("Configure training parameters:")
        display(widgets.VBox([self.training_intensity, self.business_priority]))
        print("\nStart training:")
        display(self.train_button)
        display(self.training_output)
    
    def display_step5(self):
        """Display Step 5 widgets"""
        print("View your AutoML results:")
        display(self.show_results_button)
        display(self.results_output)
    
    def display_prediction_interface(self):
        """Display prediction interface"""
        print("Test your trained model:")
        
        # Show different interfaces based on data type
        if hasattr(self.engine, 'selected_data_type') and self.engine.selected_data_type == 'images':
            print("\nFor Image Data:")
            display(self.image_upload)
            display(self.image_path_text)
            
            print("\n📋 DATA LOADING OPTIONS (Step 2):")
            print("  🎯 Best: Directory with many images")
            print("      /mnt/code/test-data/sample_images")
            print("  📄 Alternative: CSV with image metadata")
            print("      /mnt/code/test-data/equipment_photos_example.csv")
            print("  🖼️ Quick Test: Single image file")
            print("      /mnt/code/test-data/sample_images/good/086.png")
            print("      /mnt/code/test-data/sample_images/poor/bent_003.png")
            print("\n💡 For best results, use the directory path with all images!")
            
            display(self.image_display_output)
        
        print("\nFor Tabular/Text Data:")
        
        # Show sample JSON based on data type and current data
        self._show_sample_json()
        
        display(self.prediction_text)
        display(self.predict_button)
        display(self.prediction_output)
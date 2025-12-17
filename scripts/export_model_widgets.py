#!/usr/bin/env python3
"""
Export Model Widgets

Interactive widget interface for the Model Export Engine.
Provides a clean interface for exporting Domino Model APIs to external Docker registries.
"""

import ipywidgets as widgets
from IPython.display import display, clear_output
import sys
import os
import traceback
from datetime import datetime

# Add project paths
sys.path.insert(0, '/mnt/code')
from scripts.export_model_utils import DominoModelExporter, validate_registry_config, create_export_summary

class ExportModelWidgets:
    """Widget controller for model export interface"""
    
    def __init__(self):
        """Initialize the widget interface"""
        self.exporter = None
        self.models = []
        self.export_result = None
        self.registry_config = {}
        self.current_export_id = None
        
        # Create widgets
        self._create_widgets()
        
        # Initialize exporter
        self._initialize_exporter()
    
    def _create_widgets(self):
        """Create all interface widgets"""
        
        # Registry Configuration
        self.registry_url_widget = widgets.Text(
            value='quay.io',
            description='Registry URL:',
            placeholder='e.g., quay.io, docker.io',
            layout=widgets.Layout(width='500px')
        )
        
        self.repository_widget = widgets.Text(
            value='',
            description='Repository:',
            placeholder='e.g., username/repository-name',
            layout=widgets.Layout(width='500px')
        )
        
        self.username_widget = widgets.Text(
            value='',
            description='Username:',
            placeholder='Registry username',
            layout=widgets.Layout(width='500px')
        )
        
        self.password_widget = widgets.Password(
            value='',
            description='Password:',
            placeholder='Registry password or token',
            layout=widgets.Layout(width='500px')
        )
        
        self.tag_widget = widgets.Text(
            value='latest',
            description='Image Tag:',
            placeholder='e.g., latest, v1.0, production',
            layout=widgets.Layout(width='500px')
        )
        
        # Model Selection
        self.model_dropdown = widgets.Dropdown(
            options=[],
            description='Select Model:',
            layout=widgets.Layout(width='500px')
        )
        
        self.version_dropdown = widgets.Dropdown(
            options=[],
            description='Model Version:',
            layout=widgets.Layout(width='500px')
        )
        
        # Buttons
        self.refresh_models_button = widgets.Button(
            description='Refresh Models',
            button_style='info',
            layout=widgets.Layout(width='150px')
        )
        
        self.validate_config_button = widgets.Button(
            description='Validate Config',
            button_style='info',
            layout=widgets.Layout(width='150px')
        )
        
        self.start_export_button = widgets.Button(
            description='Start Export',
            button_style='success',
            layout=widgets.Layout(width='150px', height='40px')
        )
        
        self.check_status_button = widgets.Button(
            description='Check Status',
            button_style='warning',
            layout=widgets.Layout(width='150px')
        )
        
        # Output areas
        self.output_area = widgets.Output()
        self.status_output_area = widgets.Output()
        
        # Event handlers
        self.refresh_models_button.on_click(self._on_refresh_models_clicked)
        self.model_dropdown.observe(self._on_model_selected, names='value')
        self.validate_config_button.on_click(self._on_validate_config_clicked)
        self.start_export_button.on_click(self._on_start_export_clicked)
        self.check_status_button.on_click(self._on_check_status_clicked)
    
    def _initialize_exporter(self):
        """Initialize the Domino exporter"""
        try:
            self.exporter = DominoModelExporter()
            self._refresh_models()
        except Exception as e:
            with self.output_area:
                print(f"Error initializing exporter: {str(e)}")
                print("Please ensure you have the required environment variables set:")
                print("- DOMINO_USER_API_KEY")
                print("- DOMINO_API_HOST") 
                print("- DOMINO_PROJECT_NAME")
                print("- DOMINO_PROJECT_OWNER")
    
    def _refresh_models(self):
        """Refresh the list of available models"""
        if not self.exporter:
            return
        
        try:
            self.models = self.exporter.get_model_apis()
            model_options = [(f"{model['name']} (ID: {model['id']})", model['id']) for model in self.models]
            
            if not model_options:
                model_options = [('No models found', None)]
            
            self.model_dropdown.options = model_options
            
            with self.output_area:
                clear_output()
                print(f"Found {len(self.models)} Model API(s) in project")
                
        except Exception as e:
            with self.output_area:
                clear_output()
                print(f"Error loading models: {str(e)}")
    
    def _on_refresh_models_clicked(self, button):
        """Handle refresh models button click"""
        self._refresh_models()
    
    def _on_model_selected(self, change):
        """Handle model selection change"""
        if not self.exporter or not change['new']:
            return
        
        try:
            model_id = change['new']
            versions = self.exporter.get_model_versions(model_id)
            
            if versions:
                version_options = [(f"Version {i+1} (ID: {version})", version) for i, version in enumerate(versions)]
                self.version_dropdown.options = version_options
                # Select the most recent version by default
                self.version_dropdown.value = versions[0] if versions else None
            else:
                self.version_dropdown.options = [('No versions found', None)]
                
        except Exception as e:
            with self.output_area:
                clear_output()
                print(f"Error loading model versions: {str(e)}")
    
    def _on_validate_config_clicked(self, button):
        """Handle validate configuration button click"""
        try:
            config = {
                'registry_url': self.registry_url_widget.value.strip(),
                'repository': self.repository_widget.value.strip(),
                'username': self.username_widget.value.strip(),
                'password': self.password_widget.value.strip(),
                'tag': self.tag_widget.value.strip() or 'latest'
            }
            
            validate_registry_config(config)
            self.registry_config = config
            
            with self.output_area:
                clear_output()
                print("Configuration validated successfully!")
                print(f"Full image name will be: {config['registry_url']}/{config['repository']}:{config['tag']}")
                
        except Exception as e:
            with self.output_area:
                clear_output()
                print(f"Configuration validation failed: {str(e)}")
    
    def _on_start_export_clicked(self, button):
        """Handle start export button click"""
        if not self.exporter:
            with self.output_area:
                clear_output()
                print("Exporter not initialized. Please check environment variables.")
            return
        
        try:
            # Validate inputs
            model_id = self.model_dropdown.value
            model_version_id = self.version_dropdown.value
            
            if not model_id or not model_version_id:
                with self.output_area:
                    clear_output()
                    print("Please select a model and version.")
                return
            
            # Validate configuration
            config = {
                'registry_url': self.registry_url_widget.value.strip(),
                'repository': self.repository_widget.value.strip(),
                'username': self.username_widget.value.strip(),
                'password': self.password_widget.value.strip(),
                'tag': self.tag_widget.value.strip() or 'latest'
            }
            
            validate_registry_config(config)
            
            # Start export
            with self.output_area:
                clear_output()
                print("Starting model export...")
                print(f"Model ID: {model_id}")
                print(f"Version ID: {model_version_id}")
                print(f"Target: {config['registry_url']}/{config['repository']}:{config['tag']}")
                
            export_result = self.exporter.export_model_to_registry(
                model_id, model_version_id, config
            )
            
            self.export_result = export_result
            self.registry_config = config
            self.current_export_id = export_result.get('exportId')
            
            with self.output_area:
                print(f"\\nExport started successfully!")
                print(f"Export ID: {self.current_export_id}")
                print(f"Initial Status: {export_result.get('status', 'unknown')}")
                print("\\nUse the 'Check Status' button to monitor progress.")
                
            # Create summary
            summary = create_export_summary(export_result, config)
            
            with self.output_area:
                print("\\n" + "="*50)
                print("EXPORT SUMMARY")
                print("="*50)
                print(f"Export ID: {summary['export_id']}")
                print(f"Target Image: {summary['full_image_name']}")
                print(f"Status: {summary['status']}")
                print(f"Started: {summary['timestamp']}")
                
        except Exception as e:
            with self.output_area:
                clear_output()
                print(f"Export failed: {str(e)}")
                traceback.print_exc()
    
    def _on_check_status_clicked(self, button):
        """Handle check status button click"""
        if not self.current_export_id:
            with self.status_output_area:
                clear_output()
                print("No active export to check. Please start an export first.")
            return
        
        try:
            status = self.exporter.get_export_status(self.current_export_id)
            
            with self.status_output_area:
                clear_output()
                print(f"Export Status Check - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
                print("="*50)
                print(f"Export ID: {self.current_export_id}")
                print(f"Status: {status.get('status', 'unknown')}")
                
                if self.registry_config:
                    full_image = f"{self.registry_config['registry_url']}/{self.registry_config['repository']}:{self.registry_config.get('tag', 'latest')}"
                    print(f"Target Image: {full_image}")
                
                if status.get('status') == 'complete':
                    print("\\n🎉 Export completed successfully!")
                    print("Your model is now available in the external registry.")
                elif status.get('status') == 'failed':
                    print("\\n❌ Export failed.")
                elif status.get('status') in ['preparing', 'running', 'in_progress']:
                    print("\\n⏳ Export in progress... Check again in a few minutes.")
                
        except Exception as e:
            with self.status_output_area:
                clear_output()
                print(f"Error checking status: {str(e)}")
    
    def display_step1(self):
        """Display Step 1: Registry Configuration"""
        print("Step 1: Configure External Docker Registry")
        print("Enter your Docker registry details:")
        
        config_box = widgets.VBox([
            self.registry_url_widget,
            self.repository_widget,
            self.username_widget,
            self.password_widget,
            self.tag_widget,
            widgets.HBox([self.validate_config_button])
        ])
        
        display(config_box)
        display(self.output_area)
    
    def display_step2(self):
        """Display Step 2: Model Selection"""
        print("Step 2: Select Model to Export")
        print("Choose the Model API and version to export:")
        
        model_box = widgets.VBox([
            widgets.HBox([self.refresh_models_button]),
            self.model_dropdown,
            self.version_dropdown
        ])
        
        display(model_box)
    
    def display_step3(self):
        """Display Step 3: Start Export"""
        print("Step 3: Start Export Process")
        print("Review your configuration and start the export:")
        
        export_box = widgets.VBox([
            self.start_export_button
        ])
        
        display(export_box)
    
    def display_step4(self):
        """Display Step 4: Monitor Status"""
        print("Step 4: Monitor Export Status")
        print("Check the progress of your export:")
        
        status_box = widgets.VBox([
            self.check_status_button,
            self.status_output_area
        ])
        
        display(status_box)
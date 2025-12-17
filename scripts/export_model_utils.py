#!/usr/bin/env python3
"""
Export Model Utilities

Core functions for exporting Domino Model APIs to external Docker registries.
This module contains all the API interactions and export logic.
"""

import os
import requests
import json
import time
from datetime import datetime
import warnings

# Suppress warnings
warnings.filterwarnings('ignore')

class DominoModelExporter:
    """Handle Domino Model API export operations"""
    
    def __init__(self):
        """Initialize Domino API client"""
        self.api_key = os.environ.get('DOMINO_USER_API_KEY')
        if not self.api_key:
            raise ValueError("DOMINO_USER_API_KEY environment variable not found")
        
        self.headers = {
            'X-Domino-Api-Key': self.api_key,
            'Content-Type': 'application/json'
        }
        self.host = os.environ.get('DOMINO_API_HOST')
        if not self.host:
            raise ValueError("DOMINO_API_HOST environment variable not found")
        
        # Get user and project info
        self._setup_project_info()
    
    def _setup_project_info(self):
        """Get user and project information"""
        # Get user ID
        user_url = f'{self.host}/v4/users/self'
        r_user = requests.get(user_url, headers=self.headers)
        if r_user.status_code != 200:
            raise Exception(f"Failed to get user info: {r_user.text}")
        self.user_id = r_user.json()['id']
        
        # Get project ID
        project_name = os.environ.get('DOMINO_PROJECT_NAME')
        if not project_name:
            raise ValueError("DOMINO_PROJECT_NAME environment variable not found")
        
        project_url = f'{self.host}/v4/projects?name={project_name}&ownerId={self.user_id}'
        r_project = requests.get(project_url, headers=self.headers)
        if r_project.status_code != 200 or not r_project.json():
            raise Exception(f"Failed to get project info: {r_project.text}")
        self.project_id = r_project.json()[0]['id']
        self.project_name = project_name
        
        # Get username for model APIs
        self.username = os.environ.get('DOMINO_PROJECT_OWNER')
        if not self.username:
            raise ValueError("DOMINO_PROJECT_OWNER environment variable not found")
    
    def get_model_apis(self):
        """Get list of Model APIs in the current project"""
        modelapis_url = f'{self.host}/v1/projects/{self.username}/{self.project_name}/models'
        response = requests.get(modelapis_url, headers=self.headers)
        
        if response.status_code != 200:
            raise Exception(f"Failed to get Model APIs: {response.text}")
        
        models = response.json().get('data', [])
        return models
    
    def get_model_versions(self, model_id):
        """Get versions for a specific Model API"""
        versions_url = f'{self.host}/v1/models/{model_id}/versions'
        response = requests.get(versions_url, headers=self.headers)
        
        if response.status_code != 200:
            raise Exception(f"Failed to get model versions: {response.text}")
        
        versions_data = response.json().get('data', [])
        versions = [version['_id'] for version in versions_data]
        return versions
    
    def export_model_to_registry(self, model_id, model_version_id, registry_config):
        """
        Export model to external Docker registry
        
        Args:
            model_id (str): Model API ID
            model_version_id (str): Model version ID
            registry_config (dict): Registry configuration with keys:
                - registry_url: Registry URL (e.g., 'quay.io')
                - repository: Repository name (e.g., 'username/repo-name')
                - username: Registry username
                - password: Registry password
                - tag: Docker image tag (optional, defaults to 'latest')
        """
        export_url = f'{self.host}/v4/models/{model_id}/{model_version_id}/exportImageToRegistry'
        
        # Prepare export parameters
        export_values = {
            "registryUrl": registry_config['registry_url'],
            "repository": registry_config['repository'],
            "username": registry_config['username'],
            "password": registry_config['password'],
            "tag": registry_config.get('tag', 'latest')
        }
        
        response = requests.post(export_url, headers=self.headers, json=export_values)
        
        # Debug output
        print(f"DEBUG: Export API response status: {response.status_code}")
        print(f"DEBUG: Export API response text: {response.text}")
        
        if response.status_code != 200:
            raise Exception(f"Failed to start export (HTTP {response.status_code}): {response.text}")
        
        # Parse the response - this is a successful response
        try:
            result = response.json()
        except json.JSONDecodeError:
            raise Exception(f"Invalid JSON response: {response.text}")
        
        # Check if the response contains the expected export information
        if 'exportId' not in result:
            raise Exception(f"Invalid export response - missing exportId: {result}")
        
        # A status of "preparing" is expected and indicates success
        print(f"DEBUG: Export started successfully with ID: {result.get('exportId')}")
        return result
    
    def get_export_status(self, export_id):
        """Get export status"""
        status_url = f'{self.host}/v4/models/{export_id}/getExportImageStatus'
        response = requests.get(status_url, headers=self.headers)
        
        if response.status_code != 200:
            raise Exception(f"Failed to get export status: {response.text}")
        
        return response.json()
    
    def wait_for_export_completion(self, export_id, timeout=1800, poll_interval=30):
        """
        Wait for export to complete
        
        Args:
            export_id (str): Export ID to monitor
            timeout (int): Maximum time to wait in seconds (default 30 minutes)
            poll_interval (int): Time between status checks in seconds (default 30 seconds)
        
        Returns:
            dict: Final export status
        """
        start_time = time.time()
        
        while time.time() - start_time < timeout:
            status = self.get_export_status(export_id)
            current_status = status.get('status', 'unknown')
            
            print(f"Export status: {current_status} (checked at {datetime.now().strftime('%H:%M:%S')})")
            
            if current_status in ['complete', 'failed', 'error']:
                return status
            
            time.sleep(poll_interval)
        
        raise Exception(f"Export timed out after {timeout} seconds")

def validate_registry_config(config):
    """Validate registry configuration"""
    required_fields = ['registry_url', 'repository', 'username', 'password']
    missing_fields = [field for field in required_fields if not config.get(field)]
    
    if missing_fields:
        raise ValueError(f"Missing required fields: {', '.join(missing_fields)}")
    
    # Basic validation
    if not config['registry_url'].strip():
        raise ValueError("Registry URL cannot be empty")
    
    if not config['repository'].strip():
        raise ValueError("Repository name cannot be empty")
    
    if '/' not in config['repository']:
        raise ValueError("Repository should be in format 'username/repository-name'")
    
    return True

def create_export_summary(export_result, registry_config):
    """Create a summary of the export operation"""
    return {
        'export_id': export_result.get('exportId'),
        'model_id': export_result.get('modelId'),
        'model_version_id': export_result.get('modelVersionId'),
        'registry_url': registry_config['registry_url'],
        'repository': registry_config['repository'],
        'tag': registry_config.get('tag', 'latest'),
        'full_image_name': f"{registry_config['registry_url']}/{registry_config['repository']}:{registry_config.get('tag', 'latest')}",
        'status': export_result.get('status'),
        'timestamp': datetime.now().isoformat()
    }
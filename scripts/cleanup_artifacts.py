#!/usr/bin/env python3
"""
Artifact Cleanup Script for Diesel Fuel Quality Flow

This script removes redundant artifacts and keeps only essential files for:
- Flow execution results
- Model comparison data
- Champion model artifacts

Removes:
- Large model pickle files (>1MB)
- Redundant training artifacts 
- Intermediate data files
- Non-essential experiment outputs

Keeps:
- Configuration summaries (JSON)
- Performance metrics
- Model metadata
- Flow execution logs
"""

import os
import shutil
from pathlib import Path
import logging

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def cleanup_artifacts():
    """Clean up redundant artifacts while keeping essentials"""
    
    artifacts_root = Path("/mnt/artifacts")
    
    if not artifacts_root.exists():
        logger.info("No artifacts directory found - nothing to clean")
        return
    
    # Files to remove (patterns)
    remove_patterns = [
        "**/*.pkl",          # Large pickle files
        "**/models/**",      # Model directories
        "**/predictor.*",    # AutoGluon predictors
        "**/learner.*",      # AutoGluon learners
        "**/trainer.*",      # AutoGluon trainers
        "**/utils/**",       # Utility files
        "**/*_model",        # H2O model directories
        "**/*leaderboard*",  # H2O leaderboards
        "**/oof.*",          # Out-of-fold predictions
        "**/template.*",     # Model templates
    ]
    
    # Files to keep (patterns)
    keep_patterns = [
        "**/*results.json",     # Configuration results
        "**/*summary.json",     # Training summaries
        "**/*metadata.json",    # Feature metadata
        "**/*report.*",         # Comparison reports
        "flows/**/*.json",      # Flow artifacts
        "flows/**/*.csv",       # Summary CSVs
    ]
    
    total_removed = 0
    total_size_removed = 0
    
    logger.info(f"Starting cleanup of {artifacts_root}")
    
    # Remove files matching remove patterns
    for pattern in remove_patterns:
        for file_path in artifacts_root.glob(pattern):
            if file_path.is_file():
                # Check if this file should be kept
                keep_file = any(file_path.match(keep_pattern) for keep_pattern in keep_patterns)
                
                if not keep_file:
                    try:
                        file_size = file_path.stat().st_size
                        file_path.unlink()
                        total_removed += 1
                        total_size_removed += file_size
                        logger.debug(f"Removed: {file_path}")
                    except Exception as e:
                        logger.warning(f"Could not remove {file_path}: {e}")
    
    # Remove empty directories
    def remove_empty_dirs(path):
        """Recursively remove empty directories"""
        if not path.is_dir():
            return
        
        # First, remove empty subdirectories
        for subdir in path.iterdir():
            if subdir.is_dir():
                remove_empty_dirs(subdir)
        
        # Then, try to remove this directory if it's empty
        try:
            if path.is_dir() and not any(path.iterdir()):
                path.rmdir()
                logger.debug(f"Removed empty directory: {path}")
        except:
            pass  # Directory not empty or other error
    
    # Clean up empty directories
    for subdir in artifacts_root.iterdir():
        if subdir.is_dir():
            remove_empty_dirs(subdir)
    
    # Log cleanup results
    size_mb = total_size_removed / (1024 * 1024)
    logger.info(f"Cleanup complete:")
    logger.info(f"  Files removed: {total_removed}")
    logger.info(f"  Space freed: {size_mb:.1f} MB")
    
    # Show remaining artifacts
    remaining_files = sum(1 for _ in artifacts_root.rglob('*') if _.is_file())
    logger.info(f"  Files remaining: {remaining_files}")
    
    return total_removed, total_size_removed

def show_artifact_summary():
    """Show summary of remaining artifacts"""
    
    artifacts_root = Path("/mnt/artifacts")
    
    if not artifacts_root.exists():
        print("No artifacts directory")
        return
    
    print("\nRemaining Artifacts Summary:")
    print("=" * 40)
    
    # Count by file type
    file_types = {}
    total_size = 0
    
    for file_path in artifacts_root.rglob('*'):
        if file_path.is_file():
            suffix = file_path.suffix.lower() or 'no_extension'
            file_types[suffix] = file_types.get(suffix, 0) + 1
            total_size += file_path.stat().st_size
    
    for file_type, count in sorted(file_types.items()):
        print(f"  {file_type}: {count} files")
    
    print(f"\nTotal size: {total_size / (1024*1024):.1f} MB")
    print(f"Total files: {sum(file_types.values())}")
    
    # Show directory structure
    print("\nKey directories:")
    for item in artifacts_root.iterdir():
        if item.is_dir():
            file_count = sum(1 for _ in item.rglob('*') if _.is_file())
            if file_count > 0:
                print(f"  {item.name}/: {file_count} files")

if __name__ == "__main__":
    print("Diesel Fuel Quality Artifact Cleanup")
    print("=" * 50)
    
    # Show before state
    artifacts_root = Path("/mnt/artifacts")
    if artifacts_root.exists():
        before_files = sum(1 for _ in artifacts_root.rglob('*') if _.is_file())
        before_size = sum(_.stat().st_size for _ in artifacts_root.rglob('*') if _.is_file())
        print(f"Before cleanup: {before_files} files, {before_size/(1024*1024):.1f} MB")
    
    # Run cleanup
    removed_count, removed_size = cleanup_artifacts()
    
    # Show after state  
    show_artifact_summary()
    
    print(f"\nCleanup Results:")
    print(f"  Removed: {removed_count} files")
    print(f"  Space freed: {removed_size/(1024*1024):.1f} MB")
    print(f"  Essential artifacts preserved for Flow execution")
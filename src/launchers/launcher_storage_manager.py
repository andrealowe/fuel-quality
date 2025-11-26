#!/usr/bin/env python3
"""
Launcher Storage Manager

Manages storage for AutoML launcher results to prevent excessive disk usage.
Includes cleanup, monitoring, and optimization features.
"""

import os
import shutil
import argparse
from pathlib import Path
from datetime import datetime, timedelta
import json
import logging

# Add project paths
import sys
sys.path.insert(0, '/mnt/code')
from scripts.data_config import get_data_paths

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class LauncherStorageManager:
    """Manages storage for AutoML launcher results"""
    
    def __init__(self):
        self.paths = get_data_paths('Diesel-IQ')
        self.launcher_results_dir = self.paths['artifacts_path'] / 'launcher_results'
        
        # Storage configuration
        self.config = {
            'max_total_size_gb': 5.0,           # Maximum total storage (5GB)
            'max_runs_to_keep': 10,             # Keep only last 10 runs
            'min_days_to_keep': 7,              # Keep runs from last 7 days minimum
            'auto_cleanup_threshold_gb': 4.0,   # Auto-cleanup when exceeding 4GB
            'compress_old_runs_days': 3         # Compress runs older than 3 days
        }
    
    def get_storage_info(self):
        """Get current storage usage information"""
        if not self.launcher_results_dir.exists():
            return {
                'total_size_mb': 0,
                'total_runs': 0,
                'runs': []
            }
        
        runs = []
        total_size = 0
        
        for run_dir in sorted(self.launcher_results_dir.glob('run_*'), reverse=True):
            if run_dir.is_dir():
                run_size = self._get_directory_size(run_dir)
                run_info = {
                    'name': run_dir.name,
                    'path': str(run_dir),
                    'size_mb': round(run_size / (1024 * 1024), 2),
                    'created': datetime.fromtimestamp(run_dir.stat().st_ctime),
                    'age_days': (datetime.now() - datetime.fromtimestamp(run_dir.stat().st_ctime)).days
                }
                runs.append(run_info)
                total_size += run_size
        
        return {
            'total_size_mb': round(total_size / (1024 * 1024), 2),
            'total_size_gb': round(total_size / (1024 * 1024 * 1024), 2),
            'total_runs': len(runs),
            'runs': runs
        }
    
    def _get_directory_size(self, path):
        """Get total size of directory in bytes"""
        total_size = 0
        for dirpath, dirnames, filenames in os.walk(path):
            for filename in filenames:
                filepath = os.path.join(dirpath, filename)
                if os.path.exists(filepath):
                    total_size += os.path.getsize(filepath)
        return total_size
    
    def cleanup_old_runs(self, dry_run=False):
        """Clean up old launcher runs based on configuration"""
        storage_info = self.get_storage_info()
        
        if storage_info['total_runs'] == 0:
            logger.info("No launcher runs found to clean up")
            return
        
        runs_to_delete = []
        
        # Sort runs by age (oldest first)
        runs_by_age = sorted(storage_info['runs'], key=lambda x: x['created'])
        
        # Apply cleanup rules
        for i, run in enumerate(runs_by_age):
            should_delete = False
            reason = ""
            
            # Rule 1: Keep only last N runs
            if i < len(runs_by_age) - self.config['max_runs_to_keep']:
                should_delete = True
                reason = f"Exceeds max runs limit ({self.config['max_runs_to_keep']})"
            
            # Rule 2: Don't delete recent runs (minimum days)
            elif run['age_days'] < self.config['min_days_to_keep']:
                should_delete = False
                reason = f"Too recent (< {self.config['min_days_to_keep']} days)"
            
            # Rule 3: Delete if total size exceeds threshold
            elif storage_info['total_size_gb'] > self.config['auto_cleanup_threshold_gb']:
                should_delete = True
                reason = f"Total size exceeds {self.config['auto_cleanup_threshold_gb']}GB"
            
            if should_delete and reason != "Too recent":
                runs_to_delete.append((run, reason))
        
        if not runs_to_delete:
            logger.info("No runs need to be deleted")
            return
        
        logger.info(f"Found {len(runs_to_delete)} runs to delete:")
        total_savings_mb = 0
        
        for run, reason in runs_to_delete:
            total_savings_mb += run['size_mb']
            logger.info(f"  - {run['name']}: {run['size_mb']}MB ({reason})")
            
            if not dry_run:
                try:
                    shutil.rmtree(run['path'])
                    logger.info(f"    ✓ Deleted {run['name']}")
                except Exception as e:
                    logger.error(f"    ✗ Failed to delete {run['name']}: {e}")
        
        if dry_run:
            logger.info(f"DRY RUN: Would free {total_savings_mb:.1f}MB of storage")
        else:
            logger.info(f"Cleanup completed. Freed {total_savings_mb:.1f}MB of storage")
    
    def compress_old_runs(self, dry_run=False):
        """Compress old launcher runs to save space"""
        storage_info = self.get_storage_info()
        
        for run in storage_info['runs']:
            if run['age_days'] >= self.config['compress_old_runs_days']:
                run_path = Path(run['path'])
                compressed_path = run_path.parent / f"{run['name']}.tar.gz"
                
                if not compressed_path.exists():
                    logger.info(f"Compressing old run: {run['name']} ({run['size_mb']}MB)")
                    
                    if not dry_run:
                        try:
                            shutil.make_archive(str(compressed_path.with_suffix('')), 'gztar', run_path)
                            original_size = run['size_mb']
                            compressed_size = round(compressed_path.stat().st_size / (1024 * 1024), 2)
                            savings = original_size - compressed_size
                            
                            # Remove original directory
                            shutil.rmtree(run_path)
                            
                            logger.info(f"  ✓ Compressed {run['name']}: {original_size}MB → {compressed_size}MB (saved {savings:.1f}MB)")
                        except Exception as e:
                            logger.error(f"  ✗ Failed to compress {run['name']}: {e}")
                    else:
                        logger.info(f"  DRY RUN: Would compress {run['name']}")
    
    def optimize_models(self, dry_run=False):
        """Optimize AutoGluon models to reduce storage"""
        storage_info = self.get_storage_info()
        
        for run in storage_info['runs']:
            run_path = Path(run['path'])
            models_dir = run_path / 'models'
            
            if models_dir.exists():
                for model_dir in models_dir.glob('autogluon_*'):
                    if model_dir.is_dir():
                        # Check for AutoGluon model artifacts that can be optimized
                        large_files = []
                        for file_path in model_dir.rglob('*'):
                            if file_path.is_file() and file_path.stat().st_size > 10 * 1024 * 1024:  # > 10MB
                                large_files.append(file_path)
                        
                        if large_files:
                            logger.info(f"Found large model files in {model_dir.name}:")
                            for file_path in large_files:
                                size_mb = round(file_path.stat().st_size / (1024 * 1024), 2)
                                logger.info(f"  - {file_path.name}: {size_mb}MB")
                        
                        # Note: Actual model optimization would require AutoGluon-specific code
                        # This is a placeholder for potential optimizations
    
    def set_storage_limits(self, max_size_gb=None, max_runs=None, min_days=None):
        """Update storage configuration limits"""
        if max_size_gb is not None:
            self.config['max_total_size_gb'] = max_size_gb
            self.config['auto_cleanup_threshold_gb'] = max_size_gb * 0.8  # 80% threshold
        
        if max_runs is not None:
            self.config['max_runs_to_keep'] = max_runs
        
        if min_days is not None:
            self.config['min_days_to_keep'] = min_days
        
        logger.info(f"Updated storage limits: {self.config}")
    
    def generate_storage_report(self):
        """Generate detailed storage usage report"""
        storage_info = self.get_storage_info()
        
        report = f"""
# Launcher Storage Report
Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

## Current Usage
- **Total Storage**: {storage_info['total_size_mb']} MB ({storage_info['total_size_gb']} GB)
- **Total Runs**: {storage_info['total_runs']}
- **Storage Limit**: {self.config['max_total_size_gb']} GB
- **Usage**: {(storage_info['total_size_gb'] / self.config['max_total_size_gb'] * 100):.1f}% of limit

## Configuration
- **Max Runs to Keep**: {self.config['max_runs_to_keep']}
- **Min Days to Keep**: {self.config['min_days_to_keep']}
- **Auto-cleanup Threshold**: {self.config['auto_cleanup_threshold_gb']} GB
- **Compression After**: {self.config['compress_old_runs_days']} days

## Recent Runs
"""
        
        for run in storage_info['runs'][:10]:  # Show last 10 runs
            report += f"- **{run['name']}**: {run['size_mb']} MB (age: {run['age_days']} days)\n"
        
        if storage_info['total_runs'] > 10:
            report += f"- ... and {storage_info['total_runs'] - 10} more runs\n"
        
        # Recommendations
        report += "\n## Recommendations\n"
        
        if storage_info['total_size_gb'] > self.config['auto_cleanup_threshold_gb']:
            report += "- ⚠️  **Storage usage high** - consider running cleanup\n"
        
        if storage_info['total_runs'] > self.config['max_runs_to_keep']:
            report += f"- 🗂️  **Too many runs** - consider reducing to {self.config['max_runs_to_keep']}\n"
        
        old_runs = [r for r in storage_info['runs'] if r['age_days'] >= self.config['compress_old_runs_days']]
        if old_runs:
            report += f"- 📦 **{len(old_runs)} old runs** can be compressed to save space\n"
        
        if storage_info['total_size_gb'] < 1.0:
            report += "- ✅ **Storage usage is healthy**\n"
        
        return report

def main():
    parser = argparse.ArgumentParser(description="Manage AutoML launcher storage")
    parser.add_argument('--action', 
                       choices=['status', 'cleanup', 'compress', 'optimize', 'report'],
                       default='status',
                       help='Action to perform')
    parser.add_argument('--dry-run', action='store_true',
                       help='Show what would be done without actually doing it')
    parser.add_argument('--max-size-gb', type=float,
                       help='Set maximum storage size in GB')
    parser.add_argument('--max-runs', type=int,
                       help='Set maximum number of runs to keep')
    parser.add_argument('--min-days', type=int,
                       help='Set minimum days to keep runs')
    
    args = parser.parse_args()
    
    manager = LauncherStorageManager()
    
    # Update configuration if provided
    if args.max_size_gb or args.max_runs or args.min_days:
        manager.set_storage_limits(args.max_size_gb, args.max_runs, args.min_days)
    
    # Perform requested action
    if args.action == 'status':
        info = manager.get_storage_info()
        print(f"💾 Launcher Storage Status:")
        print(f"   Total Size: {info['total_size_mb']} MB ({info['total_size_gb']} GB)")
        print(f"   Total Runs: {info['total_runs']}")
        print(f"   Storage Limit: {manager.config['max_total_size_gb']} GB")
        
        if info['total_runs'] > 0:
            print(f"\n📊 Recent Runs:")
            for run in info['runs'][:5]:
                print(f"   - {run['name']}: {run['size_mb']} MB ({run['age_days']} days old)")
    
    elif args.action == 'cleanup':
        print(f"🧹 Cleaning up old launcher runs {'(DRY RUN)' if args.dry_run else ''}...")
        manager.cleanup_old_runs(dry_run=args.dry_run)
    
    elif args.action == 'compress':
        print(f"📦 Compressing old launcher runs {'(DRY RUN)' if args.dry_run else ''}...")
        manager.compress_old_runs(dry_run=args.dry_run)
    
    elif args.action == 'optimize':
        print(f"⚡ Optimizing launcher models {'(DRY RUN)' if args.dry_run else ''}...")
        manager.optimize_models(dry_run=args.dry_run)
    
    elif args.action == 'report':
        report = manager.generate_storage_report()
        print(report)
        
        # Save report to file
        report_path = manager.paths['artifacts_path'] / 'launcher_storage_report.md'
        with open(report_path, 'w') as f:
            f.write(report)
        print(f"\n📋 Full report saved to: {report_path}")

if __name__ == "__main__":
    main()
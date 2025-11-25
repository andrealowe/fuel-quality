#!/usr/bin/env python3
"""
MLflow Experiment Cleanup Utility

Deletes all runs from a specified MLflow experiment.
Use with caution - this action cannot be undone!
"""

import mlflow
import argparse
import sys
from mlflow.tracking import MlflowClient

def cleanup_experiment(experiment_name, dry_run=False):
    """Delete all runs from an MLflow experiment"""
    
    try:
        # Initialize MLflow client
        client = MlflowClient()
        
        # Get experiment by name
        experiment = client.get_experiment_by_name(experiment_name)
        if not experiment:
            print(f"❌ Experiment '{experiment_name}' not found")
            return False
        
        experiment_id = experiment.experiment_id
        print(f"Found experiment: {experiment_name} (ID: {experiment_id})")
        
        # Get all runs in the experiment (handle pagination)
        all_runs = []
        page_token = None
        max_results = 1000  # MLflow default limit
        
        while True:
            search_result = client.search_runs(
                experiment_ids=[experiment_id],
                run_view_type=mlflow.entities.ViewType.ACTIVE_ONLY,  # Only get active runs for deletion
                max_results=max_results,
                page_token=page_token
            )
            
            runs = search_result if hasattr(search_result, '__iter__') else search_result.runs if hasattr(search_result, 'runs') else []
            if not runs:
                break
                
            all_runs.extend(runs)
            
            # Check for pagination
            if hasattr(search_result, 'next_page_token') and search_result.next_page_token:
                page_token = search_result.next_page_token
            else:
                break
        
        runs = all_runs
        
        if not runs:
            print(f"✅ No runs found in experiment '{experiment_name}'")
            return True
        
        print(f"Found {len(runs)} runs to delete")
        print()
        
        if dry_run:
            print("🔍 DRY RUN - Would delete these runs:")
            print("-" * 60)
            for run in runs:
                status = run.info.status
                name = run.data.tags.get('mlflow.runName', 'Unnamed')
                print(f"  Run ID: {run.info.run_id}")
                print(f"  Name: {name}")
                print(f"  Status: {status}")
                print(f"  Start: {run.info.start_time}")
                print()
            print(f"Total runs that would be deleted: {len(runs)}")
            print("\nRun without --dry-run to actually delete these runs")
            return True
        
        # Confirm deletion
        print("⚠️  WARNING: This will permanently delete all runs!")
        print("   This action cannot be undone.")
        print()
        response = input(f"Delete {len(runs)} runs from '{experiment_name}'? (yes/no): ")
        
        if response.lower() != 'yes':
            print("❌ Deletion cancelled by user")
            return False
        
        # Delete all runs
        print(f"\n🗑️  Deleting {len(runs)} runs...")
        deleted_count = 0
        failed_count = 0
        
        for i, run in enumerate(runs, 1):
            try:
                run_id = run.info.run_id
                name = run.data.tags.get('mlflow.runName', 'Unnamed')
                
                # Delete the run
                client.delete_run(run_id)
                deleted_count += 1
                print(f"  [{i:3d}/{len(runs)}] ✅ Deleted: {name[:50]}...")
                
            except Exception as e:
                failed_count += 1
                print(f"  [{i:3d}/{len(runs)}] ❌ Failed: {name[:50]}... - {e}")
        
        print()
        print("=" * 60)
        print("CLEANUP SUMMARY")
        print("=" * 60)
        print(f"Experiment: {experiment_name}")
        print(f"Total runs: {len(runs)}")
        print(f"Deleted: {deleted_count}")
        print(f"Failed: {failed_count}")
        
        if deleted_count == len(runs):
            print("✅ All runs deleted successfully!")
        elif deleted_count > 0:
            print(f"⚠️  Partial success: {deleted_count}/{len(runs)} runs deleted")
        else:
            print("❌ No runs were deleted")
        
        return deleted_count > 0
        
    except Exception as e:
        print(f"❌ Error cleaning up experiment: {e}")
        import traceback
        traceback.print_exc()
        return False

def list_experiments():
    """List all available experiments"""
    try:
        client = MlflowClient()
        experiments = client.search_experiments()
        
        print("Available MLflow Experiments:")
        print("-" * 60)
        for exp in experiments:
            run_count = len(client.search_runs([exp.experiment_id]))
            print(f"  {exp.name} (ID: {exp.experiment_id}, Runs: {run_count})")
        
        return True
        
    except Exception as e:
        print(f"❌ Error listing experiments: {e}")
        return False

def main():
    parser = argparse.ArgumentParser(description="Clean up MLflow experiment runs")
    parser.add_argument("experiment_name", nargs='?', 
                       help="Name of the experiment to clean up")
    parser.add_argument("--dry-run", action="store_true", 
                       help="Show what would be deleted without actually deleting")
    parser.add_argument("--list", action="store_true", 
                       help="List all available experiments")
    
    args = parser.parse_args()
    
    if args.list:
        list_experiments()
        return
    
    if not args.experiment_name:
        print("❌ Please specify an experiment name or use --list to see available experiments")
        sys.exit(1)
    
    success = cleanup_experiment(args.experiment_name, dry_run=args.dry_run)
    
    if not success:
        sys.exit(1)

if __name__ == "__main__":
    main()
#!/usr/bin/env python3
"""
Check the actual status of runs in an MLflow experiment
"""

import mlflow
from mlflow.tracking import MlflowClient
from mlflow.entities import ViewType

def check_experiment_runs(experiment_name):
    """Check all runs in an experiment including deleted ones"""
    
    try:
        client = MlflowClient()
        experiment = client.get_experiment_by_name(experiment_name)
        
        if not experiment:
            print(f"❌ Experiment '{experiment_name}' not found")
            return
        
        experiment_id = experiment.experiment_id
        print(f"Experiment: {experiment_name} (ID: {experiment_id})")
        print("=" * 60)
        
        # Get active runs
        active_runs = client.search_runs(
            experiment_ids=[experiment_id],
            run_view_type=ViewType.ACTIVE_ONLY
        )
        
        # Get deleted runs  
        deleted_runs = client.search_runs(
            experiment_ids=[experiment_id],
            run_view_type=ViewType.DELETED_ONLY
        )
        
        # Get all runs
        all_runs = client.search_runs(
            experiment_ids=[experiment_id],
            run_view_type=ViewType.ALL
        )
        
        print(f"Active runs: {len(active_runs)}")
        print(f"Deleted runs: {len(deleted_runs)}")
        print(f"Total runs: {len(all_runs)}")
        print()
        
        if len(active_runs) > 0:
            print("Sample active runs:")
            for i, run in enumerate(active_runs[:5]):
                name = run.data.tags.get('mlflow.runName', 'Unnamed')
                status = run.info.status
                print(f"  {i+1}. {name} - Status: {status}")
            if len(active_runs) > 5:
                print(f"  ... and {len(active_runs) - 5} more active runs")
            print()
        
        if len(deleted_runs) > 0:
            print("Sample deleted runs:")
            for i, run in enumerate(deleted_runs[:5]):
                name = run.data.tags.get('mlflow.runName', 'Unnamed')
                status = run.info.status
                print(f"  {i+1}. {name} - Status: {status}")
            if len(deleted_runs) > 5:
                print(f"  ... and {len(deleted_runs) - 5} more deleted runs")
        
        return {
            'active': len(active_runs),
            'deleted': len(deleted_runs),
            'total': len(all_runs)
        }
        
    except Exception as e:
        print(f"❌ Error checking experiment: {e}")
        return None

if __name__ == "__main__":
    result = check_experiment_runs("diesel_fuel_quality_automl_comparison")
    
    if result:
        print("\n" + "=" * 60)
        if result['active'] > 0:
            print("⚠️  There are still active runs visible in the UI")
            print("The delete operation may not have worked as expected")
        else:
            print("✅ No active runs - they should not appear in the UI")
            print("All runs are properly deleted/archived")
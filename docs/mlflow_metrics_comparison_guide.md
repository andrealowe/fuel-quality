# MLflow Metrics Comparison Guide

## Standardized Comparison Metrics

All Flow training scripts now log **3 standardized comparison metrics** that enable easy comparison across frameworks in the MLflow UI:

### Core Comparison Metrics

| Metric Name | Description | Range | Best Value |
|-------------|-------------|--------|------------|
| `comparison_r2` | R-squared (coefficient of determination) | 0.0 - 1.0 | Higher is better |
| `comparison_mae` | Mean Absolute Error | 0+ | Lower is better |
| `comparison_rmse` | Root Mean Square Error | 0+ | Lower is better |

### Where These Metrics Appear

1. **Training Suite Parent Runs** ✅: Each framework's training suite logs these metrics for their best configuration:
   - `autogluon_training_suite` - logs `comparison_r2`, `comparison_mae`, `comparison_rmse`
   - `flaml_training_suite` - logs `comparison_r2`, `comparison_mae`, `comparison_rmse`
   - `h2o_training_suite` - logs `comparison_r2`, `comparison_mae`, `comparison_rmse`
   - `traditional_training_suite` - logs `comparison_r2`, `comparison_mae`, `comparison_rmse`

2. **Overall Flow Run** ✅: The model comparison task logs the champion model's metrics:
   - `model_comparison_and_selection` - logs `comparison_r2`, `comparison_mae`, `comparison_rmse`

**All 5 runs** (4 training suites + 1 comparison) output the same 3 standardized metrics for easy comparison!

### Using MLflow UI for Comparison

#### Method 1: Training Suite Comparison
1. Navigate to the `diesel_fuel_quality_automl_comparison` experiment
2. Filter to show only training suite runs:
   - `autogluon_training_suite`
   - `flaml_training_suite` 
   - `h2o_training_suite`
   - `traditional_training_suite`
3. Add columns for `comparison_r2`, `comparison_mae`, and `comparison_rmse`
4. Sort by any metric to compare frameworks directly

#### Method 2: All Parent Runs View
1. Navigate to the `diesel_fuel_quality_automl_comparison` experiment  
2. Filter runs to show only parent runs (exclude child runs)
3. Add columns for `comparison_r2`, `comparison_mae`, and `comparison_rmse`
4. Compare all 5 runs (4 training suites + 1 comparison) together

#### Method 3: Compare Runs
1. Select the 4 training suite runs + the comparison run
2. Click "Compare" in MLflow UI  
3. View side-by-side metric comparison
4. Generate comparison charts

#### Method 4: Metrics Plots
1. Go to any experiment run
2. Navigate to "Metrics" tab
3. Plot `comparison_r2`, `comparison_mae`, or `comparison_rmse` across runs
4. Easily identify best performing framework

### Additional Framework-Specific Metrics

Each framework also logs detailed metrics for comprehensive analysis:

#### Common Metrics (All Frameworks)
- `weighted_r2` - Primary validation R²
- `test_weighted_r2` - Test set R²
- `mean_mae` - Mean MAE across targets
- `mean_rmse` - Mean RMSE across targets
- `consistency_score` - Performance consistency measure
- `total_training_time` - Framework training time
- `primary_score` - Composite scoring metric

#### Framework-Specific Metrics
- **AutoGluon**: Target-specific metrics per predictor
- **FLAML**: `estimator_diversity` score
- **H2O AutoML**: `algorithm_diversity` and `total_models_trained`
- **Traditional ML**: Optuna trial information

### Best Practices for Comparison

1. **Use R² as primary metric** - `comparison_r2` for overall model performance
2. **Consider error metrics together** - Both `comparison_mae` and `comparison_rmse` provide insights
3. **Account for training time** - Check `total_training_time` for efficiency comparison
4. **Review consistency** - Use `consistency_score` for robust model selection

### Example MLflow Query

```python
import mlflow

# Get comparison metrics for all frameworks
experiment = mlflow.get_experiment_by_name("diesel_fuel_quality_automl_comparison")
runs = mlflow.search_runs(
    experiment_ids=[experiment.experiment_id],
    filter_string="tags.run_type = 'training' and tags.is_parent = 'true'",
    order_by=["metrics.comparison_r2 DESC"]
)

# Compare frameworks
framework_performance = runs[['tags.framework', 'metrics.comparison_r2', 
                            'metrics.comparison_mae', 'metrics.comparison_rmse']]
print(framework_performance)
```

This standardization makes it easy to identify the best performing framework and understand model performance trade-offs across the multi-AutoML pipeline.
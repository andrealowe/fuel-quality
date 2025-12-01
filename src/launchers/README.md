# AutoML Fuel Quality Launcher

Self-service AutoML for oil & gas domain experts. Train fuel quality prediction models without ML expertise.

## Summary

| What | Details |
|------|---------|
| **Purpose** | Train ML models for diesel fuel quality prediction |
| **Users** | Domain experts (no ML knowledge required) |
| **Inputs** | Sensor CSV, operation logs, equipment photos, or multi-modal data |
| **Outputs** | Trained model + performance report + experiment tracking |
| **Technology** | AutoGluon (Tabular + MultiModal for images) |

**How it works**: Upload data → Select training options → Get trained model + report

---

## Quick Start

### 1. Create Domino Launcher

Go to **Deployments > Launchers > New Launcher**, click "Switch to JSON edit mode", paste:

```json
{
  "name": "AutoML Fuel Quality Predictor",
  "description": "Train ML models for fuel quality prediction from sensor data, logs, or images",
  "command": "python src/launchers/automl_fuel_quality_launcher.py --data_source ${data_source} --training_intensity ${training_intensity} --business_priority ${business_priority} --data_file ${data_file} --data_quality_check ${data_quality_check}",
  "valuePassType": "CommandLineSubstitutionPass",
  "parameters": [
    {"name": "data_source", "parameterType": "Select", "description": "Data type", "allowedValues": [{"value": "process_sensors"}, {"value": "operation_logs"}, {"value": "equipment_photos"}, {"value": "multi_modal"}]},
    {"name": "training_intensity", "parameterType": "Select", "description": "Training time", "allowedValues": [{"value": "quick"}, {"value": "standard_training"}, {"value": "production_quality"}]},
    {"name": "business_priority", "parameterType": "Select", "description": "Optimization goal", "allowedValues": [{"value": "accuracy"}, {"value": "speed"}, {"value": "interpretability"}]},
    {"name": "data_file", "parameterType": "File", "description": "Upload data (or leave empty for demo)"},
    {"name": "data_quality_check", "parameterType": "Checkbox", "defaultValue": true, "description": "Run data quality checks"}
  ],
  "environmentId": "YOUR_ENV_ID",
  "hardwareTierId": "medium-k8s"
}
```

Update `environmentId` and `hardwareTierId` for your Domino instance.

### 2. Run the Launcher

| Parameter | Options | Description |
|-----------|---------|-------------|
| Data Source | `process_sensors`, `operation_logs`, `equipment_photos`, `multi_modal` | Type of input data |
| Training Intensity | `quick` (5min), `standard_training` (15min), `production_quality` (1hr) | Time budget |
| Business Priority | `accuracy`, `speed`, `interpretability` | Model optimization goal |
| Data File | Upload or leave empty | Empty = uses synthetic demo data |

## Data Types

| Data Source | Input Format | Auto-Selected Target | Use Case |
|-------------|--------------|---------------------|----------|
| `process_sensors` | CSV with sensor columns | `fuel_quality_score` | Real-time quality monitoring |
| `operation_logs` | Text file (entries separated by `\n\n`) | `estimated_quality_score` | Log-based quality analysis |
| `equipment_photos` | Image folder OR CSV with image paths | `image_quality_score` | Visual inspection scoring |
| `multi_modal` | CSV with mixed features | `fuel_quality_score` | Combined data analysis |

### Image Support (equipment_photos)

The launcher uses **AutoGluon MultiModal** for image **classification**:

**Folder structure** (required):
```
sample_images/
├── good/           # Images of good condition equipment
│   ├── img1.jpg
│   └── img2.jpg
└── poor/           # Images of poor/defective equipment
    ├── img3.jpg
    └── img4.jpg
```

The folder names become class labels. The model learns to classify images into these categories.

**What the model predicts**: Equipment condition class (e.g., `good` or `poor`)

**Report includes**: Sample images from each class, classification accuracy

Supported formats: `.jpg`, `.jpeg`, `.png`, `.bmp`, `.gif`, `.tiff`

## Example Files

Located in `example-uploads/`:

| File | Data Source | Samples |
|------|-------------|---------|
| `process_sensors_example.csv` | process_sensors | 500 |
| `operation_logs_example.txt` | operation_logs | 250 |
| `equipment_photos_example.csv` | equipment_photos | 200 (metadata) |
| `sample_images/` | equipment_photos | 30 (actual images) |
| `multi_modal_example.csv` | multi_modal | 150 |

**Minimum samples**: 100+ for tabular data, 20+ for images.

## Output

Results saved to `/mnt/artifacts/launcher_results/{data_source}/`:

```
/mnt/artifacts/launcher_results/
├── process_sensors/           # Overwritten each run
├── operation_logs/
├── equipment_photos/
└── multi_modal/
    ├── models/                # Trained AutoGluon models
    ├── reports/
    │   ├── automl_training_report.md
    │   ├── training_results.json
    │   ├── input_sample.csv
    │   └── data_quality_report.json
    └── visualizations/
```

**Storage**: Each data type has one folder that is overwritten on each run (max 4 folders total).

## Experiment Tracking

All runs are logged to **Domino Experiments** under the experiment name `Launcher-runs`.

**Logged data:**
- Parameters: data_source, training_intensity, business_priority, sample counts
- Metrics: R², RMSE, MAE, Pearson correlation
- Artifacts: Training report, results JSON, data quality report

**View experiments:** Go to **Experiments** in Domino and select `Launcher-runs` to compare runs.

## Requirements

- Python 3.8+
- AutoGluon Tabular (`pip install autogluon.tabular>=1.0`)
- AutoGluon MultiModal (`pip install autogluon.multimodal>=1.0`) - for image support
- Medium compute tier recommended (4+ CPU, 16GB+ RAM)
- GPU recommended for image training

## Troubleshooting

| Issue | Solution |
|-------|----------|
| "Insufficient data" | Need 100+ samples. Leave file empty to use synthetic data. |
| Poor performance | Use `production_quality` training intensity |
| Slow training | Use `quick` intensity or `speed` priority |

# AutoML Fuel Quality Launcher

Self-service AutoML for oil & gas domain experts. Train fuel quality prediction models without ML expertise.

| | |
|---|---|
| **Purpose** | Train ML models for diesel fuel quality prediction |
| **Users** | Domain experts (no ML knowledge required) |
| **Inputs** | Sensor CSV, operation logs, equipment images, or multi-modal data |
| **Outputs** | Trained model + performance report + MLflow experiment tracking |
| **Technology** | AutoGluon (Tabular + MultiModal) |

---

## Quick Start

**Deployments → Launchers → New Launcher → JSON edit mode:**

```json
{
  "name": "AutoML Fuel Quality Predictor",
  "description": "Train ML models for fuel quality prediction",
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

---

## Parameters

| Parameter | Options | Description |
|-----------|---------|-------------|
| Data Source | `process_sensors`, `operation_logs`, `equipment_photos`, `multi_modal` | Input data type |
| Training Intensity | `quick` (5min), `standard_training` (15min), `production_quality` (1hr) | Time budget |
| Business Priority | `accuracy`, `speed`, `interpretability` | Optimization goal |
| Data File | Upload or leave empty | Empty uses synthetic demo data |

---

## Data Sources

| Source | Format | Target | Use Case |
|--------|--------|--------|----------|
| `process_sensors` | CSV with sensor columns | `fuel_quality_score` | Real-time monitoring |
| `operation_logs` | Text file (`\n\n` separated) | `estimated_quality_score` | Log analysis |
| `equipment_photos` | Image folder by class | `equipment_condition` | Visual inspection |
| `multi_modal` | CSV with mixed features | `fuel_quality_score` | Combined analysis |

### Image Classification

Organize images by class folder:
```
sample_images/
├── good/    # Normal equipment (100 images)
└── poor/    # Defective equipment (93 images)
```

Sample dataset: [MVTec AD Metal Nut](https://www.mvtec.com/company/research/datasets/mvtec-ad) (CC BY-NC-SA 4.0)

---

## Output

Results saved to `/mnt/artifacts/launcher_results/{data_source}/`:

```
models/                    # Trained AutoGluon models
reports/
├── automl_training_report.md
├── training_results.json
└── input_sample.csv
```

Each data source folder is overwritten per run (max 4 folders).

---

## Experiment Tracking

All runs logged to **Domino Experiments** under `Launcher-runs`:
- Parameters: data_source, training_intensity, business_priority
- Metrics: R², RMSE, MAE (regression) or Accuracy (classification)
- Artifacts: Reports, model metadata

---

## Notebooks

Interactive tutorials in `/mnt/code/notebooks/`:

| Notebook | Description |
|----------|-------------|
| `AutoML_Fuel_Quality_Demo.ipynb` | AutoGluon tabular regression on fuel quality data |
| `AutoML_Image_Classification_AutoGluon.ipynb` | Image classification with MVTec AD dataset |
| `FLAML_AutoML_Visualization_Demo.ipynb` | FLAML AutoML with training visualizations |
| `Export-Model-to-Docker.ipynb` | Export trained models to Docker containers |

---

## Requirements

- Python 3.8+
- AutoGluon Tabular & MultiModal (`pip install autogluon`)
- Medium compute tier (4+ CPU, 16GB+ RAM)
- GPU recommended for image training

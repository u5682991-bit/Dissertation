# UCF All Anomaly Detection

Binary video anomaly detection for the UCF-Crimes dataset. The project treats every UCF-Crimes anomaly category as label `1` and normal videos as label `0`, while preserving the original anomaly class for per-class evaluation.

## Repository Layout

```text
ucf_all_anomaly_detection/
  configs/              Experiment configuration files
  src/                  Feature extraction, training, prediction, evaluation, dashboards
  tools/                Small project maintenance scripts
  requirements.txt      Python dependencies
  README.md             Project guide
```

Large files are intentionally not stored in the GitHub-ready project folder. Keep them beside the repository:

```text
data_external/
  datasets/UCF_Crimes/  Original UCF-Crimes dataset
  models/yolov8n.pt     YOLO person detector weights
  artifacts/outputs/    Previous training outputs, figures, checkpoints, predictions
  archives/             Original large zip/rar archives
```

## Setup

Create a virtual environment from inside `ucf_all_anomaly_detection`:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

The default config expects this local structure:

```text
D:\yolo_data\
  ucf_all_anomaly_detection\
  data_external\
    datasets\UCF_Crimes\
    models\yolov8n.pt
```

If your dataset is elsewhere, edit `configs/default.yaml`.

## Main Pipeline

Run commands from the project directory:

```powershell
cd D:\yolo_data\ucf_all_anomaly_detection
```

Build train/validation/test manifests:

```powershell
python -m src.build_manifest --config configs/default.yaml
```

Extract MobileNetV3 hybrid ROI features:

```powershell
python -m src.extract_features_mobilenetv3_hybrid_roi --config configs/default.yaml --max-reuse-frames 12
```

Train the LSTM model:

```powershell
python -m src.train_lstm --config configs/default.yaml --feature-index outputs/indices/feature_index_mobilenetv3_large_hybrid_roi.csv --run-dir outputs/lstm_hybrid_roi
```

Predict and evaluate:

```powershell
python -m src.predict --config configs/default.yaml --split test --feature-index outputs/indices/feature_index_mobilenetv3_large_hybrid_roi.csv --checkpoint outputs/lstm_hybrid_roi/checkpoints/best_lstm.pt --prediction-dir outputs/predictions
python -m src.evaluate --config configs/default.yaml --split test --prediction-dir outputs/predictions
```

Or run the pipeline wrapper:

```powershell
python -m src.run_pipeline --config configs/default.yaml --split test
```

## Notes For GitHub

Do not commit datasets, videos, checkpoints, extracted features, generated outputs, virtual environments, or local editor folders. The `.gitignore` file already excludes these paths and file types.

Previous outputs were moved out of the repository into `../data_external/artifacts/outputs`. Restore or copy them back only when you need to inspect old experiment artifacts locally.

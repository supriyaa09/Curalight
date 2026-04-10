# Curalight

Lightweight and explainable pancreatic CT classification for offline, CPU-first deployment.

## 1. Project Summary

Curalight provides an end-to-end workflow for binary CT image classification:

- Class `0`: Normal
- Class `1`: Suspicious

The repository includes:

- Python training and evaluation pipeline.
- int8 TensorFlow Lite export for edge inference.
- Flutter mobile application scaffold for on-device deployment.

## 2. Repository Layout

```text
configs/         Training and export configuration
data/            Raw and processed datasets plus split CSV files
docs/            Dataset setup and roadmap notes
mobile/          Flutter mobile client
outputs/         Trained and exported model artifacts
scripts/         PowerShell helper scripts
src/             Training, evaluation, inference, export code
```

## 3. Environment Setup

### 3.1 Requirements

- Windows PowerShell (recommended for provided scripts)
- Python 3.10+
- Flutter SDK (only for mobile app execution)

### 3.2 Python Environment

From project root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Alternatively, use:

```powershell
.\scripts\run_train.ps1
```

## 4. Data Preparation

Use the documented dataset process in `docs/dataset_setup.md`.

Expected processed structure:

```text
data/
  images/
  splits/
    train.csv
    val.csv
    test.csv
```

Each split CSV must contain:

- `image_path`: path relative to `data/images` or the configured image root
- `label`: `0` (Normal) or `1` (Suspicious)

## 5. Training

Default training command:

```powershell
python src/train.py --config configs/default.yaml
```

This produces model artifacts in `outputs/`, including:

- `best_model.keras`
- `final_model.keras`

## 6. Evaluation

Evaluate either `.keras` or `.tflite` model files:

```powershell
python src/evaluate.py --model outputs/best_model.keras --test-csv data/splits/test.csv --image-root data/images --input-size 224
```

Example for TFLite evaluation:

```powershell
python src/evaluate.py --model outputs/model_int8.tflite --test-csv data/splits/test.csv --image-root data/images --input-size 224
```

Reported metrics include accuracy, precision, recall, F1 score, sensitivity, specificity, and confusion matrix values.

## 7. TFLite Export

Export quantized int8 model from a trained Keras checkpoint:

```powershell
python src/export_tflite.py --config configs/default.yaml --model outputs/best_model.keras
```

Output is written to `outputs/` using the configured export file name (default `model_int8.tflite`).

## 8. Single-Image Inference

Run inference on one image with a TFLite model:

```powershell
python src/infer.py --model outputs/model_int8.tflite --image path\to\image.png
```

The script prints predicted class and raw probability vector.

## 9. Mobile Integration

Copy the exported TFLite file to:

```text
mobile/assets/models/model_int8.tflite
```

Then run the Flutter app:

```powershell
cd mobile
flutter pub get
flutter run
```

## 10. Configuration

Primary configuration file:

- `configs/default.yaml`

This controls dataset paths, model input size, batch size, learning rate, epochs, and export settings.

## 11. Current Scope and Notes

- Current training pipeline performs binary image classification.
- Explainability utilities are present in the repository but may require additional project-specific wiring depending on evaluation workflow.
- The root workflow is Python + Flutter; there is no active Flask deployment path in this codebase.

## 12. Documentation

- Dataset guide: `docs/dataset_setup.md`
- Project roadmap: `docs/roadmap.md`

## 13. Disclaimer

This project is intended for research and prototyping. It is not a certified medical device and must not be used as a standalone diagnostic system in clinical practice.

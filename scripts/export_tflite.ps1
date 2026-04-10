$ErrorActionPreference = 'Stop'

. .\.venv\Scripts\Activate.ps1
python src/export_tflite.py --config configs/default.yaml --model outputs/best_model.keras

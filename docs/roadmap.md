# Curalight Roadmap

## Phase 1: Data and Baseline

- Curate and clean CT dataset splits.
- Train MobileNetV3 baseline.
- Track sensitivity, specificity, and AUC.

## Phase 2: Explainability and Optimization

- Add Grad-CAM overlays for validation samples.
- Apply pruning and accuracy recovery training.
- Export and benchmark int8 TFLite model.

## Phase 3: Mobile Deployment

- Integrate `model_int8.tflite` in Flutter app.
- Validate on-device latency and memory use.
- Add offline reporting and local-only storage.

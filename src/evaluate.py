from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score


def preprocess(image_path: Path, input_size: int = 224) -> np.ndarray:
    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"Could not read image: {image_path}")
    image = cv2.resize(image, (input_size, input_size), interpolation=cv2.INTER_AREA)
    image = image.astype(np.float32) / 255.0
    image = np.stack([image, image, image], axis=-1)
    return image


def evaluate_keras(model_path: Path, image_paths: list[Path], y_true: np.ndarray, input_size: int) -> np.ndarray:
    model = tf.keras.models.load_model(model_path)
    preds = []
    for p in image_paths:
        image = preprocess(p, input_size)
        probs = model.predict(image[np.newaxis, ...], verbose=0)[0]
        preds.append(int(np.argmax(probs)))
    return np.array(preds, dtype=np.int32)


def evaluate_tflite(model_path: Path, image_paths: list[Path], y_true: np.ndarray, input_size: int) -> np.ndarray:
    interpreter = tf.lite.Interpreter(model_path=str(model_path), num_threads=1)
    interpreter.allocate_tensors()

    input_details = interpreter.get_input_details()[0]
    output_details = interpreter.get_output_details()[0]

    preds = []
    for p in image_paths:
        image = preprocess(p, input_size)

        input_tensor = image[np.newaxis, ...]
        if input_details["dtype"] == np.uint8:
            input_tensor = (input_tensor * 255).astype(np.uint8)
        else:
            input_tensor = input_tensor.astype(np.float32)

        interpreter.set_tensor(input_details["index"], input_tensor)
        interpreter.invoke()
        output = interpreter.get_tensor(output_details["index"])

        if output_details["dtype"] == np.uint8:
            scale, zero_point = output_details["quantization"]
            if scale > 0:
                output = (output.astype(np.float32) - zero_point) * scale

        preds.append(int(np.argmax(output[0])))

    return np.array(preds, dtype=np.int32)


def report_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> None:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)

    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0

    print("\n=== Evaluation Results ===")
    print(f"Accuracy     : {accuracy:.4f}")
    print(f"Precision    : {precision:.4f}")
    print(f"Recall       : {recall:.4f}")
    print(f"F1 Score     : {f1:.4f}")
    print(f"Sensitivity  : {sensitivity:.4f}")
    print(f"Specificity  : {specificity:.4f}")
    print(f"Confusion    : TN={tn}, FP={fp}, FN={fn}, TP={tp}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Curalight model on test split")
    parser.add_argument("--model", required=True, type=str, help="Path to .keras or .tflite model")
    parser.add_argument("--test-csv", default="data/splits/test.csv", type=str)
    parser.add_argument("--image-root", default="data/raw/kaggle_pancreas_seg/images", type=str)
    parser.add_argument("--input-size", default=224, type=int)
    args = parser.parse_args()

    model_path = Path(args.model)
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    df = pd.read_csv(args.test_csv)
    required_cols = {"image_path", "label"}
    if not required_cols.issubset(df.columns):
        raise ValueError(f"CSV must contain columns: {required_cols}")

    image_root = Path(args.image_root)
    image_paths = [image_root / p for p in df["image_path"].tolist()]
    y_true = df["label"].astype(np.int32).to_numpy()

    if model_path.suffix == ".keras":
        y_pred = evaluate_keras(model_path, image_paths, y_true, args.input_size)
    elif model_path.suffix == ".tflite":
        y_pred = evaluate_tflite(model_path, image_paths, y_true, args.input_size)
    else:
        raise ValueError("Unsupported model type. Use .keras or .tflite")

    print(f"Model: {model_path}")
    print(f"Samples: {len(y_true)}")
    report_metrics(y_true, y_pred)


if __name__ == "__main__":
    main()

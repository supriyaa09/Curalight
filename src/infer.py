from __future__ import annotations

import argparse
import os
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf

# Some int8 exports can fail with XNNPACK delegate on specific Windows setups.
# Disable it for reliable local validation; mobile runtimes can still use delegates.
os.environ.setdefault("TFLITE_ENABLE_XNNPACK", "0")


def preprocess(image_path: Path, input_size: int = 224) -> np.ndarray:
    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"Could not read image: {image_path}")
    image = cv2.resize(image, (input_size, input_size), interpolation=cv2.INTER_AREA)
    image = image.astype(np.float32) / 255.0
    image = np.stack([image, image, image], axis=-1)
    return image


def run_tflite(model_path: Path, image: np.ndarray) -> np.ndarray:
    interpreter = tf.lite.Interpreter(
        model_path=str(model_path),
        experimental_delegates=[],
        num_threads=1,
    )
    interpreter.allocate_tensors()

    input_details = interpreter.get_input_details()[0]
    output_details = interpreter.get_output_details()[0]

    # This handles float models during development and uint8 models after quantization.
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

    return output[0]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run single-image TFLite inference")
    parser.add_argument("--model", default="outputs/model_int8.tflite", type=str)
    parser.add_argument("--image", required=True, type=str)
    args = parser.parse_args()

    image = preprocess(Path(args.image))
    probs = run_tflite(Path(args.model), image)
    pred = int(np.argmax(probs))

    labels = {0: "Normal", 1: "Suspicious"}
    print(f"Prediction: {labels.get(pred, pred)}")
    print(f"Probabilities: {probs.tolist()}")


if __name__ == "__main__":
    main()

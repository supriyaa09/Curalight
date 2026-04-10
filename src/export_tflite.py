from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import tensorflow as tf
import yaml


def representative_data_gen(sample_count: int, input_size: int):
    for _ in range(sample_count):
        sample = np.random.uniform(0.0, 1.0, size=(1, input_size, input_size, 3)).astype(np.float32)
        yield [sample]


def main() -> None:
    parser = argparse.ArgumentParser(description="Export int8 TFLite model")
    parser.add_argument("--config", default="configs/default.yaml", type=str)
    parser.add_argument("--model", default="outputs/best_model.keras", type=str)
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    model_cfg = cfg["model"]
    export_cfg = cfg["export"]
    output_dir = Path(cfg["paths"]["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    model = tf.keras.models.load_model(args.model)

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = lambda: representative_data_gen(
        export_cfg["representative_samples"],
        model_cfg["input_size"],
    )
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.uint8
    converter.inference_output_type = tf.uint8

    tflite_model = converter.convert()
    target_path = output_dir / export_cfg["tflite_name"]
    target_path.write_bytes(tflite_model)
    print(f"Saved int8 model to {target_path}")


if __name__ == "__main__":
    main()

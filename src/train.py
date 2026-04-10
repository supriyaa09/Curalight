from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import tensorflow as tf
import yaml
from sklearn.utils.class_weight import compute_class_weight

from data import DatasetConfig, build_dataset
from model import build_mobilenetv3, compile_model


def load_cfg(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Curalight MobileNetV3 model")
    parser.add_argument("--config", default="configs/default.yaml", type=str)
    args = parser.parse_args()

    cfg = load_cfg(Path(args.config))
    paths = cfg["paths"]
    model_cfg = cfg["model"]

    train_ds = build_dataset(
        DatasetConfig(
            csv_path=Path(paths["train_csv"]),
            image_root=Path(paths["image_root"]),
            input_size=model_cfg["input_size"],
            batch_size=model_cfg["batch_size"],
            shuffle=True,
        )
    )
    val_ds = build_dataset(
        DatasetConfig(
            csv_path=Path(paths["val_csv"]),
            image_root=Path(paths["image_root"]),
            input_size=model_cfg["input_size"],
            batch_size=model_cfg["batch_size"],
            shuffle=False,
        )
    )

    model = build_mobilenetv3(model_cfg["input_size"], model_cfg["classes"])
    compile_model(model, learning_rate=model_cfg["learning_rate"])

    class_weight = None
    if cfg["train"].get("class_weights", True):
        labels = []
        for _, y in train_ds.unbatch():
            labels.append(int(y.numpy()))
        weights = compute_class_weight(class_weight="balanced", classes=np.unique(labels), y=labels)
        class_weight = {i: float(w) for i, w in enumerate(weights)}

    output_dir = Path(paths["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(output_dir / "best_model.keras"),
            monitor="val_accuracy",
            mode="max",
            save_best_only=True,
        ),
        tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", mode="max", patience=5, restore_best_weights=True),
    ]

    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=model_cfg["epochs"],
        class_weight=class_weight,
        callbacks=callbacks,
    )

    model.save(output_dir / "final_model.keras")
    print(f"Saved final model to {output_dir / 'final_model.keras'}")


if __name__ == "__main__":
    main()

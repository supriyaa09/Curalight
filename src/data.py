from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np
import pandas as pd
import tensorflow as tf


@dataclass(frozen=True)
class DatasetConfig:
    csv_path: Path
    image_root: Path
    input_size: int = 224
    batch_size: int = 16
    shuffle: bool = True


def _load_image(path: tf.Tensor, input_size: int) -> tf.Tensor:
    path_str = path.numpy().decode("utf-8")
    if hasattr(input_size, "numpy"):
        input_size = int(input_size.numpy())
    else:
        input_size = int(input_size)
    image = cv2.imread(path_str, cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"Could not read image: {path_str}")
    image = cv2.resize(image, (input_size, input_size), interpolation=cv2.INTER_AREA)
    image = image.astype(np.float32) / 255.0
    image = np.stack([image, image, image], axis=-1)
    return tf.convert_to_tensor(image, dtype=tf.float32)


def _tf_load_image(path: tf.Tensor, label: tf.Tensor, input_size: int) -> Tuple[tf.Tensor, tf.Tensor]:
    image = tf.py_function(_load_image, [path, input_size], Tout=tf.float32)
    image.set_shape((input_size, input_size, 3))
    label = tf.cast(label, tf.float32)
    return image, label


def build_dataset(cfg: DatasetConfig) -> tf.data.Dataset:
    df = pd.read_csv(cfg.csv_path)
    required = {"image_path", "label"}
    if not required.issubset(df.columns):
        raise ValueError(f"{cfg.csv_path} must contain columns: {required}")

    image_paths = [str(cfg.image_root / p) for p in df["image_path"].tolist()]
    labels = df["label"].astype(np.int32).tolist()

    ds = tf.data.Dataset.from_tensor_slices((image_paths, labels))
    if cfg.shuffle:
        ds = ds.shuffle(buffer_size=len(image_paths), reshuffle_each_iteration=True)

    ds = ds.map(lambda p, y: _tf_load_image(p, y, cfg.input_size), num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(cfg.batch_size).prefetch(tf.data.AUTOTUNE)
    return ds

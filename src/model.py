from __future__ import annotations

import tensorflow as tf


def build_mobilenetv3(input_size: int = 224, classes: int = 2) -> tf.keras.Model:
    base = tf.keras.applications.MobileNetV3Small(
        input_shape=(input_size, input_size, 3),
        include_top=False,
        weights="imagenet",
        pooling="avg",
    )
    base.trainable = True

    inputs = tf.keras.Input(shape=(input_size, input_size, 3), name="ct_image")
    x = tf.keras.layers.Rescaling(scale=255.0)(inputs)
    x = tf.keras.applications.mobilenet_v3.preprocess_input(x)
    x = base(x)
    x = tf.keras.layers.Dropout(0.2)(x)
    outputs = tf.keras.layers.Dense(classes, activation="softmax", name="prediction")(x)
    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="curalight_mobilenetv3")
    return model


def compile_model(model: tf.keras.Model, learning_rate: float = 3e-4) -> None:
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(),
        metrics=[tf.keras.metrics.SparseCategoricalAccuracy(name="accuracy")],
    )

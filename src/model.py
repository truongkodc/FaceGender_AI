from __future__ import annotations

import tensorflow as tf
from tensorflow.keras import layers, models


def build_baseline_cnn(input_shape: tuple[int, int, int], num_classes: int) -> tf.keras.Model:
    """Mô hình CNN cơ bản theo đúng tiến độ tuần 2."""
    model = models.Sequential(
        [
            layers.Input(shape=input_shape),
            layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
            layers.MaxPooling2D((2, 2)),
            layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
            layers.MaxPooling2D((2, 2)),
            layers.Conv2D(128, (3, 3), activation="relu", padding="same"),
            layers.MaxPooling2D((2, 2)),
            layers.Flatten(),
            layers.Dense(128, activation="relu"),
            layers.Dropout(0.4),
            layers.Dense(num_classes, activation="softmax"),
        ]
    )
    return model


def build_transfer_model(
    input_shape: tuple[int, int, int],
    num_classes: int,
    fine_tune_layers: int = 20,
) -> tf.keras.Model:
    """Mô hình nâng cao dùng transfer learning (tuần 4)."""
    try:
        base_model = tf.keras.applications.MobileNetV2(
            input_shape=input_shape,
            include_top=False,
            weights="imagenet",
        )
    except Exception:
        # fallback nếu máy không tải được pretrained weight
        base_model = tf.keras.applications.MobileNetV2(
            input_shape=input_shape,
            include_top=False,
            weights=None,
        )

    for layer in base_model.layers:
        layer.trainable = False

    if fine_tune_layers > 0:
        for layer in base_model.layers[-fine_tune_layers:]:
            if not isinstance(layer, layers.BatchNormalization):
                layer.trainable = True

    inputs = layers.Input(shape=input_shape)
    x = base_model(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)
    return tf.keras.Model(inputs, outputs)


def create_model(
    model_type: str,
    input_shape: tuple[int, int, int],
    num_classes: int,
    learning_rate: float = 1e-3,
) -> tf.keras.Model:
    if model_type == "baseline":
        model = build_baseline_cnn(input_shape=input_shape, num_classes=num_classes)
    elif model_type == "transfer":
        model = build_transfer_model(input_shape=input_shape, num_classes=num_classes)
    else:
        raise ValueError("model_type phải là 'baseline' hoặc 'transfer'.")

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model

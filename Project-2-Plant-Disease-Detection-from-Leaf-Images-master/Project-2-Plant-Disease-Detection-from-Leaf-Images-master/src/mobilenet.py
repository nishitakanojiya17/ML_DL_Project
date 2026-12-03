import sys
import os

sys.path.insert(0, os.path.dirname(__file__))

import tensorflow as tf

from config import (
    IMAGE_SIZE,
    MOBILENET_DROPOUT_RATE,
    MOBILENET_LEARNING_RATE,
)


# ============================================================
# MOBILENETV2 TRANSFER LEARNING MODEL
# ============================================================

def build_mobilenet_model(num_classes):

    # --------------------------------------------------------
    # BASE MODEL (pretrained on ImageNet, frozen initially)
    # --------------------------------------------------------

    base_model = tf.keras.applications.MobileNetV2(
        input_shape=(IMAGE_SIZE[0], IMAGE_SIZE[1], 3),
        include_top=False,
        weights="imagenet",
    )
    base_model.trainable = False

    # --------------------------------------------------------
    # CUSTOM HEAD
    # --------------------------------------------------------

    inputs = tf.keras.Input(
        shape=(IMAGE_SIZE[0], IMAGE_SIZE[1], 3),
        name="input_layer",
    )

    # MobileNetV2 expects inputs in [-1, 1]
    x = tf.keras.applications.mobilenet_v2.preprocess_input(inputs)

    x = base_model(x, training=False)

    x = tf.keras.layers.GlobalAveragePooling2D(name="global_avg_pool")(x)

    x = tf.keras.layers.Dense(
        256,
        activation="relu",
        name="dense_256",
    )(x)

    x = tf.keras.layers.BatchNormalization(name="bn")(x)

    x = tf.keras.layers.Dropout(
        MOBILENET_DROPOUT_RATE,
        name="dropout",
    )(x)

    outputs = tf.keras.layers.Dense(
        num_classes,
        activation="softmax",
        name="output",
    )(x)

    model = tf.keras.Model(
        inputs=inputs,
        outputs=outputs,
        name="PlantDisease_MobileNetV2",
    )

    return model, base_model


# ============================================================
# COMPILE MODEL
# ============================================================

def compile_mobilenet_model(model):

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=MOBILENET_LEARNING_RATE
        ),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    return model


# ============================================================
# UNFREEZE FOR FINE-TUNING
# ============================================================

def unfreeze_top_layers(base_model, num_layers=30):
    """Unfreeze the last `num_layers` layers of the base model."""
    base_model.trainable = True

    for layer in base_model.layers[:-num_layers]:
        layer.trainable = False

    trainable_count = sum(
        1 for layer in base_model.layers if layer.trainable
    )
    print(
        f"\nUnfrozen {trainable_count} layers "
        f"in MobileNetV2 base model for fine-tuning."
    )


# ============================================================
# TEST MODEL
# ============================================================

if __name__ == "__main__":

    print("=" * 70)
    print("MOBILENETV2 TRANSFER LEARNING MODEL")
    print("=" * 70)

    NUM_CLASSES = 5

    model, base_model = build_mobilenet_model(NUM_CLASSES)
    model = compile_mobilenet_model(model)

    print("\nModel Summary:")
    print("-" * 70)
    model.summary()

    print("\n" + "=" * 70)
    print("✅ MOBILENETV2 MODEL CREATED SUCCESSFULLY")
    print("=" * 70)

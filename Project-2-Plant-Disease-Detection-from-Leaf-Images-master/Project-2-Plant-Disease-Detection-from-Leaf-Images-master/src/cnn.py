import tensorflow as tf

from config import (
    IMAGE_SIZE,
    CNN_DROPOUT_RATE,
)


# ============================================================
# CUSTOM CNN MODEL
# ============================================================

def build_cnn_model(num_classes):

    model = tf.keras.Sequential(
        [

            # ------------------------------------------------
            # INPUT
            # ------------------------------------------------

            tf.keras.layers.Input(
                shape=(
                    IMAGE_SIZE[0],
                    IMAGE_SIZE[1],
                    3
                )
            ),

            # ------------------------------------------------
            # CONVOLUTION BLOCK 1
            # ------------------------------------------------

            tf.keras.layers.Conv2D(
                filters=32,
                kernel_size=(3, 3),
                padding="same",
                activation="relu"
            ),

            tf.keras.layers.BatchNormalization(),

            tf.keras.layers.MaxPooling2D(
                pool_size=(2, 2)
            ),

            # ------------------------------------------------
            # CONVOLUTION BLOCK 2
            # ------------------------------------------------

            tf.keras.layers.Conv2D(
                filters=64,
                kernel_size=(3, 3),
                padding="same",
                activation="relu"
            ),

            tf.keras.layers.BatchNormalization(),

            tf.keras.layers.MaxPooling2D(
                pool_size=(2, 2)
            ),

            # ------------------------------------------------
            # CONVOLUTION BLOCK 3
            # ------------------------------------------------

            tf.keras.layers.Conv2D(
                filters=128,
                kernel_size=(3, 3),
                padding="same",
                activation="relu"
            ),

            tf.keras.layers.BatchNormalization(),

            tf.keras.layers.MaxPooling2D(
                pool_size=(2, 2)
            ),

            # ------------------------------------------------
            # CONVOLUTION BLOCK 4
            # ------------------------------------------------

            tf.keras.layers.Conv2D(
                filters=256,
                kernel_size=(3, 3),
                padding="same",
                activation="relu"
            ),

            tf.keras.layers.BatchNormalization(),

            tf.keras.layers.MaxPooling2D(
                pool_size=(2, 2)
            ),

            # ------------------------------------------------
            # GLOBAL FEATURE EXTRACTION
            # ------------------------------------------------

            tf.keras.layers.GlobalAveragePooling2D(),

            # ------------------------------------------------
            # FULLY CONNECTED LAYER
            # ------------------------------------------------

            tf.keras.layers.Dense(
                128,
                activation="relu"
            ),

            # ------------------------------------------------
            # DROPOUT
            # ------------------------------------------------

            tf.keras.layers.Dropout(
                CNN_DROPOUT_RATE
            ),

            # ------------------------------------------------
            # OUTPUT
            # ------------------------------------------------

            tf.keras.layers.Dense(
                num_classes,
                activation="softmax"
            ),
        ],

        name="PlantDisease_CNN"
    )

    return model


# ============================================================
# COMPILE MODEL
# ============================================================

def compile_cnn_model(model):

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=0.0001
        ),

        loss="sparse_categorical_crossentropy",

        metrics=[
            "accuracy"
        ]
    )

    return model


# ============================================================
# TEST MODEL
# ============================================================

if __name__ == "__main__":

    print("=" * 70)
    print("CUSTOM CNN MODEL")
    print("=" * 70)

    # We currently have 5 classes
    NUM_CLASSES = 5

    model = build_cnn_model(
        NUM_CLASSES
    )

    model = compile_cnn_model(
        model
    )

    print("\nModel Summary:")
    print("-" * 70)

    model.summary()

    print("\n" + "=" * 70)

    print("✅ CNN MODEL CREATED SUCCESSFULLY")

    print("=" * 70)
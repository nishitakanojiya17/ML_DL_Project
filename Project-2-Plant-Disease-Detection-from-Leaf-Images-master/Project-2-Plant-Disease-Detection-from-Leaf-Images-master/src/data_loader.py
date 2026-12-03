from pathlib import Path

import tensorflow as tf

from config import (
    IMAGE_SIZE,
    BATCH_SIZE,
    RANDOM_SEED,
)


# ============================================================
# PROJECT PATH
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

PROCESSED_DATASET = (
    BASE_DIR
    / "dataset"
    / "processed"
)


TRAIN_DIR = PROCESSED_DATASET / "train"

VALIDATION_DIR = (
    PROCESSED_DATASET / "validation"
)

TEST_DIR = PROCESSED_DATASET / "test"


# ============================================================
# LOAD DATASET
# ============================================================

def load_datasets():

    print("=" * 70)
    print("LOADING PROCESSED DATASET")
    print("=" * 70)

    print("\nTrain directory:")
    print(TRAIN_DIR)

    print("\nValidation directory:")
    print(VALIDATION_DIR)

    print("\nTest directory:")
    print(TEST_DIR)

    # --------------------------------------------------------
    # CHECK DIRECTORIES
    # --------------------------------------------------------

    if not TRAIN_DIR.exists():
        raise FileNotFoundError(
            f"Training dataset not found:\n{TRAIN_DIR}"
        )

    if not VALIDATION_DIR.exists():
        raise FileNotFoundError(
            f"Validation dataset not found:\n"
            f"{VALIDATION_DIR}"
        )

    if not TEST_DIR.exists():
        raise FileNotFoundError(
            f"Test dataset not found:\n{TEST_DIR}"
        )

    # --------------------------------------------------------
    # LOAD TRAINING DATA
    # --------------------------------------------------------

    train_dataset = (
        tf.keras.utils.image_dataset_from_directory(
            TRAIN_DIR,
            image_size=IMAGE_SIZE,
            batch_size=BATCH_SIZE,
            label_mode="int",
            shuffle=True,
            seed=RANDOM_SEED,
        )
    )

    # --------------------------------------------------------
    # LOAD VALIDATION DATA
    # --------------------------------------------------------

    validation_dataset = (
        tf.keras.utils.image_dataset_from_directory(
            VALIDATION_DIR,
            image_size=IMAGE_SIZE,
            batch_size=BATCH_SIZE,
            label_mode="int",
            shuffle=False,
        )
    )

    # --------------------------------------------------------
    # LOAD TEST DATA
    # --------------------------------------------------------

    test_dataset = (
        tf.keras.utils.image_dataset_from_directory(
            TEST_DIR,
            image_size=IMAGE_SIZE,
            batch_size=BATCH_SIZE,
            label_mode="int",
            shuffle=False,
        )
    )

    # --------------------------------------------------------
    # CLASS NAMES
    # --------------------------------------------------------

    class_names = train_dataset.class_names

    print("\n" + "=" * 70)

    print("DATASET LOADED SUCCESSFULLY")

    print("=" * 70)

    print("\nClasses:")

    for index, class_name in enumerate(
        class_names
    ):
        print(
            f"{index}: {class_name}"
        )

    print(
        f"\nNumber of classes: "
        f"{len(class_names)}"
    )

    # --------------------------------------------------------
    # NORMALIZATION
    # --------------------------------------------------------

    normalization_layer = (
        tf.keras.layers.Rescaling(
            1.0 / 255
        )
    )

    train_dataset = train_dataset.map(
        lambda images, labels: (
            normalization_layer(images),
            labels,
        ),
        num_parallel_calls=tf.data.AUTOTUNE,
    )

    validation_dataset = validation_dataset.map(
        lambda images, labels: (
            normalization_layer(images),
            labels,
        ),
        num_parallel_calls=tf.data.AUTOTUNE,
    )

    test_dataset = test_dataset.map(
        lambda images, labels: (
            normalization_layer(images),
            labels,
        ),
        num_parallel_calls=tf.data.AUTOTUNE,
    )

    # --------------------------------------------------------
    # PERFORMANCE OPTIMIZATION
    # --------------------------------------------------------

    train_dataset = (
        train_dataset
        .cache()
        .prefetch(tf.data.AUTOTUNE)
    )

    validation_dataset = (
        validation_dataset
        .cache()
        .prefetch(tf.data.AUTOTUNE)
    )

    test_dataset = (
        test_dataset
        .cache()
        .prefetch(tf.data.AUTOTUNE)
    )

    return (
        train_dataset,
        validation_dataset,
        test_dataset,
        class_names,
    )


# ============================================================
# DATA AUGMENTATION
# ============================================================

def create_data_augmentation():

    augmentation = tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip(
                mode="horizontal"
            ),

            tf.keras.layers.RandomRotation(
                factor=0.1
            ),

            tf.keras.layers.RandomZoom(
                height_factor=0.1,
                width_factor=0.1
            ),

            tf.keras.layers.RandomContrast(
                factor=0.1
            ),
        ],
        name="data_augmentation",
    )

    return augmentation


# ============================================================
# TEST
# ============================================================

if __name__ == "__main__":

    (
        train_dataset,
        validation_dataset,
        test_dataset,
        class_names,
    ) = load_datasets()

    print("\nDataset pipeline is ready.")

    # Get one batch
    images, labels = next(
        iter(train_dataset)
    )

    print("\nSample batch:")
    print(
        f"Images shape : {images.shape}"
    )

    print(
        f"Labels shape : {labels.shape}"
    )

    print(
        f"Pixel range  : "
        f"{tf.reduce_min(images).numpy():.2f} - "
        f"{tf.reduce_max(images).numpy():.2f}"
    )

    print("\n✅ Data loader test successful.")
import sys
import os

sys.path.insert(0, os.path.dirname(__file__))

import tensorflow as tf
import matplotlib.pyplot as plt

from config import (
    CNN_MODEL_PATH,
    CNN_OUTPUT_DIR,
    EPOCHS,
)
from data_loader import load_datasets, create_data_augmentation
from cnn import build_cnn_model, compile_cnn_model


# ============================================================
# TRAIN CNN MODEL
# ============================================================

def train_cnn():

    print("=" * 70)
    print("TRAINING CUSTOM CNN MODEL")
    print("=" * 70)

    # --------------------------------------------------------
    # LOAD DATA
    # --------------------------------------------------------

    (
        train_dataset,
        validation_dataset,
        test_dataset,
        class_names,
    ) = load_datasets()

    num_classes = len(class_names)

    print(f"\nNumber of classes: {num_classes}")
    print(f"Classes: {class_names}")

    # --------------------------------------------------------
    # DATA AUGMENTATION
    # --------------------------------------------------------

    augmentation = create_data_augmentation()

    train_dataset = train_dataset.map(
        lambda images, labels: (
            augmentation(images, training=True),
            labels,
        ),
        num_parallel_calls=tf.data.AUTOTUNE,
    )

    # --------------------------------------------------------
    # BUILD MODEL
    # --------------------------------------------------------

    model = build_cnn_model(num_classes)
    model = compile_cnn_model(model)

    print("\nModel Summary:")
    print("-" * 70)
    model.summary()

    # --------------------------------------------------------
    # CALLBACKS
    # --------------------------------------------------------

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=5,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            min_lr=1e-6,
            verbose=1,
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(CNN_MODEL_PATH),
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1,
        ),
    ]

    # --------------------------------------------------------
    # TRAIN
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("STARTING TRAINING")
    print("=" * 70)

    history = model.fit(
        train_dataset,
        epochs=EPOCHS,
        validation_data=validation_dataset,
        callbacks=callbacks,
        verbose=1,
    )

    # --------------------------------------------------------
    # SAVE TRAINING HISTORY PLOT
    # --------------------------------------------------------

    save_training_history(history)

    print("\n" + "=" * 70)
    print("CNN TRAINING COMPLETE")
    print(f"Model saved to: {CNN_MODEL_PATH}")
    print("=" * 70)

    return model, history, class_names


# ============================================================
# SAVE TRAINING HISTORY
# ============================================================

def save_training_history(history):

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Accuracy
    axes[0].plot(
        history.history["accuracy"],
        label="Train Accuracy",
        linewidth=2,
        color="steelblue",
    )
    axes[0].plot(
        history.history["val_accuracy"],
        label="Val Accuracy",
        linewidth=2,
        color="darkorange",
    )
    axes[0].set_title("CNN - Accuracy", fontsize=14, fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Loss
    axes[1].plot(
        history.history["loss"],
        label="Train Loss",
        linewidth=2,
        color="steelblue",
    )
    axes[1].plot(
        history.history["val_loss"],
        label="Val Loss",
        linewidth=2,
        color="darkorange",
    )
    axes[1].set_title("CNN - Loss", fontsize=14, fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.suptitle(
        "Custom CNN - Training History",
        fontsize=16,
        fontweight="bold",
    )
    plt.tight_layout()

    output_path = CNN_OUTPUT_DIR / "training_history.png"
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()

    print(f"\nTraining history plot saved to: {output_path}")


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    train_cnn()

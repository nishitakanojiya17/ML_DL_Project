import sys
import os

sys.path.insert(0, os.path.dirname(__file__))

import tensorflow as tf
import matplotlib.pyplot as plt

from config import (
    MOBILENET_MODEL_PATH,
    MOBILENET_OUTPUT_DIR,
    EPOCHS,
    MOBILENET_LEARNING_RATE,
)
from data_loader import load_datasets, create_data_augmentation
from mobilenet import (
    build_mobilenet_model,
    compile_mobilenet_model,
    unfreeze_top_layers,
)


# ============================================================
# TRAIN MOBILENETV2 MODEL
# ============================================================

def train_mobilenet():

    print("=" * 70)
    print("TRAINING MOBILENETV2 MODEL")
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

    model, base_model = build_mobilenet_model(num_classes)
    model = compile_mobilenet_model(model)

    print("\nModel Summary:")
    print("-" * 70)
    model.summary()

    # --------------------------------------------------------
    # PHASE 1 - TRAIN HEAD (base frozen)
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("PHASE 1: Training classification head (base frozen)")
    print("=" * 70)

    phase1_epochs = min(10, EPOCHS // 2)

    callbacks_phase1 = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=4,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=1e-6,
            verbose=1,
        ),
    ]

    history1 = model.fit(
        train_dataset,
        epochs=phase1_epochs,
        validation_data=validation_dataset,
        callbacks=callbacks_phase1,
        verbose=1,
    )

    # --------------------------------------------------------
    # PHASE 2 - FINE-TUNE (unfreeze top layers)
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("PHASE 2: Fine-tuning (unfreezing top 30 layers)")
    print("=" * 70)

    unfreeze_top_layers(base_model, num_layers=30)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=MOBILENET_LEARNING_RATE / 10
        ),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    remaining_epochs = EPOCHS - phase1_epochs

    callbacks_phase2 = [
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
            min_lr=1e-7,
            verbose=1,
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(MOBILENET_MODEL_PATH),
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1,
        ),
    ]

    history2 = model.fit(
        train_dataset,
        epochs=remaining_epochs,
        validation_data=validation_dataset,
        callbacks=callbacks_phase2,
        verbose=1,
    )

    # --------------------------------------------------------
    # MERGE HISTORIES
    # --------------------------------------------------------

    combined_history = merge_histories(history1, history2)

    # --------------------------------------------------------
    # SAVE TRAINING HISTORY PLOT
    # --------------------------------------------------------

    save_training_history(combined_history, phase1_epochs)

    print("\n" + "=" * 70)
    print("MOBILENETV2 TRAINING COMPLETE")
    print(f"Model saved to: {MOBILENET_MODEL_PATH}")
    print("=" * 70)

    return model, combined_history, class_names


# ============================================================
# MERGE HISTORIES
# ============================================================

def merge_histories(h1, h2):
    combined = {}
    for key in h1.history:
        combined[key] = h1.history[key] + h2.history[key]
    return combined


# ============================================================
# SAVE TRAINING HISTORY
# ============================================================

def save_training_history(history, phase1_epochs):

    epochs_range = range(1, len(history["accuracy"]) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Accuracy
    axes[0].plot(
        epochs_range,
        history["accuracy"],
        label="Train Accuracy",
        linewidth=2,
        color="steelblue",
    )
    axes[0].plot(
        epochs_range,
        history["val_accuracy"],
        label="Val Accuracy",
        linewidth=2,
        color="darkorange",
    )
    axes[0].axvline(
        x=phase1_epochs,
        color="gray",
        linestyle="--",
        alpha=0.7,
        label="Fine-tuning starts",
    )
    axes[0].set_title(
        "MobileNetV2 - Accuracy", fontsize=14, fontweight="bold"
    )
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Loss
    axes[1].plot(
        epochs_range,
        history["loss"],
        label="Train Loss",
        linewidth=2,
        color="steelblue",
    )
    axes[1].plot(
        epochs_range,
        history["val_loss"],
        label="Val Loss",
        linewidth=2,
        color="darkorange",
    )
    axes[1].axvline(
        x=phase1_epochs,
        color="gray",
        linestyle="--",
        alpha=0.7,
        label="Fine-tuning starts",
    )
    axes[1].set_title(
        "MobileNetV2 - Loss", fontsize=14, fontweight="bold"
    )
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.suptitle(
        "MobileNetV2 - Training History",
        fontsize=16,
        fontweight="bold",
    )
    plt.tight_layout()

    output_path = MOBILENET_OUTPUT_DIR / "training_history.png"
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()

    print(f"\nTraining history plot saved to: {output_path}")


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    train_mobilenet()

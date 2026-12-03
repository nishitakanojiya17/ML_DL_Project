import sys
import os

sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
)

from config import (
    MOBILENET_MODEL_PATH,
    MOBILENET_OUTPUT_DIR,
)
from data_loader import load_datasets


# ============================================================
# EVALUATE MOBILENETV2 MODEL
# ============================================================

def evaluate_mobilenet():

    print("=" * 70)
    print("EVALUATING MOBILENETV2 MODEL")
    print("=" * 70)

    # --------------------------------------------------------
    # LOAD DATA
    # --------------------------------------------------------

    (
        _,
        _,
        test_dataset,
        class_names,
    ) = load_datasets()

    # --------------------------------------------------------
    # LOAD MODEL
    # --------------------------------------------------------

    if not MOBILENET_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"MobileNetV2 model not found at: {MOBILENET_MODEL_PATH}\n"
            "Run train_mobilenet.py first."
        )

    print(f"\nLoading model from: {MOBILENET_MODEL_PATH}")
    model = tf.keras.models.load_model(str(MOBILENET_MODEL_PATH))

    # --------------------------------------------------------
    # EVALUATE ON TEST SET
    # --------------------------------------------------------

    print("\nEvaluating on test set...")
    test_loss, test_accuracy = model.evaluate(test_dataset, verbose=1)

    print(f"\nTest Loss     : {test_loss:.4f}")
    print(f"Test Accuracy : {test_accuracy:.4f} ({test_accuracy * 100:.2f}%)")

    # --------------------------------------------------------
    # PREDICTIONS
    # --------------------------------------------------------

    print("\nGenerating predictions...")

    all_labels = []
    all_predictions = []

    for images, labels in test_dataset:
        predictions = model.predict(images, verbose=0)
        predicted_classes = np.argmax(predictions, axis=1)
        all_labels.extend(labels.numpy())
        all_predictions.extend(predicted_classes)

    all_labels = np.array(all_labels)
    all_predictions = np.array(all_predictions)

    # --------------------------------------------------------
    # CLASSIFICATION REPORT
    # --------------------------------------------------------

    report = classification_report(
        all_labels,
        all_predictions,
        target_names=class_names,
        digits=4,
    )

    print("\nClassification Report:")
    print("-" * 70)
    print(report)

    report_path = MOBILENET_OUTPUT_DIR / "classification_report.txt"
    with open(report_path, "w") as f:
        f.write("MOBILENETV2 MODEL - CLASSIFICATION REPORT\n")
        f.write("=" * 70 + "\n\n")
        f.write(report)

    print(f"\nClassification report saved to: {report_path}")

    # --------------------------------------------------------
    # CONFUSION MATRIX
    # --------------------------------------------------------

    cm = confusion_matrix(all_labels, all_predictions)
    plot_confusion_matrix(cm, class_names)

    # --------------------------------------------------------
    # SAVE EVALUATION RESULTS
    # --------------------------------------------------------

    results_path = MOBILENET_OUTPUT_DIR / "evaluation_results.txt"
    with open(results_path, "w") as f:
        f.write("MOBILENETV2 MODEL - EVALUATION RESULTS\n")
        f.write("=" * 70 + "\n\n")
        f.write(f"Test Loss     : {test_loss:.4f}\n")
        f.write(
            f"Test Accuracy : {test_accuracy:.4f} "
            f"({test_accuracy * 100:.2f}%)\n\n"
        )
        f.write("Classes:\n")
        for i, name in enumerate(class_names):
            f.write(f"  {i}: {name}\n")

    print(f"Evaluation results saved to: {results_path}")

    print("\n" + "=" * 70)
    print("MOBILENETV2 EVALUATION COMPLETE")
    print("=" * 70)

    return test_loss, test_accuracy, all_labels, all_predictions, class_names


# ============================================================
# PLOT CONFUSION MATRIX
# ============================================================

def plot_confusion_matrix(cm, class_names):

    short_names = [
        name.replace("Potato___", "Potato\n")
            .replace("Tomato___", "Tomato\n")
        for name in class_names
    ]

    fig, ax = plt.subplots(figsize=(8, 7))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Greens",
        xticklabels=short_names,
        yticklabels=short_names,
        ax=ax,
        linewidths=0.5,
    )

    ax.set_title(
        "MobileNetV2 - Confusion Matrix",
        fontsize=14,
        fontweight="bold",
        pad=15,
    )
    ax.set_xlabel("Predicted Label", fontsize=12)
    ax.set_ylabel("True Label", fontsize=12)

    plt.tight_layout()

    output_path = MOBILENET_OUTPUT_DIR / "confusion_matrix.png"
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()

    print(f"Confusion matrix saved to: {output_path}")


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    evaluate_mobilenet()

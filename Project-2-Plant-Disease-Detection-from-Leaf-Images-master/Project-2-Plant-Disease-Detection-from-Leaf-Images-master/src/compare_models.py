import sys
import os

sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf

from sklearn.metrics import classification_report

from config import (
    CNN_MODEL_PATH,
    MOBILENET_MODEL_PATH,
    CNN_OUTPUT_DIR,
    MOBILENET_OUTPUT_DIR,
    COMPARISON_OUTPUT_DIR,
)
from data_loader import load_datasets


# ============================================================
# COMPARE MODELS
# ============================================================

def compare_models():

    print("=" * 70)
    print("MODEL COMPARISON: CNN vs MobileNetV2")
    print("=" * 70)

    # --------------------------------------------------------
    # CHECK MODELS EXIST
    # --------------------------------------------------------

    if not CNN_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"CNN model not found: {CNN_MODEL_PATH}\n"
            "Run train_cnn.py first."
        )

    if not MOBILENET_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"MobileNetV2 model not found: {MOBILENET_MODEL_PATH}\n"
            "Run train_mobilenet.py first."
        )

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
    # LOAD MODELS
    # --------------------------------------------------------

    print("\nLoading CNN model...")
    cnn_model = tf.keras.models.load_model(str(CNN_MODEL_PATH))

    print("Loading MobileNetV2 model...")
    mobilenet_model = tf.keras.models.load_model(str(MOBILENET_MODEL_PATH))

    # --------------------------------------------------------
    # EVALUATE BOTH MODELS
    # --------------------------------------------------------

    results = {}

    for name, model in [("CNN", cnn_model), ("MobileNetV2", mobilenet_model)]:
        print(f"\nEvaluating {name}...")

        test_loss, test_accuracy = model.evaluate(test_dataset, verbose=1)

        all_labels = []
        all_preds = []

        for images, labels in test_dataset:
            preds = model.predict(images, verbose=0)
            all_labels.extend(labels.numpy())
            all_preds.extend(np.argmax(preds, axis=1))

        all_labels = np.array(all_labels)
        all_preds = np.array(all_preds)

        report_dict = classification_report(
            all_labels,
            all_preds,
            target_names=class_names,
            output_dict=True,
            digits=4,
        )

        results[name] = {
            "test_loss": test_loss,
            "test_accuracy": test_accuracy,
            "labels": all_labels,
            "predictions": all_preds,
            "report": report_dict,
        }

        print(f"{name} - Test Accuracy: {test_accuracy * 100:.2f}%")

    # --------------------------------------------------------
    # BUILD COMPARISON DATAFRAME
    # --------------------------------------------------------

    rows = []
    for model_name, res in results.items():
        report = res["report"]
        rows.append(
            {
                "Model": model_name,
                "Test Loss": round(res["test_loss"], 4),
                "Test Accuracy (%)": round(res["test_accuracy"] * 100, 2),
                "Macro Precision": round(
                    report["macro avg"]["precision"] * 100, 2
                ),
                "Macro Recall": round(
                    report["macro avg"]["recall"] * 100, 2
                ),
                "Macro F1-Score": round(
                    report["macro avg"]["f1-score"] * 100, 2
                ),
                "Weighted F1-Score": round(
                    report["weighted avg"]["f1-score"] * 100, 2
                ),
            }
        )

    df = pd.DataFrame(rows)
    df = df.set_index("Model")

    print("\n" + "=" * 70)
    print("COMPARISON RESULTS")
    print("=" * 70)
    print(df.to_string())

    # --------------------------------------------------------
    # SAVE CSV
    # --------------------------------------------------------

    csv_path = COMPARISON_OUTPUT_DIR / "model_comparison.csv"
    df.to_csv(csv_path)
    print(f"\nComparison CSV saved to: {csv_path}")

    # --------------------------------------------------------
    # SAVE COMPARISON PLOT
    # --------------------------------------------------------

    plot_comparison(df)

    # --------------------------------------------------------
    # SAVE REPORT
    # --------------------------------------------------------

    save_comparison_report(df, results, class_names)

    print("\n" + "=" * 70)
    print("MODEL COMPARISON COMPLETE")
    print("=" * 70)

    return df, results


# ============================================================
# PLOT COMPARISON
# ============================================================

def plot_comparison(df):

    metrics = [
        "Test Accuracy (%)",
        "Macro Precision",
        "Macro Recall",
        "Macro F1-Score",
    ]

    colors = ["steelblue", "darkorange"]

    fig, ax = plt.subplots(figsize=(10, 6))

    x = np.arange(len(metrics))
    width = 0.35

    for i, (model_name, row) in enumerate(df.iterrows()):
        values = [row[m] for m in metrics]
        bars = ax.bar(
            x + i * width,
            values,
            width,
            label=model_name,
            color=colors[i],
            alpha=0.85,
            edgecolor="white",
        )
        for bar, val in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.3,
                f"{val:.1f}%",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
            )

    ax.set_xlabel("Metric", fontsize=12)
    ax.set_ylabel("Score (%)", fontsize=12)
    ax.set_title(
        "CNN vs MobileNetV2 - Performance Comparison",
        fontsize=14,
        fontweight="bold",
    )
    ax.set_xticks(x + width / 2)
    ax.set_xticklabels(metrics, fontsize=10)
    ax.legend(fontsize=11)
    ax.set_ylim(0, 115)
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()

    output_path = COMPARISON_OUTPUT_DIR / "model_comparison.png"
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()

    print(f"Comparison plot saved to: {output_path}")


# ============================================================
# SAVE COMPARISON REPORT
# ============================================================

def save_comparison_report(df, results, class_names):

    report_path = COMPARISON_OUTPUT_DIR / "comparison_report.txt"

    with open(report_path, "w") as f:
        f.write("PLANT DISEASE DETECTION - MODEL COMPARISON REPORT\n")
        f.write("=" * 70 + "\n\n")

        f.write("OVERVIEW\n")
        f.write("-" * 70 + "\n")
        f.write(df.to_string())
        f.write("\n\n")

        f.write("CLASSES\n")
        f.write("-" * 70 + "\n")
        for i, name in enumerate(class_names):
            f.write(f"  {i}: {name}\n")
        f.write("\n")

        for model_name, res in results.items():
            f.write(f"{model_name} - PER-CLASS PERFORMANCE\n")
            f.write("-" * 70 + "\n")
            report = res["report"]
            for class_name in class_names:
                if class_name in report:
                    m = report[class_name]
                    f.write(
                        f"  {class_name:<30} "
                        f"P={m['precision']:.4f}  "
                        f"R={m['recall']:.4f}  "
                        f"F1={m['f1-score']:.4f}\n"
                    )
            f.write("\n")

        # Winner
        cnn_acc = results["CNN"]["test_accuracy"]
        mob_acc = results["MobileNetV2"]["test_accuracy"]
        winner = "MobileNetV2" if mob_acc >= cnn_acc else "CNN"
        diff = abs(mob_acc - cnn_acc) * 100

        f.write("CONCLUSION\n")
        f.write("-" * 70 + "\n")
        f.write(
            f"Best model: {winner} "
            f"(+{diff:.2f}% accuracy over the other)\n"
        )

    print(f"Comparison report saved to: {report_path}")


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    compare_models()

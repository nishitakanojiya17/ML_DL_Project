import sys
import os

sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import tensorflow as tf
from PIL import Image

from config import (
    CNN_MODEL_PATH,
    IMAGE_SIZE,
)


# ============================================================
# CLASS NAMES (sorted alphabetically - same order as training)
# ============================================================

DEFAULT_CLASS_NAMES = [
    "Potato___Early_blight",
    "Potato___Late_blight",
    "Tomato___Early_blight",
    "Tomato___Late_blight",
    "Tomato___healthy",
]


# ============================================================
# LOAD CNN MODEL
# ============================================================

_cnn_model = None


def load_cnn_model():
    global _cnn_model
    if _cnn_model is None:
        if not CNN_MODEL_PATH.exists():
            raise FileNotFoundError(
                f"CNN model not found at: {CNN_MODEL_PATH}\n"
                "Run train_cnn.py first."
            )
        _cnn_model = tf.keras.models.load_model(str(CNN_MODEL_PATH))
    return _cnn_model


# ============================================================
# PREPROCESS IMAGE
# ============================================================

def preprocess_image(image_input):
    """
    Accepts a file path (str/Path) or a PIL Image.
    Returns a normalized numpy array of shape (1, H, W, 3).
    """
    if isinstance(image_input, (str, os.PathLike)):
        img = Image.open(image_input).convert("RGB")
    else:
        img = image_input.convert("RGB")

    img = img.resize(IMAGE_SIZE)
    img_array = np.array(img, dtype=np.float32) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    return img_array


# ============================================================
# PREDICT
# ============================================================

def predict_cnn(image_input, class_names=None):
    """
    Returns a dict with:
      predicted_class  - class label string
      predicted_index  - integer index
      confidence       - float 0-1
      all_probabilities - list of (class_name, probability)
    """
    if class_names is None:
        class_names = DEFAULT_CLASS_NAMES

    model = load_cnn_model()
    img_array = preprocess_image(image_input)

    predictions = model.predict(img_array, verbose=0)
    probabilities = predictions[0]

    predicted_index = int(np.argmax(probabilities))
    predicted_class = class_names[predicted_index]
    confidence = float(probabilities[predicted_index])

    all_probabilities = [
        (class_names[i], float(probabilities[i]))
        for i in range(len(class_names))
    ]
    all_probabilities.sort(key=lambda x: x[1], reverse=True)

    return {
        "predicted_class": predicted_class,
        "predicted_index": predicted_index,
        "confidence": confidence,
        "all_probabilities": all_probabilities,
        "model": "CNN",
    }


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    import argparse

    parser = argparse.ArgumentParser(
        description="Predict plant disease using CNN model"
    )
    parser.add_argument(
        "image_path",
        type=str,
        help="Path to the leaf image",
    )
    args = parser.parse_args()

    print("=" * 70)
    print("CNN MODEL - PREDICTION")
    print("=" * 70)

    result = predict_cnn(args.image_path)

    print(f"\nPredicted Class : {result['predicted_class']}")
    print(f"Confidence      : {result['confidence'] * 100:.2f}%")
    print("\nAll Probabilities:")
    for class_name, prob in result["all_probabilities"]:
        bar = "█" * int(prob * 30)
        print(f"  {class_name:<30} {prob * 100:6.2f}%  {bar}")

    print("\n" + "=" * 70)

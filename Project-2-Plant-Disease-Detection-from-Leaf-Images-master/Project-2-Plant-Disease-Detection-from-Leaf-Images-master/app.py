"""
Plant Disease Detection - Streamlit Web Application
Supports both Custom CNN and MobileNetV2 models.
"""

import sys
import os

# Allow imports from src/
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import pandas as pd

from config import CNN_MODEL_PATH, MOBILENET_MODEL_PATH

# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="Plant Disease Detection",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================================================
# CONSTANTS
# ============================================================

CLASS_NAMES = [
    "Potato___Early_blight",
    "Potato___Late_blight",
    "Tomato___Early_blight",
    "Tomato___Late_blight",
    "Tomato___healthy",
]

DISEASE_INFO = {
    "Potato___Early_blight": {
        "display": "Potato — Early Blight",
        "emoji": "🥔",
        "severity": "Moderate",
        "color": "#FFA500",
        "cause": "Fungal infection caused by Alternaria solani.",
        "symptoms": (
            "Dark brown to black lesions with concentric rings "
            "(target-board pattern) on older leaves."
        ),
        "treatment": (
            "Apply fungicides (chlorothalonil, mancozeb). "
            "Remove infected leaves. Rotate crops yearly."
        ),
    },
    "Potato___Late_blight": {
        "display": "Potato — Late Blight",
        "emoji": "🥔",
        "severity": "Severe",
        "color": "#FF4444",
        "cause": "Water mold Phytophthora infestans.",
        "symptoms": (
            "Dark water-soaked lesions on leaves and stems, "
            "white mold on leaf undersides in humid conditions."
        ),
        "treatment": (
            "Use resistant varieties. Apply preventive fungicides "
            "(metalaxyl, cymoxanil). Destroy infected plants promptly."
        ),
    },
    "Tomato___Early_blight": {
        "display": "Tomato — Early Blight",
        "emoji": "🍅",
        "severity": "Moderate",
        "color": "#FFA500",
        "cause": "Fungal infection caused by Alternaria solani.",
        "symptoms": (
            "Brown spots with concentric rings and yellow halos "
            "on lower leaves, spreading upward."
        ),
        "treatment": (
            "Remove lower infected leaves. Apply copper-based "
            "fungicides. Ensure adequate plant spacing."
        ),
    },
    "Tomato___Late_blight": {
        "display": "Tomato — Late Blight",
        "emoji": "🍅",
        "severity": "Severe",
        "color": "#FF4444",
        "cause": "Water mold Phytophthora infestans.",
        "symptoms": (
            "Irregular greasy-green to brown patches on leaves, "
            "brown lesions on stems and fruit."
        ),
        "treatment": (
            "Apply preventive fungicides. Avoid overhead irrigation. "
            "Destroy infected plants. Use certified disease-free seeds."
        ),
    },
    "Tomato___healthy": {
        "display": "Tomato — Healthy",
        "emoji": "🍅",
        "severity": "None",
        "color": "#00AA44",
        "cause": "No disease detected.",
        "symptoms": "Leaf appears healthy with no visible disease symptoms.",
        "treatment": (
            "Continue regular care: proper watering, fertilization, "
            "and monitoring for early signs of disease."
        ),
    },
}

# ============================================================
# SESSION STATE
# ============================================================

if "cnn_loaded" not in st.session_state:
    st.session_state["cnn_loaded"] = False
if "mobilenet_loaded" not in st.session_state:
    st.session_state["mobilenet_loaded"] = False


# ============================================================
# MODEL LOADERS (cached)
# ============================================================

@st.cache_resource(show_spinner="Loading CNN model…")
def get_cnn_model():
    from predict_cnn import load_cnn_model
    return load_cnn_model()


@st.cache_resource(show_spinner="Loading MobileNetV2 model…")
def get_mobilenet_model():
    from predict_mobilenet import load_mobilenet_model
    return load_mobilenet_model()


# ============================================================
# HELPERS
# ============================================================

def predict_with_model(model_name: str, image: Image.Image) -> dict:
    if model_name == "Custom CNN":
        from predict_cnn import predict_cnn
        return predict_cnn(image, CLASS_NAMES)
    else:
        from predict_mobilenet import predict_mobilenet
        return predict_mobilenet(image, CLASS_NAMES)


def format_class_name(raw_name: str) -> str:
    return raw_name.replace("___", " — ").replace("_", " ")


def severity_badge(severity: str) -> str:
    colors = {"None": "🟢", "Moderate": "🟡", "Severe": "🔴"}
    return colors.get(severity, "⚪")


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:
    st.image(
        "https://upload.wikimedia.org/wikipedia/commons/thumb/4/41/"
        "Sunflower_from_Silesia2.jpg/320px-Sunflower_from_Silesia2.jpg",
        use_container_width=True,
    )
    st.title("🌿 Plant Disease\nDetection")
    st.markdown("---")

    st.subheader("⚙️ Settings")

    model_choice = st.selectbox(
        "Select Model",
        ["Custom CNN", "MobileNetV2", "Both (Compare)"],
        index=1,
        help="Choose which model to use for prediction.",
    )

    st.markdown("---")
    st.subheader("ℹ️ Model Status")

    cnn_exists = CNN_MODEL_PATH.exists()
    mob_exists = MOBILENET_MODEL_PATH.exists()

    st.write(
        f"{'✅' if cnn_exists else '❌'} Custom CNN: "
        f"{'Ready' if cnn_exists else 'Not trained'}"
    )
    st.write(
        f"{'✅' if mob_exists else '❌'} MobileNetV2: "
        f"{'Ready' if mob_exists else 'Not trained'}"
    )

    st.markdown("---")
    st.subheader("📊 Supported Classes")
    for name in CLASS_NAMES:
        info = DISEASE_INFO[name]
        badge = severity_badge(info["severity"])
        st.write(f"{badge} {info['display']}")

    st.markdown("---")
    st.caption("Built with TensorFlow & Streamlit")


# ============================================================
# MAIN PAGE
# ============================================================

st.title("🌿 Plant Disease Detection from Leaf Images")
st.markdown(
    "Upload a leaf image to detect diseases in **Potato** or **Tomato** plants "
    "using deep learning models trained on the PlantVillage dataset."
)

tab_predict, tab_about, tab_classes = st.tabs(
    ["🔍 Predict", "📖 About", "🌱 Disease Guide"]
)


# ============================================================
# TAB 1 - PREDICT
# ============================================================

with tab_predict:

    st.subheader("Upload a Leaf Image")

    uploaded_file = st.file_uploader(
        "Choose a JPG / PNG image of a plant leaf",
        type=["jpg", "jpeg", "png"],
        help="Best results with clear, well-lit close-up photos of leaves.",
    )

    if uploaded_file is not None:

        image = Image.open(uploaded_file).convert("RGB")

        col_img, col_result = st.columns([1, 2], gap="large")

        with col_img:
            st.image(image, caption="Uploaded Image", use_container_width=True)
            st.caption(
                f"Size: {image.width} × {image.height} px  |  "
                f"Mode: {image.mode}"
            )

        with col_result:

            # Determine which models to run
            models_to_run = []
            if model_choice == "Custom CNN":
                if not cnn_exists:
                    st.error(
                        "CNN model not found. Run `python src/train_cnn.py` first."
                    )
                else:
                    models_to_run = ["Custom CNN"]
            elif model_choice == "MobileNetV2":
                if not mob_exists:
                    st.error(
                        "MobileNetV2 model not found. "
                        "Run `python src/train_mobilenet.py` first."
                    )
                else:
                    models_to_run = ["MobileNetV2"]
            else:
                if not cnn_exists or not mob_exists:
                    st.warning(
                        "One or both models are missing. "
                        "Train the models first."
                    )
                    if cnn_exists:
                        models_to_run = ["Custom CNN"]
                    elif mob_exists:
                        models_to_run = ["MobileNetV2"]
                else:
                    models_to_run = ["Custom CNN", "MobileNetV2"]

            if models_to_run:

                predictions = {}

                with st.spinner("Analyzing image…"):
                    for m in models_to_run:
                        predictions[m] = predict_with_model(m, image)

                # --- Primary result ---
                primary_model = models_to_run[0]
                primary_result = predictions[primary_model]
                predicted_class = primary_result["predicted_class"]
                info = DISEASE_INFO[predicted_class]

                st.markdown("### 🔬 Diagnosis")

                badge = severity_badge(info["severity"])
                severity_color = info["color"]

                st.markdown(
                    f"""
                    <div style="
                        border-left: 5px solid {severity_color};
                        background: {'#1a1a1a' if True else '#f9f9f9'};
                        padding: 12px 16px;
                        border-radius: 4px;
                        margin-bottom: 10px;
                    ">
                    <h3 style="margin:0; color:{severity_color};">
                        {info['emoji']} {info['display']}
                    </h3>
                    <p style="margin:4px 0 0;">
                        {badge} Severity: <strong>{info['severity']}</strong>
                        &nbsp;|&nbsp; Model: <strong>{primary_model}</strong>
                        &nbsp;|&nbsp; Confidence: 
                        <strong>{primary_result['confidence'] * 100:.1f}%</strong>
                    </p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                # Confidence bar chart
                probs = primary_result["all_probabilities"]
                prob_df = pd.DataFrame(probs, columns=["Class", "Probability"])
                prob_df["Class"] = prob_df["Class"].apply(format_class_name)
                prob_df["Probability (%)"] = (
                    prob_df["Probability"] * 100
                ).round(2)

                st.markdown("#### Confidence per Class")
                st.bar_chart(
                    prob_df.set_index("Class")["Probability (%)"],
                    color="#4CAF50",
                )

                # Comparison table when both models run
                if len(predictions) == 2:
                    st.markdown("#### Model Comparison")
                    comp_rows = []
                    for m_name, res in predictions.items():
                        comp_rows.append(
                            {
                                "Model": m_name,
                                "Prediction": format_class_name(
                                    res["predicted_class"]
                                ),
                                "Confidence": f"{res['confidence']*100:.1f}%",
                            }
                        )
                    st.table(pd.DataFrame(comp_rows).set_index("Model"))

                    # Agreement check
                    if (
                        predictions["Custom CNN"]["predicted_class"]
                        == predictions["MobileNetV2"]["predicted_class"]
                    ):
                        st.success(
                            "✅ Both models agree on the diagnosis."
                        )
                    else:
                        st.warning(
                            "⚠️ Models disagree. "
                            "Consider consulting an expert."
                        )

                # Disease info expander
                with st.expander("📋 Disease Details & Treatment", expanded=True):
                    c1, c2 = st.columns(2)
                    with c1:
                        st.markdown("**🦠 Cause**")
                        st.write(info["cause"])
                        st.markdown("**🔍 Symptoms**")
                        st.write(info["symptoms"])
                    with c2:
                        st.markdown("**💊 Treatment / Management**")
                        st.write(info["treatment"])

    else:
        st.info(
            "👆 Upload a leaf image above to get started. "
            "Supported plants: Potato, Tomato."
        )

        # Sample classes preview
        st.markdown("#### Detectable Conditions")
        cols = st.columns(3)
        for i, (cls, info) in enumerate(DISEASE_INFO.items()):
            with cols[i % 3]:
                badge = severity_badge(info["severity"])
                st.metric(
                    label=f"{info['emoji']} {info['display']}",
                    value=f"{badge} {info['severity']}",
                )


# ============================================================
# TAB 2 - ABOUT
# ============================================================

with tab_about:

    st.subheader("About This Project")

    st.markdown(
        """
        ### 🌿 Plant Disease Detection from Leaf Images

        This application uses deep learning to detect diseases in plant leaves.
        It was trained on the [PlantVillage dataset](https://plantvillage.psu.edu/),
        a large collection of labeled plant leaf images.

        ---

        ### 🧠 Models

        | Model | Architecture | Approach |
        |---|---|---|
        | **Custom CNN** | 4-block Conv2D + Dense | Trained from scratch |
        | **MobileNetV2** | Transfer Learning | Pretrained on ImageNet, fine-tuned |

        Both models classify leaf images into **5 categories** across 2 plant species.

        ---

        ### 📁 Project Structure

        ```
        ├── src/
        │   ├── config.py           # Hyperparameters & paths
        │   ├── data_loader.py      # Dataset pipeline
        │   ├── cnn.py              # Custom CNN architecture
        │   ├── mobilenet.py        # MobileNetV2 architecture
        │   ├── train_cnn.py        # Train CNN
        │   ├── train_mobilenet.py  # Train MobileNetV2
        │   ├── evaluate_cnn.py     # Evaluate CNN
        │   ├── evaluate_mobilenet.py
        │   ├── predict_cnn.py      # Single-image prediction
        │   ├── predict_mobilenet.py
        │   └── compare_models.py   # Side-by-side comparison
        ├── app.py                  # This Streamlit app
        └── dataset/processed/      # Train / Val / Test splits
        ```

        ---

        ### ⚙️ Training Pipeline

        1. `python src/train_cnn.py` — Train the custom CNN
        2. `python src/train_mobilenet.py` — Train MobileNetV2 (2-phase)
        3. `python src/evaluate_cnn.py` — Evaluate & generate reports
        4. `python src/evaluate_mobilenet.py`
        5. `python src/compare_models.py` — Head-to-head comparison
        6. `streamlit run app.py` — Launch this app
        """
    )


# ============================================================
# TAB 3 - DISEASE GUIDE
# ============================================================

with tab_classes:

    st.subheader("🌱 Disease Guide")
    st.markdown(
        "Reference information for each detectable condition."
    )

    for cls_name, info in DISEASE_INFO.items():
        badge = severity_badge(info["severity"])
        with st.expander(
            f"{info['emoji']} {info['display']}  {badge} {info['severity']}",
            expanded=False,
        ):
            col1, col2 = st.columns(2)
            with col1:
                st.markdown(f"**Cause:** {info['cause']}")
                st.markdown(f"**Symptoms:** {info['symptoms']}")
            with col2:
                st.markdown(f"**Treatment:** {info['treatment']}")
                st.markdown(
                    f"**Severity level:** "
                    f"<span style='color:{info['color']};font-weight:bold;'>"
                    f"{info['severity']}</span>",
                    unsafe_allow_html=True,
                )

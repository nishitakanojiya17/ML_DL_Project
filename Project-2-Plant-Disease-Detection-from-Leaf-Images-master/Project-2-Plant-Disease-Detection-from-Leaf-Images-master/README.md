# 🌿 Plant Disease Detection from Leaf Images

A deep-learning project that detects diseases in **Potato** and **Tomato** leaves using two CNN architectures — a custom CNN trained from scratch and a **MobileNetV2** transfer-learning model — with a Streamlit web interface for real-time prediction.

---

## 📋 Detectable Classes

| # | Class | Severity |
|---|-------|----------|
| 0 | Potato — Early Blight | Moderate |
| 1 | Potato — Late Blight | Severe |
| 2 | Tomato — Early Blight | Moderate |
| 3 | Tomato — Late Blight | Severe |
| 4 | Tomato — Healthy | None |

---

## 📁 Project Structure

```
Project-2-Plant-Disease-Detection-from-Leaf-Images/
│
├── dataset/
│   ├── raw/
│   │   └── plantvillage dataset/
│   │       ├── color/
│   │       ├── grayscale/
│   │       └── segmented/
│   │
│   └── processed/
│       ├── train/        (70%)
│       ├── validation/   (15%)
│       └── test/         (15%)
│
├── models/
│   ├── plant_disease_cnn.keras
│   └── plant_disease_mobilenetv2.keras
│
├── outputs/
│   ├── cnn/
│   │   ├── training_history.png
│   │   ├── confusion_matrix.png
│   │   ├── classification_report.txt
│   │   └── evaluation_results.txt
│   │
│   ├── mobilenetv2/
│   │   ├── training_history.png
│   │   ├── confusion_matrix.png
│   │   ├── classification_report.txt
│   │   └── evaluation_results.txt
│   │
│   └── comparison/
│       ├── model_comparison.csv
│       ├── model_comparison.png
│       └── comparison_report.txt
│
├── src/
│   ├── __init__.py
│   ├── config.py               # Hyperparameters & paths
│   ├── data_loader.py          # Dataset pipeline
│   ├── check_dataset.py        # Dataset integrity check
│   ├── prepare_dataset.py      # Train/val/test splitting
│   │
│   ├── cnn.py                  # Custom CNN architecture
│   ├── train_cnn.py            # Train CNN
│   ├── evaluate_cnn.py         # Evaluate CNN on test set
│   ├── predict_cnn.py          # Single-image CNN prediction
│   │
│   ├── mobilenet.py            # MobileNetV2 architecture
│   ├── train_mobilenet.py      # Train MobileNetV2 (2-phase)
│   ├── evaluate_mobilenet.py   # Evaluate MobileNetV2
│   ├── predict_mobilenet.py    # Single-image MobileNetV2 prediction
│   │
│   └── compare_models.py       # Side-by-side comparison
│
├── app.py                      # Streamlit web application
├── requirements.txt
├── README.md
└── .gitignore
```

---

## ⚙️ Setup

### 1. Create and activate a virtual environment

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

---

## 🚀 Usage

### Step 1 — Verify the dataset

```bash
python src/check_dataset.py
```

### Step 2 — Train the Custom CNN

```bash
python src/train_cnn.py
```

Saves model to `models/plant_disease_cnn.keras`  
Saves training history plot to `outputs/cnn/training_history.png`

### Step 3 — Train MobileNetV2

```bash
python src/train_mobilenet.py
```

Training happens in two phases:
- Phase 1: classification head only (base frozen)
- Phase 2: fine-tune top 30 layers of MobileNetV2

Saves model to `models/plant_disease_mobilenetv2.keras`

### Step 4 — Evaluate models

```bash
python src/evaluate_cnn.py
python src/evaluate_mobilenet.py
```

Each generates:
- `confusion_matrix.png`
- `classification_report.txt`
- `evaluation_results.txt`

### Step 5 — Compare models

```bash
python src/compare_models.py
```

Generates:
- `outputs/comparison/model_comparison.csv`
- `outputs/comparison/model_comparison.png`
- `outputs/comparison/comparison_report.txt`

### Step 6 — Run the web app

```bash
streamlit run app.py
```

Open `http://localhost:8501` in your browser.

---

## 🧠 Model Architectures

### Custom CNN

```
Input (224 × 224 × 3)
  → Conv2D(32) + BN + MaxPool
  → Conv2D(64) + BN + MaxPool
  → Conv2D(128) + BN + MaxPool
  → Conv2D(256) + BN + MaxPool
  → GlobalAveragePooling2D
  → Dense(128, relu)
  → Dropout(0.3)
  → Dense(5, softmax)
```

### MobileNetV2 (Transfer Learning)

```
Input (224 × 224 × 3)
  → MobileNetV2 preprocess
  → MobileNetV2 base (ImageNet weights, frozen in Phase 1)
  → GlobalAveragePooling2D
  → Dense(256, relu)
  → BatchNormalization
  → Dropout(0.3)
  → Dense(5, softmax)
```

---

## 📊 Configuration (`src/config.py`)

| Parameter | Value |
|-----------|-------|
| Image size | 224 × 224 |
| Batch size | 32 |
| Epochs | 15 |
| Learning rate | 0.0001 |
| Dropout rate | 0.30 |
| Train / Val / Test split | 70% / 15% / 15% |

---

## 🛠 Requirements

- Python 3.9+
- TensorFlow 2.x
- OpenCV
- NumPy, Pandas, Matplotlib, Seaborn
- scikit-learn
- Pillow
- Streamlit

---

## 📄 Dataset

[PlantVillage Dataset](https://plantvillage.psu.edu/) — a publicly available benchmark dataset of 54,306 labeled images of healthy and diseased plant leaves across 38 classes.

This project uses a 5-class subset covering potato and tomato diseases.

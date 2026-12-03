from pathlib import Path


# ============================================================
# PROJECT ROOT
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent


# ============================================================
# DATASET PATHS
# ============================================================

DATASET_DIR = BASE_DIR / "dataset"

RAW_DATA_DIR = DATASET_DIR / "raw"

# Actual PlantVillage folder name
PLANTVILLAGE_DIR = RAW_DATA_DIR / "plantvillage dataset"

# We will use the COLOR images
DATASET_PATH = PLANTVILLAGE_DIR / "color"


# ============================================================
# MODEL PATHS
# ============================================================

MODEL_DIR = BASE_DIR / "models"

CNN_MODEL_PATH = (
    MODEL_DIR / "plant_disease_cnn.keras"
)

MOBILENET_MODEL_PATH = (
    MODEL_DIR / "plant_disease_mobilenetv2.keras"
)


# ============================================================
# OUTPUT PATHS
# ============================================================

OUTPUT_DIR = BASE_DIR / "outputs"

CNN_OUTPUT_DIR = (
    OUTPUT_DIR / "cnn"
)

MOBILENET_OUTPUT_DIR = (
    OUTPUT_DIR / "mobilenetv2"
)

COMPARISON_OUTPUT_DIR = (
    OUTPUT_DIR / "comparison"
)


# ============================================================
# IMAGE SETTINGS
# ============================================================

IMAGE_SIZE = (224, 224)

IMAGE_WIDTH = 224

IMAGE_HEIGHT = 224


# ============================================================
# DATASET SETTINGS
# ============================================================

BATCH_SIZE = 32

RANDOM_SEED = 42


# ============================================================
# DATA SPLIT
# ============================================================

TRAIN_RATIO = 0.70

VALIDATION_RATIO = 0.15

TEST_RATIO = 0.15


# ============================================================
# TRAINING SETTINGS
# ============================================================

EPOCHS = 15

LEARNING_RATE = 0.0001


# ============================================================
# CNN SETTINGS
# ============================================================

CNN_DROPOUT_RATE = 0.30


# ============================================================
# MOBILENETV2 SETTINGS
# ============================================================

MOBILENET_DROPOUT_RATE = 0.30

MOBILENET_LEARNING_RATE = 0.0001


# ============================================================
# CREATE REQUIRED DIRECTORIES
# ============================================================

MODEL_DIR.mkdir(
    parents=True,
    exist_ok=True
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

CNN_OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

MOBILENET_OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

COMPARISON_OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# CONFIGURATION CHECK
# ============================================================

if __name__ == "__main__":

    print("=" * 70)
    print("PLANT DISEASE DETECTION - CONFIGURATION CHECK")
    print("=" * 70)

    print("\nProject root:")
    print(BASE_DIR)

    print("\nRaw dataset directory:")
    print(RAW_DATA_DIR)

    print("\nPlantVillage directory:")
    print(PLANTVILLAGE_DIR)

    print("\nColor dataset:")
    print(DATASET_PATH)

    print("\nColor dataset exists:")
    print(DATASET_PATH.exists())

    if DATASET_PATH.exists():

        print("\n✅ DATASET PATH IS CORRECT")

        print("\nContents of color folder:")

        for item in DATASET_PATH.iterdir():

            if item.is_dir():
                print(f"  📁 {item.name}")

    else:

        print("\n❌ COLOR DATASET NOT FOUND")

        print(
            "\nExpected:"
        )

        print(
            DATASET_PATH
        )

    print("\n" + "=" * 70)
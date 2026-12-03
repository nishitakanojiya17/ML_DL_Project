from pathlib import Path
import subprocess
import sys
import zipfile


# ============================================================
# PATH CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATASET_DIR = BASE_DIR / "dataset"
RAW_DIR = DATASET_DIR / "raw"

DATASET_DIR.mkdir(parents=True, exist_ok=True)
RAW_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# KAGGLE DATASET
# ============================================================

KAGGLE_DATASET = "abdallahalidev/plantvillage-dataset"


# ============================================================
# DOWNLOAD DATASET
# ============================================================

def download_dataset():

    print("=" * 70)
    print("PLANT DISEASE DETECTION - DATASET DOWNLOAD")
    print("=" * 70)

    print("\nDataset:")
    print("PlantVillage")

    print("\nKaggle Dataset:")
    print(KAGGLE_DATASET)

    print("\nDownload location:")
    print(RAW_DIR)

    print("\nStarting Kaggle download...")
    print("This may take some time depending on your internet speed.\n")

    command = [
        "kaggle",
        "datasets",
        "download",
        "-d",
        KAGGLE_DATASET,
        "-p",
        str(RAW_DIR),
        "--unzip",
    ]

    try:

        result = subprocess.run(
            command,
            check=True,
            text=True,
        )

        print("\n" + "=" * 70)
        print("DATASET DOWNLOAD COMPLETED")
        print("=" * 70)

    except FileNotFoundError:

        print("\nERROR: Kaggle CLI was not found.")

        print("\nInstall it using:")
        print("pip install kaggle")

        sys.exit(1)

    except subprocess.CalledProcessError:

        print("\nERROR: Kaggle dataset download failed.")

        print("\nCheck the following:")
        print("1. Kaggle is installed.")
        print("2. kaggle.json is configured correctly.")
        print("3. Your Kaggle account has API access.")
        print("4. Internet connection is working.")

        sys.exit(1)


# ============================================================
# INSPECT DATASET
# ============================================================

def inspect_dataset():

    print("\n" + "=" * 70)
    print("INSPECTING DATASET")
    print("=" * 70)

    folders = [
        folder
        for folder in RAW_DIR.iterdir()
        if folder.is_dir()
    ]

    print(f"\nDetected folders: {len(folders)}")

    if not folders:

        print("\nWARNING: No dataset folders were found.")

        return

    print("\nAvailable classes:\n")

    for index, folder in enumerate(
        sorted(folders),
        start=1
    ):

        image_count = sum(
            1
            for file in folder.iterdir()
            if file.suffix.lower()
            in [".jpg", ".jpeg", ".png"]
        )

        print(
            f"{index:02d}. "
            f"{folder.name} "
            f"-> {image_count} images"
        )

    total_images = sum(
        sum(
            1
            for file in folder.iterdir()
            if file.suffix.lower()
            in [".jpg", ".jpeg", ".png"]
        )
        for folder in folders
    )

    print("\nTotal images:", total_images)


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    download_dataset()

    inspect_dataset()

    print("\nDataset setup completed successfully.")
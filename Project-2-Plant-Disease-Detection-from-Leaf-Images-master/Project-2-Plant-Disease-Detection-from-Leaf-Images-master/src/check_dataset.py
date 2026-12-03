from pathlib import Path


# ============================================================
# PROJECT ROOT
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent


# ============================================================
# DATASET PATH
# ============================================================

DATASET_PATH = (
    BASE_DIR
    / "dataset"
    / "raw"
    / "plantvillage dataset"
    / "color"
)


# ============================================================
# IMAGE EXTENSIONS
# ============================================================

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
}


# ============================================================
# CHECK DATASET
# ============================================================

def main():

    print("=" * 70)
    print("PLANTVILLAGE DATASET INSPECTION")
    print("=" * 70)

    print("\nDataset path:")
    print(DATASET_PATH)

    # --------------------------------------------------------
    # CHECK PATH
    # --------------------------------------------------------

    if not DATASET_PATH.exists():

        print("\n❌ Dataset not found.")

        return

    print("\n✅ Dataset path found.")

    # --------------------------------------------------------
    # FIND CLASSES
    # --------------------------------------------------------

    class_folders = sorted(
        [
            folder
            for folder in DATASET_PATH.iterdir()
            if folder.is_dir()
        ]
    )

    if not class_folders:

        print("\n❌ No class folders found.")

        return

    # --------------------------------------------------------
    # COUNT IMAGES
    # --------------------------------------------------------

    print(
        f"\nTotal classes found: {len(class_folders)}"
    )

    print("\nClass-wise image count:")
    print("-" * 70)

    total_images = 0

    for index, class_folder in enumerate(
        class_folders,
        start=1
    ):

        image_count = sum(
            1
            for file in class_folder.rglob("*")
            if (
                file.is_file()
                and file.suffix.lower()
                in IMAGE_EXTENSIONS
            )
        )

        total_images += image_count

        print(
            f"{index:2d}. "
            f"{class_folder.name:<50}"
            f"{image_count:>6}"
        )

    # --------------------------------------------------------
    # SUMMARY
    # --------------------------------------------------------

    print("\n" + "=" * 70)

    print(
        f"Total classes : {len(class_folders)}"
    )

    print(
        f"Total images  : {total_images}"
    )

    print("=" * 70)

    print(
        "\n✅ Dataset inspection completed."
    )


if __name__ == "__main__":
    main()
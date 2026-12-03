from pathlib import Path
import shutil
import random


# ============================================================
# PROJECT PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

RAW_DATASET = (
    BASE_DIR
    / "dataset"
    / "raw"
    / "plantvillage dataset"
    / "color"
)

PROCESSED_DATASET = (
    BASE_DIR
    / "dataset"
    / "processed"
)


# ============================================================
# SETTINGS
# ============================================================

RANDOM_SEED = 42

TRAIN_RATIO = 0.70

VALIDATION_RATIO = 0.15

TEST_RATIO = 0.15


# ============================================================
# FIVE CLASSES FOR OUR PROJECT
# ============================================================

SELECTED_CLASSES = [
    "Tomato___Early_blight",
    "Tomato___Late_blight",
    "Tomato___healthy",
    "Potato___Early_blight",
    "Potato___Late_blight",
]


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
# CREATE DIRECTORIES
# ============================================================

def create_directories():

    for split in [
        "train",
        "validation",
        "test",
    ]:

        for class_name in SELECTED_CLASSES:

            folder = (
                PROCESSED_DATASET
                / split
                / class_name
            )

            folder.mkdir(
                parents=True,
                exist_ok=True
            )


# ============================================================
# FIND IMAGES
# ============================================================

def get_images(class_directory):

    return [
        file
        for file in class_directory.rglob("*")
        if (
            file.is_file()
            and file.suffix.lower()
            in IMAGE_EXTENSIONS
        )
    ]


# ============================================================
# SPLIT IMAGES
# ============================================================

def split_images(images):

    random.shuffle(images)

    total = len(images)

    train_end = int(
        total * TRAIN_RATIO
    )

    validation_end = train_end + int(
        total * VALIDATION_RATIO
    )

    train_images = images[:train_end]

    validation_images = images[
        train_end:validation_end
    ]

    test_images = images[
        validation_end:
    ]

    return (
        train_images,
        validation_images,
        test_images,
    )


# ============================================================
# COPY IMAGES
# ============================================================

def copy_images(
    images,
    destination
):

    for image in images:

        destination_file = (
            destination / image.name
        )

        # Prevent accidental filename collision
        counter = 1

        while destination_file.exists():

            destination_file = (
                destination
                / f"{image.stem}_{counter}{image.suffix}"
            )

            counter += 1

        shutil.copy2(
            image,
            destination_file
        )


# ============================================================
# PROCESS DATASET
# ============================================================

def prepare_dataset():

    print("=" * 70)
    print("PLANT DISEASE DATASET PREPARATION")
    print("=" * 70)

    print("\nOriginal dataset:")
    print(RAW_DATASET)

    print("\nProcessed dataset:")
    print(PROCESSED_DATASET)

    # --------------------------------------------------------
    # CHECK RAW DATASET
    # --------------------------------------------------------

    if not RAW_DATASET.exists():

        raise FileNotFoundError(
            f"\nRaw dataset not found:\n"
            f"{RAW_DATASET}"
        )

    # --------------------------------------------------------
    # CREATE DIRECTORIES
    # --------------------------------------------------------

    print("\nCreating processed dataset directories...")

    create_directories()

    # --------------------------------------------------------
    # PROCESS EACH CLASS
    # --------------------------------------------------------

    total_train = 0
    total_validation = 0
    total_test = 0

    print("\nSelected classes:")
    print("-" * 70)

    for class_name in SELECTED_CLASSES:

        source_directory = (
            RAW_DATASET / class_name
        )

        # ----------------------------------------------------
        # CHECK CLASS
        # ----------------------------------------------------

        if not source_directory.exists():

            raise FileNotFoundError(
                f"\nRequired class not found:\n"
                f"{source_directory}\n\n"
                f"Available folders should include:\n"
                f"{class_name}"
            )

        # ----------------------------------------------------
        # FIND IMAGES
        # ----------------------------------------------------

        images = get_images(
            source_directory
        )

        if len(images) == 0:

            raise ValueError(
                f"\nNo images found in:\n"
                f"{source_directory}"
            )

        # ----------------------------------------------------
        # SHUFFLE
        # ----------------------------------------------------

        random.shuffle(images)

        # ----------------------------------------------------
        # SPLIT
        # ----------------------------------------------------

        (
            train_images,
            validation_images,
            test_images,
        ) = split_images(images)

        # ----------------------------------------------------
        # DESTINATIONS
        # ----------------------------------------------------

        train_destination = (
            PROCESSED_DATASET
            / "train"
            / class_name
        )

        validation_destination = (
            PROCESSED_DATASET
            / "validation"
            / class_name
        )

        test_destination = (
            PROCESSED_DATASET
            / "test"
            / class_name
        )

        # ----------------------------------------------------
        # COPY
        # ----------------------------------------------------

        copy_images(
            train_images,
            train_destination
        )

        copy_images(
            validation_images,
            validation_destination
        )

        copy_images(
            test_images,
            test_destination
        )

        # ----------------------------------------------------
        # UPDATE COUNTS
        # ----------------------------------------------------

        total_train += len(train_images)

        total_validation += len(
            validation_images
        )

        total_test += len(test_images)

        print(
            f"\n{class_name}"
        )

        print(
            f"  Total      : {len(images)}"
        )

        print(
            f"  Train      : {len(train_images)}"
        )

        print(
            f"  Validation : {len(validation_images)}"
        )

        print(
            f"  Test       : {len(test_images)}"
        )

    # ========================================================
    # FINAL SUMMARY
    # ========================================================

    total_images = (
        total_train
        + total_validation
        + total_test
    )

    print("\n" + "=" * 70)

    print("DATASET PREPARATION COMPLETED")

    print("=" * 70)

    print(
        f"\nNumber of classes : "
        f"{len(SELECTED_CLASSES)}"
    )

    print(
        f"Total images      : "
        f"{total_images}"
    )

    print(
        f"Training images   : "
        f"{total_train}"
    )

    print(
        f"Validation images : "
        f"{total_validation}"
    )

    print(
        f"Test images       : "
        f"{total_test}"
    )

    print("\nProcessed dataset:")

    print(
        PROCESSED_DATASET
    )

    print("\nClass distribution:")

    for class_name in SELECTED_CLASSES:

        train_count = len(
            get_images(
                PROCESSED_DATASET
                / "train"
                / class_name
            )
        )

        validation_count = len(
            get_images(
                PROCESSED_DATASET
                / "validation"
                / class_name
            )
        )

        test_count = len(
            get_images(
                PROCESSED_DATASET
                / "test"
                / class_name
            )
        )

        print(
            f"\n{class_name}"
        )

        print(
            f"  Train      : {train_count}"
        )

        print(
            f"  Validation : {validation_count}"
        )

        print(
            f"  Test       : {test_count}"
        )

    print("\n" + "=" * 70)


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    random.seed(RANDOM_SEED)

    prepare_dataset()
from data_preprocessing import load_dataset


def main():

    print("=" * 60)
    print("PLANT DISEASE DATASET TEST")
    print("=" * 60)

    dataset = load_dataset()

    print("\nDataset loaded successfully.")

    print("\nDetected classes:")
    print(dataset.class_names)

    print("\nNumber of classes:")
    print(len(dataset.class_names))

    print("\nDataset batches:")
    print(dataset.cardinality().numpy())

    print("\nDataset test completed successfully.")


if __name__ == "__main__":
    main()
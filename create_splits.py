import pandas as pd
from sklearn.model_selection import train_test_split
from pathlib import Path


INPUT_FILE = "processed/reports.csv"
OUTPUT_DIR = Path("processed")

RANDOM_SEED = 42


def main():

    print("=" * 60)
    print("CREATING TRAIN / VALIDATION / TEST SPLITS")
    print("=" * 60)

    df = pd.read_csv(INPUT_FILE)

    # Remove rows without usable reports/image IDs
    df = df.dropna(subset=["image_id", "report"]).copy()

    df["image_id"] = df["image_id"].astype(str)
    df["report"] = df["report"].astype(str)

    print("\nTotal usable rows:", len(df))

    # --------------------------------------------------------
    # IMPORTANT:
    # Split by report/study rather than individual image.
    #
    # One Open-I report can have frontal + lateral images.
    # We do not want one image from the same study in train
    # and another in test.
    # --------------------------------------------------------

    studies = df["report_file"].drop_duplicates().tolist()

    train_studies, temp_studies = train_test_split(
        studies,
        test_size=0.20,
        random_state=RANDOM_SEED
    )

    val_studies, test_studies = train_test_split(
        temp_studies,
        test_size=0.50,
        random_state=RANDOM_SEED
    )

    train_df = df[df["report_file"].isin(train_studies)].copy()
    val_df = df[df["report_file"].isin(val_studies)].copy()
    test_df = df[df["report_file"].isin(test_studies)].copy()

    train_df.to_csv(
        OUTPUT_DIR / "train.csv",
        index=False
    )

    val_df.to_csv(
        OUTPUT_DIR / "val.csv",
        index=False
    )

    test_df.to_csv(
        OUTPUT_DIR / "test.csv",
        index=False
    )

    print("\nTRAIN")
    print("Studies:", len(train_studies))
    print("Images :", len(train_df))

    print("\nVALIDATION")
    print("Studies:", len(val_studies))
    print("Images :", len(val_df))

    print("\nTEST")
    print("Studies:", len(test_studies))
    print("Images :", len(test_df))

    # Check for accidental study leakage
    train_set = set(train_df["report_file"])
    val_set = set(val_df["report_file"])
    test_set = set(test_df["report_file"])

    assert train_set.isdisjoint(val_set)
    assert train_set.isdisjoint(test_set)
    assert val_set.isdisjoint(test_set)

    print("\nNo study overlap detected.")
    print("\nFiles created:")
    print("processed/train.csv")
    print("processed/val.csv")
    print("processed/test.csv")


if __name__ == "__main__":
    main()
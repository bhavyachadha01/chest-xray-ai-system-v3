import re
from pathlib import Path

import pandas as pd


# ============================================================
# SETTINGS
# ============================================================

PROCESSED_DIR = Path("processed")

INPUT_FILES = {
    "train": PROCESSED_DIR / "train.csv",
    "val": PROCESSED_DIR / "val.csv",
    "test": PROCESSED_DIR / "test.csv",
}


# ============================================================
# TEXT CLEANING
# ============================================================

def clean_report(text):
    """
    Clean IU X-Ray report text while preserving clinically
    meaningful words.

    Main goals:
    - lowercase text
    - remove XXXX de-identification placeholders
    - normalize whitespace
    - avoid aggressive clinical-text modification
    """

    if pd.isna(text):
        return ""

    text = str(text).lower()

    # --------------------------------------------------------
    # Remove IU X-Ray de-identification placeholders.
    #
    # Handles examples such as:
    # xxxx
    # XXXX
    # xxxx-xxxx
    # andxxxx
    #
    # Because the text is already lowercase, we only need xxxx.
    # --------------------------------------------------------

    text = re.sub(r"x{4,}", " ", text)

    # --------------------------------------------------------
    # Normalize whitespace
    # --------------------------------------------------------

    text = re.sub(r"\s+", " ", text)

    return text.strip()


# ============================================================
# PROCESS ONE SPLIT
# ============================================================

def process_split(split_name, input_file):

    print("\n" + "=" * 60)
    print(f"PROCESSING {split_name.upper()}")
    print("=" * 60)

    if not input_file.exists():
        raise FileNotFoundError(
            f"Could not find: {input_file}"
        )

    df = pd.read_csv(input_file)

    if "report" not in df.columns:
        raise ValueError(
            f"'report' column missing from {input_file}"
        )

    print("Rows:", len(df))

    # Count XXXX before cleaning
    before_xxxx = (
        df["report"]
        .fillna("")
        .astype(str)
        .str.lower()
        .str.count(r"x{4,}")
        .sum()
    )

    print("XXXX occurrences before cleaning:", before_xxxx)

    # Keep original report for comparison
    df["report_original"] = df["report"]

    # Create cleaned report
    df["report"] = df["report"].apply(clean_report)

    # Count remaining XXXX
    after_xxxx = (
        df["report"]
        .fillna("")
        .astype(str)
        .str.lower()
        .str.count(r"x{4,}")
        .sum()
    )

    print("XXXX occurrences after cleaning :", after_xxxx)

    # Empty reports after cleaning
    empty_reports = (
        df["report"]
        .fillna("")
        .astype(str)
        .str.strip()
        .eq("")
        .sum()
    )

    print("Empty reports after cleaning:", empty_reports)

    output_file = (
        PROCESSED_DIR /
        f"{split_name}_clean.csv"
    )

    df.to_csv(output_file, index=False)

    print("Saved:", output_file)

    return df


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 60)
    print("IU X-RAY REPORT TEXT CLEANING")
    print("=" * 60)

    results = {}

    for split_name, input_file in INPUT_FILES.items():

        results[split_name] = process_split(
            split_name,
            input_file
        )

    # --------------------------------------------------------
    # Show an example
    # --------------------------------------------------------

    train_df = results["train"]

    changed = train_df[
        train_df["report_original"].fillna("")
        != train_df["report"].fillna("")
    ]

    print("\n" + "=" * 60)
    print("EXAMPLE CLEANING")
    print("=" * 60)

    if len(changed) > 0:

        example = changed.iloc[0]

        print("\nBEFORE:")
        print("-" * 60)
        print(example["report_original"])

        print("\nAFTER:")
        print("-" * 60)
        print(example["report"])

    else:

        print("\nNo reports changed.")

    print("\n" + "=" * 60)
    print("CLEANING COMPLETE")
    print("=" * 60)

    print("\nCreated:")
    print("processed/train_clean.csv")
    print("processed/val_clean.csv")
    print("processed/test_clean.csv")

    print(
        "\nOriginal train/val/test files were NOT modified."
    )


if __name__ == "__main__":
    main()

    
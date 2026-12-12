from pathlib import Path
import pandas as pd

ROOT = Path("research_v4/caption/data")

files = [
    "guided_train_matched.csv",
    "guided_val_matched.csv",
    "guided_test_matched.csv"
]

print("=" * 80)
print("EXISTING GUIDED DATA AUDIT")
print("=" * 80)

for name in files:

    path = ROOT / name

    print("\n" + "=" * 80)
    print(name)
    print("=" * 80)

    if not path.exists():
        print("MISSING")
        continue

    df = pd.read_csv(path)

    print("Rows:", len(df))
    print("Columns:", len(df.columns))
    print("Column names:")
    print(list(df.columns))

    if "image_id" in df.columns:
        print(
            "Unique image IDs:",
            df["image_id"].astype(str).nunique()
        )

        print(
            "Duplicate image IDs:",
            int(
                df["image_id"]
                .astype(str)
                .duplicated()
                .sum()
            )
        )

    if "report_file" in df.columns:
        print(
            "Unique studies:",
            df["report_file"]
            .astype(str)
            .nunique()
        )

    print("\nFirst 2 rows:")
    print(
        df.head(2).to_string()
    )

print("\n" + "=" * 80)
print("CROSS-SPLIT CHECK")
print("=" * 80)

datasets = {}

for split in ["train", "val", "test"]:

    path = ROOT / f"guided_{split}_matched.csv"

    if path.exists():

        df = pd.read_csv(path)

        if "image_id" in df.columns:
            df["image_id"] = (
                df["image_id"]
                .astype(str)
                .str.strip()
            )

        if "report_file" in df.columns:
            df["report_file"] = (
                df["report_file"]
                .astype(str)
                .str.strip()
            )

        datasets[split] = df

for a, b in [
    ("train", "val"),
    ("train", "test"),
    ("val", "test")
]:

    if a not in datasets or b not in datasets:
        continue

    for column in ["image_id", "report_file"]:

        if (
            column in datasets[a].columns
            and column in datasets[b].columns
        ):

            overlap = (
                set(datasets[a][column])
                & set(datasets[b][column])
            )

            print(
                f"{a}/{b} {column} overlap:",
                len(overlap)
            )

print("\nAUDIT COMPLETE")
print("No files were modified.")
print("No training was started.")

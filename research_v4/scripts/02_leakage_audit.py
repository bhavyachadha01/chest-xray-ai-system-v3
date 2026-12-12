from pathlib import Path
import pandas as pd

OUTPUT = Path("research_v4/results")

files = {
    "train": "processed/classifier_train.csv",
    "val": "processed/classifier_val.csv",
    "test": "processed/classifier_test.csv"
}

datasets = {
    name: pd.read_csv(path)
    for name, path in files.items()
}

print("=" * 60)
print("DATA LEAKAGE AUDIT")
print("=" * 60)

for name, df in datasets.items():

    print("\nSplit:", name)
    print("Images:", len(df))
    print("Unique images:", df["image_id"].nunique())
    print("Unique studies:", df["report_file"].nunique())
    print("Missing study IDs:", df["report_file"].isna().sum())
    print("Missing image IDs:", df["image_id"].isna().sum())
    print("Duplicate image IDs:", df["image_id"].duplicated().sum())

pairs = [
    ("train", "val"),
    ("train", "test"),
    ("val", "test")
]

results = []

for first, second in pairs:

    a = datasets[first]
    b = datasets[second]

    study_overlap = (
        set(a["report_file"].dropna())
        & set(b["report_file"].dropna())
    )

    image_overlap = (
        set(a["image_id"].dropna())
        & set(b["image_id"].dropna())
    )

    print(f"\n{first.upper()} vs {second.upper()}")
    print("Study overlap:", len(study_overlap))
    print("Image overlap:", len(image_overlap))

    results.append({
        "split_1": first,
        "split_2": second,
        "study_overlap": len(study_overlap),
        "image_overlap": len(image_overlap)
    })

pd.DataFrame(results).to_csv(
    OUTPUT / "data_leakage_audit.csv",
    index=False
)

print("\nPATIENT LEVEL CHECK")

common_columns = set.intersection(
    *[set(df.columns) for df in datasets.values()]
)

patient_columns = [
    c for c in common_columns
    if "patient" in c.lower() or "subject" in c.lower()
]

if not patient_columns:
    print("No patient identifier column available.")
    print("Patient-level independence cannot be established.")
else:
    print("Potential patient identifier columns:", patient_columns)
    print("Verify their meaning before checking patient overlap.")

print("\nAudit complete.")

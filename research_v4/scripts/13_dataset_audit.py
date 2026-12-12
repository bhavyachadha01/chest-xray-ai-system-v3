from pathlib import Path
import hashlib
import pandas as pd
import numpy as np

ROOT = Path.cwd()
OUTPUT = ROOT / "research_v4/results"

OUTPUT.mkdir(parents=True, exist_ok=True)

CLASSES = [
    "atelectasis",
    "cardiomegaly",
    "emphysema",
    "opacity",
    "pneumothorax",
    "pleural_effusion",
    "nodule",
    "scarring"
]

datasets = {
    split: pd.read_csv(
        ROOT / f"processed/classifier_v3_{split}.csv"
    )
    for split in ["train", "val", "test"]
}

summary = []
distribution = []
hash_rows = []

for split, df in datasets.items():

    labels = df[CLASSES].to_numpy()

    summary.append({
        "split": split,
        "images": len(df),
        "studies": df["report_file"].nunique(),
        "duplicate_image_ids": df["image_id"].duplicated().sum(),
        "missing_study_ids": df["report_file"].isna().sum(),
        "missing_image_ids": df["image_id"].isna().sum(),
        "missing_labels": df[CLASSES].isna().sum().sum(),
        "all_zero_label_rows": int((labels.sum(axis=1) == 0).sum()),
        "invalid_label_values": int((~np.isin(labels, [0, 1])).sum())
    })

    for disease in CLASSES:

        distribution.append({
            "split": split,
            "finding": disease,
            "positive_images": int((df[disease] == 1).sum()),
            "negative_images": int((df[disease] == 0).sum()),
            "positive_studies": df.loc[
                df[disease] == 1, "report_file"
            ].nunique()
        })

    print("Checking image hashes:", split, flush=True)

    for row in df.itertuples():

        path = Path(row.image_path)

        if not path.is_absolute():
            path = ROOT / path

        if not path.exists():

            hash_rows.append({
                "split": split,
                "image_id": row.image_id,
                "report_file": row.report_file,
                "sha256": None,
                "status": "missing"
            })

            continue

        digest = hashlib.sha256(
            path.read_bytes()
        ).hexdigest()

        hash_rows.append({
            "split": split,
            "image_id": row.image_id,
            "report_file": row.report_file,
            "sha256": digest,
            "status": "available"
        })

summary_df = pd.DataFrame(summary)
distribution_df = pd.DataFrame(distribution)
hash_df = pd.DataFrame(hash_rows)

summary_df.to_csv(
    OUTPUT / "v3_dataset_audit.csv",
    index=False
)

distribution_df.to_csv(
    OUTPUT / "v3_class_distribution.csv",
    index=False
)

hash_df.to_csv(
    OUTPUT / "v3_image_hashes.csv",
    index=False
)

overlaps = []

for a, b in [
    ("train", "val"),
    ("train", "test"),
    ("val", "test")
]:

    study_overlap = (
        set(datasets[a]["report_file"].dropna())
        & set(datasets[b]["report_file"].dropna())
    )

    image_overlap = (
        set(datasets[a]["image_id"].dropna())
        & set(datasets[b]["image_id"].dropna())
    )

    hashes_a = set(
        hash_df.loc[
            hash_df["split"] == a, "sha256"
        ].dropna()
    )

    hashes_b = set(
        hash_df.loc[
            hash_df["split"] == b, "sha256"
        ].dropna()
    )

    hash_overlap = hashes_a & hashes_b

    overlaps.append({
        "split_a": a,
        "split_b": b,
        "study_overlap": len(study_overlap),
        "image_id_overlap": len(image_overlap),
        "exact_file_hash_overlap": len(hash_overlap)
    })

overlap_df = pd.DataFrame(overlaps)

overlap_df.to_csv(
    OUTPUT / "v3_leakage_audit.csv",
    index=False
)

available = hash_df.dropna(subset=["sha256"])

cross_split_hashes = available.groupby(
    "sha256"
)["split"].nunique()

duplicate_hashes = cross_split_hashes[
    cross_split_hashes > 1
].index

available[
    available["sha256"].isin(duplicate_hashes)
].to_csv(
    OUTPUT / "v3_cross_split_duplicate_files.csv",
    index=False
)

print("\nDATASET SUMMARY")
print(summary_df.to_string(index=False))

print("\nCLASS DISTRIBUTION")
print(distribution_df.to_string(index=False))

print("\nLEAKAGE AUDIT")
print(overlap_df.to_string(index=False))

print("\nMissing image files:",
      (hash_df["status"] == "missing").sum())

print("\nPatient-level independence is not established.")
print("File hashes detect exact duplicates only.")
print("Resized or modified duplicates may not be detected.")
print("All-zero labels do not prove clinical normality.")
print("\nPARALLEL TASK 2 COMPLETE")

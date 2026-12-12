from pathlib import Path
import pandas as pd
import numpy as np

OUTPUT = Path("research_v4/caption/aligned_v2")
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

datasets = {}
summary = []

for split in ["train", "val", "test"]:

    captions = pd.read_csv(
        f"research_v4/caption/data/transformer_{split}.csv"
    )

    labels = pd.read_csv(
        f"processed/classifier_{split}.csv"
    )

    reports = pd.read_csv(
        f"processed/{split}.csv"
    )

    for df in [captions, labels, reports]:

        df["image_id"] = (
            df["image_id"].astype(str).str.strip()
        )

        assert not df["image_id"].duplicated().any()

    # Preserve the original annotation availability.
    annotation = reports[
        ["image_id", "report_file", "labels"]
    ].rename(columns={
        "labels": "original_annotations"
    })

    label_columns = ["image_id"] + CLASSES

    if "report_file" in labels.columns:

        label_columns.append("report_file")
        merge_keys = ["image_id", "report_file"]

    else:

        merge_keys = ["image_id"]

    merged = captions.merge(
        labels[label_columns],
        on=merge_keys,
        how="inner",
        validate="one_to_one"
    )

    merged = merged.merge(
        annotation,
        on=["image_id", "report_file"],
        how="inner",
        validate="one_to_one"
    )

    assert np.isin(
        merged[CLASSES].to_numpy(),
        [0, 1]
    ).all()

    merged["annotation_available"] = (
        merged["original_annotations"]
        .fillna("")
        .astype(str)
        .str.strip()
        .ne("")
    )

    annotated = merged[
        merged["annotation_available"]
    ].copy()

    annotated = annotated.reset_index(drop=True)

    merged.to_csv(
        OUTPUT / f"all_aligned_{split}.csv",
        index=False
    )

    annotated.to_csv(
        OUTPUT / f"classifier_aligned_{split}.csv",
        index=False
    )

    datasets[split] = annotated

    summary.append({
        "split": split,
        "caption_images": len(captions),
        "matched_images": len(merged),
        "annotated_images": len(annotated),
        "unannotated_images": len(merged) - len(annotated),
        "annotated_studies": (
            annotated["report_file"].nunique()
        ),
        "positive_label_images": int(
            (annotated[CLASSES].sum(axis=1) > 0).sum()
        ),
        "all_zero_label_images": int(
            (annotated[CLASSES].sum(axis=1) == 0).sum()
        )
    })

    print("\nSPLIT:", split)
    print("Caption images:", len(captions))
    print("Matched images:", len(merged))
    print("Annotated images:", len(annotated))

    print("\nPositive class counts:")
    print(annotated[CLASSES].sum().to_string())

# ============================================================
# CHECK CROSS-SPLIT LEAKAGE
# ============================================================

for a, b in [
    ("train", "val"),
    ("train", "test"),
    ("val", "test")
]:

    for column in ["image_id", "report_file"]:

        overlap = (
            set(datasets[a][column])
            & set(datasets[b][column])
        )

        print(
            f"{a}/{b} {column} overlap:",
            len(overlap)
        )

        if overlap:
            raise ValueError(
                f"Cross-split leakage: {a}/{b}"
            )

summary_df = pd.DataFrame(summary)

summary_df.to_csv(
    OUTPUT / "aligned_dataset_summary.csv",
    index=False
)

print("\nFINAL ALIGNED DATASET SUMMARY")
print("=" * 80)
print(summary_df.to_string(index=False))

if any(df.empty for df in datasets.values()):

    print("\nBLOCKER: An annotated split is empty.")

else:

    print("\nAll three annotated splits are available.")

    print("\nCLASS SUPPORT CHECK")

    for split, df in datasets.items():

        for disease in CLASSES:

            positives = int(df[disease].sum())

            if positives < 10:

                print(
                    f"LOW SUPPORT: {split} | "
                    f"{disease} | {positives} positives"
                )

print("\nTASK 21.3 COMPLETE")

print("\nLIMITATIONS:")
print("Original annotations may be incomplete.")
print("All-zero labels do not establish clinical normality.")
print("Patient-level independence remains unverified.")
print("Existing V3 and V4 datasets were not modified.")
print("Fresh aligned classifier training is still required.")
print("Out-of-fold training guidance is still required.")
print("Previously examined test data is not a fresh test set.")

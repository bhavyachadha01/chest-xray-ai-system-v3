from pathlib import Path
import pandas as pd

OUTPUT = Path("research_v4/caption/data")

rows = []

for split in ["train", "val", "test"]:

    captions = pd.read_csv(
        OUTPUT / f"transformer_{split}.csv"
    )

    classifier = pd.read_csv(
        f"processed/classifier_v3_{split}.csv"
    )

    merged = captions.merge(
        classifier[["image_id", "report_file"]],
        on=["image_id", "report_file"],
        how="inner",
        validate="one_to_one"
    )

    rows.append({
        "split": split,
        "caption_images": len(captions),
        "classifier_images": len(classifier),
        "matching_images": len(merged),
        "unmatched_caption_images": (
            len(captions) - len(merged)
        ),
        "matching_studies": merged["report_file"].nunique()
    })

    merged.to_csv(
        OUTPUT / f"guided_{split}_matched.csv",
        index=False
    )

summary = pd.DataFrame(rows)

summary.to_csv(
    OUTPUT / "guided_dataset_summary.csv",
    index=False
)

print("=" * 65)
print("CLASSIFIER-GUIDED TRANSFORMER DATA AUDIT")
print("=" * 65)

print(summary.to_string(index=False))

print("\nDATA AUDIT COMPLETE")
print("No model training performed.")
print("Ground-truth labels must not be used as inference guidance.")
print("Training guidance requires leakage-controlled predictions.")

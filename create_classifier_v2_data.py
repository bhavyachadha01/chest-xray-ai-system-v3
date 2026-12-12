import pandas as pd
from pathlib import Path

ROOT = Path("processed")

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

for split in ["train", "val"]:

    reports = pd.read_csv(ROOT / f"{split}.csv")
    classifier = pd.read_csv(
        ROOT / f"classifier_{split}.csv"
    )

    # Keep only rows with extracted annotations
    annotated = reports[
        reports["labels"].notna()
    ][["image_id"]].drop_duplicates()

    result = classifier.merge(
        annotated,
        on="image_id",
        how="inner"
    )

    output = ROOT / f"classifier_v2_{split}.csv"

    result.to_csv(output, index=False)

    print(f"\n{split.upper()}")
    print("Images:", len(result))
    print("Positive counts:")
    print(result[CLASSES].sum().to_string())
    print("Saved:", output)

print("\nV2 datasets prepared.")

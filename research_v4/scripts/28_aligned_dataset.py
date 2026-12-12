from pathlib import Path
import pandas as pd

OUTPUT = Path("research_v4/caption/aligned")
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

classifier = pd.concat([
    pd.read_csv(f"processed/classifier_v3_{s}.csv")
    for s in ["train", "val", "test"]
], ignore_index=True)

assert not classifier["image_id"].duplicated().any()

datasets = {}
summary = []

for split in ["train", "val", "test"]:

    captions = pd.read_csv(
        f"research_v4/caption/data/transformer_{split}.csv"
    )

    aligned = captions.merge(
        classifier[["image_id", "report_file"] + CLASSES],
        on=["image_id", "report_file"],
        how="inner",
        validate="one_to_one"
    )

    aligned.to_csv(
        OUTPUT / f"aligned_{split}.csv",
        index=False
    )

    datasets[split] = aligned

    summary.append({
        "split": split,
        "caption_images": len(captions),
        "aligned_images": len(aligned),
        "aligned_studies": aligned["report_file"].nunique()
    })

    print("\nSPLIT:", split)
    print("Aligned images:", len(aligned))
    print("Positive class counts:")
    print(aligned[CLASSES].sum().to_string())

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

        print(f"{a}/{b} {column} overlap:", len(overlap))

        assert not overlap

summary_df = pd.DataFrame(summary)

summary_df.to_csv(
    OUTPUT / "aligned_dataset_summary.csv",
    index=False
)

print("\nALIGNED DATASET SUMMARY")
print(summary_df.to_string(index=False))

if any(len(df) == 0 for df in datasets.values()):
    print("\nBLOCKER: At least one aligned split is empty.")
    print("Recover compatible annotations from the original dataset.")
    print("Do not train the guided model using these files yet.")
else:
    print("\nAligned candidate datasets created.")
    print("Fresh classifier training and leakage-controlled")
    print("guidance predictions are still required.")

print("\nExisting datasets remain unchanged.")
print("Patient-level independence remains unverified.")
print("TASK 21.2 COMPLETE")

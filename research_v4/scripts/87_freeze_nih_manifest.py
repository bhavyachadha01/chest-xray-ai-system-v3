from datasets import load_dataset
import pandas as pd
import numpy as np
from pathlib import Path

OUT = Path("research_v4/results/nih_external")
OUT.mkdir(parents=True, exist_ok=True)

TARGET_IMAGES = 5000
SEED = 42

print("=" * 80)
print("NIH EXTERNAL VALIDATION MANIFEST BUILDER")
print("=" * 80)

ds = load_dataset(
    "timm/nih-chest-xray-14",
    split="test",
    streaming=True
)

# Metadata only. Do not retain image pixels here.
rows = []

for i, example in enumerate(ds):

    rows.append({
        "image_id": example["image_id"],
        "patient_id": int(example["patient_id"]),
        "view_position": example["view_position"],
        "label_names": "|".join(
            sorted(example["label_names"])
        )
    })

    if (i + 1) % 5000 == 0:
        print(
            f"Metadata scanned: {i + 1}",
            flush=True
        )

metadata = pd.DataFrame(rows)

print("\nAvailable images:", len(metadata))
print(
    "Available patients:",
    metadata["patient_id"].nunique()
)

if metadata["image_id"].duplicated().any():
    raise ValueError("Duplicate NIH image IDs.")

# ------------------------------------------------------------
# PATIENT-LEVEL REPRODUCIBLE SELECTION
# ------------------------------------------------------------

rng = np.random.default_rng(SEED)

patients = (
    metadata["patient_id"]
    .drop_duplicates()
    .to_numpy()
)

rng.shuffle(patients)

selected_rows = []

for patient in patients:

    patient_rows = metadata[
        metadata["patient_id"] == patient
    ]

    selected_rows.append(
        patient_rows
    )

    current = sum(
        len(x)
        for x in selected_rows
    )

    if current >= TARGET_IMAGES:
        break

manifest = pd.concat(
    selected_rows,
    ignore_index=True
)

# Deterministically cap at exactly 5000.
manifest = (
    manifest
    .sort_values(
        ["patient_id", "image_id"]
    )
    .head(TARGET_IMAGES)
    .reset_index(drop=True)
)

if len(manifest) != TARGET_IMAGES:
    raise ValueError(
        f"Expected 5000 images, got {len(manifest)}"
    )

manifest.to_csv(
    OUT / "nih_external_5000_manifest.csv",
    index=False
)

summary = pd.DataFrame([{
    "images": len(manifest),
    "patients":
        manifest["patient_id"].nunique(),
    "seed": SEED,
    "selection":
        "patient_level_reproducible_pre_inference",
    "model_results_seen_before_selection":
        False
}])

summary.to_csv(
    OUT / "nih_external_5000_manifest_summary.csv",
    index=False
)

print("\n" + "=" * 80)
print("FROZEN NIH EXTERNAL MANIFEST")
print("=" * 80)

print("Images:", len(manifest))
print(
    "Patients:",
    manifest["patient_id"].nunique()
)

print("\nView positions:")
print(
    manifest["view_position"]
    .value_counts()
    .to_string()
)

print("\nDirect-label positive counts:")

for label in [
    "Atelectasis",
    "Cardiomegaly",
    "Emphysema",
    "Effusion",
    "Nodule",
    "Pneumothorax"
]:
    count = manifest[
        "label_names"
    ].str.split("|").apply(
        lambda x: label in x
    ).sum()

    print(
        f"{label:20s}: {count}"
    )

print("\nSaved:")
print(
    OUT /
    "nih_external_5000_manifest.csv"
)

print("\nIMPORTANT:")
print("Manifest frozen BEFORE model inference.")
print("No NIH labels were used for model tuning.")
print("No NIH thresholds will be optimized.")


import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import csv
import os

import numpy as np
import torch
from datasets import load_dataset
from torchvision import transforms

from src.predict_disease import (
    load_classifier,
    CLASSES
)

# ============================================================
# CONFIGURATION
# ============================================================

EXPECTED_IMAGES = 25596

OUT_DIR = ROOT / "research_v4/results/nih_external"
OUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT = OUT_DIR / "nih_full_test_predictions.csv"

DIRECT_MAPPING = {
    "atelectasis": "Atelectasis",
    "cardiomegaly": "Cardiomegaly",
    "emphysema": "Emphysema",
    "pleural_effusion": "Effusion",
    "nodule": "Nodule",
    "pneumothorax": "Pneumothorax",
}

# ============================================================
# SAFETY: REQUIRE NIH CACHE ON D:
# ============================================================

for variable in [
    "HF_HOME",
    "HF_HUB_CACHE",
    "HF_DATASETS_CACHE",
    "TEMP",
    "TMP"
]:
    value = os.environ.get(variable, "")

    if not value.upper().startswith("D:\\"):
        raise RuntimeError(
            f"{variable} is not redirected to D: ({value})"
        )

# ============================================================
# PREPROCESSING
# Same frozen ResNet50 preprocessing.
# ============================================================

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])

# ============================================================
# LOAD FROZEN MODEL ONCE
# ============================================================

model, checkpoint_classes, checkpoint = load_classifier()

device = next(model.parameters()).device

checkpoint_classes = [
    str(x).strip().lower()
    for x in checkpoint_classes
]

if checkpoint_classes != CLASSES:
    raise ValueError(
        f"Unexpected class order: {checkpoint_classes}"
    )

model.eval()

print("=" * 80)
print("FULL NIH CHESTX-RAY14 EXTERNAL VALIDATION INFERENCE")
print("=" * 80)
print("Device:", device)
print("Expected NIH images:", EXPECTED_IMAGES)
print("Output:", OUTPUT)
print("HF cache:", os.environ["HF_DATASETS_CACHE"])
print("Model architecture:", checkpoint.get("architecture"))
print("Checkpoint epoch:", checkpoint.get("epoch"))

# ============================================================
# RESUME SUPPORT
# ============================================================

completed_ids = set()

if OUTPUT.exists():

    with open(
        OUTPUT,
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as handle:

        reader = csv.DictReader(handle)

        for row in reader:
            completed_ids.add(row["image_id"])

    print(
        "Existing completed predictions:",
        len(completed_ids)
    )

fieldnames = [
    "image_id",
    "patient_id",
    "view_position",
    "nih_label_names",
]

for disease in DIRECT_MAPPING:
    fieldnames.extend([
        f"{disease}_label",
        f"{disease}_score",
    ])

new_file = not OUTPUT.exists()

handle = open(
    OUTPUT,
    "a",
    encoding="utf-8",
    newline=""
)

writer = csv.DictWriter(
    handle,
    fieldnames=fieldnames
)

if new_file:
    writer.writeheader()
    handle.flush()

# ============================================================
# STREAM OFFICIAL NIH TEST PARTITION
# ============================================================

dataset = load_dataset(
    "timm/nih-chest-xray-14",
    split="test",
    streaming=True
)

processed_this_run = 0
seen = 0

try:

    for example in dataset:

        seen += 1

        image_id = str(
            example["image_id"]
        )

        if image_id in completed_ids:
            continue

        image = example["image"].convert("RGB")

        tensor = (
            transform(image)
            .unsqueeze(0)
            .to(device)
        )

        with torch.inference_mode():

            logits = model(tensor)

            scores = (
                torch.sigmoid(logits)
                .squeeze(0)
                .cpu()
                .numpy()
            )

        score_by_class = dict(
            zip(CLASSES, scores)
        )

        labels = set(
            example["label_names"]
        )

        row = {
            "image_id": image_id,
            "patient_id":
                int(example["patient_id"]),
            "view_position":
                str(example["view_position"]),
            "nih_label_names":
                "|".join(sorted(labels)),
        }

        for disease, nih_label in (
            DIRECT_MAPPING.items()
        ):

            row[f"{disease}_label"] = int(
                nih_label in labels
            )

            row[f"{disease}_score"] = float(
                score_by_class[disease]
            )

        writer.writerow(row)

        processed_this_run += 1

        # Frequent flush makes interruption safe.
        if processed_this_run % 25 == 0:
            handle.flush()

        if processed_this_run % 250 == 0:

            print(
                f"New predictions: "
                f"{processed_this_run} | "
                f"stream position: {seen}/{EXPECTED_IMAGES}",
                flush=True
            )

finally:

    handle.flush()
    handle.close()

# ============================================================
# VERIFY FINAL POPULATION
# ============================================================

import pandas as pd

result = pd.read_csv(OUTPUT)

if result["image_id"].duplicated().any():
    raise ValueError(
        "Duplicate NIH predictions detected."
    )

print("\n" + "=" * 80)
print("NIH INFERENCE STATUS")
print("=" * 80)
print("Saved predictions:", len(result))
print(
    "Patients:",
    result["patient_id"].nunique()
)

if len(result) == EXPECTED_IMAGES:
    print("FULL NIH TEST INFERENCE COMPLETE")
else:
    print(
        "PARTIAL RUN — rerun the same command "
        "to resume."
    )

print("\nNo NIH model training was performed.")
print("No NIH threshold optimization was performed.")

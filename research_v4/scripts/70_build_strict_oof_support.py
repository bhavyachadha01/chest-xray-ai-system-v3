from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(".")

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

OOF_FILE = (
    ROOT /
    "research_v4/caption/oof_guidance/final/"
    "oof_classifier_guidance.csv"
)

THRESHOLD_FILE = (
    ROOT /
    "research_v4/results/"
    "aligned_guidance_thresholds.json"
)

OUTPUT = (
    ROOT /
    "research_v4/caption/oof_guidance/final/"
    "oof_classifier_guidance_supported.csv"
)

print("=" * 80)
print("STRICT OOF TRAINING SUPPORT MASK BUILDER")
print("=" * 80)

oof = pd.read_csv(OOF_FILE)

with open(
    THRESHOLD_FILE,
    encoding="utf-8"
) as f:
    config = json.load(f)

thresholds = config["thresholds"]

if len(oof) != 3257:
    raise ValueError(
        f"Expected 3257 OOF images, got {len(oof)}"
    )

if oof["image_id"].duplicated().any():
    raise ValueError("Duplicate OOF image IDs.")

for disease in CLASSES:

    score_col = f"{disease}_score"
    support_col = f"{disease}_support"

    if score_col not in oof.columns:
        raise ValueError(
            f"Missing OOF score: {score_col}"
        )

    scores = oof[score_col].to_numpy(
        dtype=float
    )

    if not np.isfinite(scores).all():
        raise ValueError(
            f"Non-finite scores: {disease}"
        )

    if ((scores < 0) | (scores > 1)).any():
        raise ValueError(
            f"Invalid probabilities: {disease}"
        )

    threshold = thresholds[disease]

    if threshold is None:

        # Insufficient validation support:
        # abstain for every training image.
        oof[support_col] = 0

    else:

        oof[support_col] = (
            scores >= float(threshold)
        ).astype(int)

oof.to_csv(
    OUTPUT,
    index=False
)

print("Images:", len(oof))
print(
    "Studies:",
    oof["report_file"].nunique()
)

print("\nSUPPORT COUNTS")

for disease in CLASSES:

    print(
        f"{disease:20s}: "
        f"{int(oof[f'{disease}_support'].sum())}"
    )

print("\nSaved:")
print(OUTPUT)

print("\nIMPORTANT:")
print("OOF classifier scores were not changed.")
print("Support masks use aligned-validation thresholds.")
print("Pneumothorax/nodule remain abstained if threshold=None.")
print("Ground-truth training labels were NOT used to create support masks.")
print("Test set was NOT accessed.")

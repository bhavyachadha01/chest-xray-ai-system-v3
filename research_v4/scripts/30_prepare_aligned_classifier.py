from pathlib import Path
import pandas as pd
import numpy as np
import json

# ============================================================
# TASK 21.4 — PREPARE ALIGNED CLASSIFIER DATA
# ============================================================

INPUT = Path("research_v4/caption/aligned_v2")
OUTPUT = Path("research_v4/caption/aligned_classifier")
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

splits = {}
summary = []

print("=" * 80)
print("TASK 21.4 — ALIGNED CLASSIFIER PREPARATION")
print("=" * 80)

# ============================================================
# LOAD AND VALIDATE SPLITS
# ============================================================

for split in ["train", "val", "test"]:

    path = INPUT / f"classifier_aligned_{split}.csv"

    if not path.exists():
        raise FileNotFoundError(
            f"Missing aligned dataset: {path}"
        )

    df = pd.read_csv(path)

    required = ["image_id", "report_file"] + CLASSES

    missing = [
        column for column in required
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"{split}: missing columns {missing}"
        )

    df["image_id"] = (
        df["image_id"]
        .astype(str)
        .str.strip()
    )

    df["report_file"] = (
        df["report_file"]
        .astype(str)
        .str.strip()
    )

    if df["image_id"].duplicated().any():
        raise ValueError(
            f"{split}: duplicate image IDs detected"
        )

    # Verify binary labels
    labels = df[CLASSES].to_numpy()

    if not np.isin(labels, [0, 1]).all():
        raise ValueError(
            f"{split}: non-binary labels detected"
        )

    # Number of positive labels per image
    df["positive_label_count"] = (
        df[CLASSES].sum(axis=1)
    )

    df["has_positive_label"] = (
        df["positive_label_count"] > 0
    ).astype(int)

    splits[split] = df

    positives = {
        disease: int(df[disease].sum())
        for disease in CLASSES
    }

    summary.append({
        "split": split,
        "images": len(df),
        "studies": df["report_file"].nunique(),
        "positive_images": int(
            df["has_positive_label"].sum()
        ),
        "all_zero_images": int(
            (df["has_positive_label"] == 0).sum()
        )
    })

    print(f"\nSPLIT: {split}")
    print("Images:", len(df))
    print(
        "Studies:",
        df["report_file"].nunique()
    )

    print("\nPositive class counts:")

    for disease in CLASSES:
        print(
            f"{disease:20s}",
            positives[disease]
        )

# ============================================================
# CROSS-SPLIT LEAKAGE CHECK
# ============================================================

print("\n" + "=" * 80)
print("CROSS-SPLIT LEAKAGE CHECK")
print("=" * 80)

pairs = [
    ("train", "val"),
    ("train", "test"),
    ("val", "test")
]

for a, b in pairs:

    for column in [
        "image_id",
        "report_file"
    ]:

        overlap = (
            set(splits[a][column])
            & set(splits[b][column])
        )

        print(
            f"{a}/{b} {column} overlap:",
            len(overlap)
        )

        if overlap:
            raise ValueError(
                f"Leakage detected: "
                f"{a}/{b} {column}"
            )

# ============================================================
# TRAINING-ONLY CLASS STATISTICS
# ============================================================

train = splits["train"]

positive_counts = (
    train[CLASSES]
    .sum(axis=0)
    .astype(int)
)

negative_counts = (
    len(train) - positive_counts
)

# Standard pos_weight for BCEWithLogitsLoss
pos_weights = (
    negative_counts /
    positive_counts.clip(lower=1)
)

# Preserve same maximum used in earlier classifier work
pos_weights = pos_weights.clip(upper=30.0)

class_stats = pd.DataFrame({
    "finding": CLASSES,
    "positive_count": [
        int(positive_counts[c])
        for c in CLASSES
    ],
    "negative_count": [
        int(negative_counts[c])
        for c in CLASSES
    ],
    "positive_frequency": [
        float(positive_counts[c] / len(train))
        for c in CLASSES
    ],
    "pos_weight": [
        float(pos_weights[c])
        for c in CLASSES
    ]
})

class_stats.to_csv(
    OUTPUT / "training_class_statistics.csv",
    index=False
)

# ============================================================
# SAVE CLEAN ALIGNED SPLITS
# ============================================================

for split, df in splits.items():

    output_path = (
        OUTPUT /
        f"aligned_classifier_{split}.csv"
    )

    df.to_csv(
        output_path,
        index=False
    )

# ============================================================
# SAVE CONFIGURATION
# ============================================================

config = {
    "task": "aligned_classifier",
    "class_order": CLASSES,

    "train_images": len(
        splits["train"]
    ),

    "val_images": len(
        splits["val"]
    ),

    "test_images": len(
        splits["test"]
    ),

    "train_studies": int(
        splits["train"][
            "report_file"
        ].nunique()
    ),

    "val_studies": int(
        splits["val"][
            "report_file"
        ].nunique()
    ),

    "test_studies": int(
        splits["test"][
            "report_file"
        ].nunique()
    ),

    "pos_weight_cap": 30.0,

    "split_protocol":
        "original caption study-level partitions",

    "annotation_source":
        "original compatible classifier annotations",

    "patient_level_independence_verified":
        False,

    "all_zero_means_clinically_normal":
        False,

    "test_set_fresh":
        False
}

with open(
    OUTPUT / "aligned_classifier_config.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        config,
        f,
        indent=2
    )

# ============================================================
# SUMMARY
# ============================================================

summary_df = pd.DataFrame(summary)

summary_df.to_csv(
    OUTPUT / "aligned_classifier_summary.csv",
    index=False
)

print("\n" + "=" * 80)
print("ALIGNED CLASSIFIER SUMMARY")
print("=" * 80)

print(
    summary_df.to_string(
        index=False
    )
)

print("\nTRAINING CLASS STATISTICS")
print("=" * 80)

print(
    class_stats.to_string(
        index=False
    )
)

# ============================================================
# SUPPORT WARNINGS
# ============================================================

print("\nCLASS SUPPORT WARNINGS")
print("=" * 80)

for split, df in splits.items():

    for disease in CLASSES:

        positives = int(
            df[disease].sum()
        )

        if positives < 10:

            print(
                f"LOW SUPPORT: "
                f"{split} | "
                f"{disease} | "
                f"{positives} positives"
            )

print("\nFILES CREATED:")

for path in sorted(
    OUTPUT.glob("*")
):
    print(path)

print("\nTASK 21.4 PREPARATION COMPLETE")

print("\nIMPORTANT:")
print(
    "No classifier training was started."
)
print(
    "Ground-truth labels must never be supplied "
    "as guidance during transformer inference."
)
print(
    "Training-set guidance will require "
    "study-grouped out-of-fold predictions."
)
print(
    "Validation/test guidance must come from "
    "a classifier trained without those studies."
)
print(
    "Patient-level independence remains unverified."
)
print(
    "Previously examined test data is not a fresh test set."
)

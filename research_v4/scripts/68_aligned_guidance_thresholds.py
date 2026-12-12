from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

ROOT = Path(".")
RESULTS = ROOT / "research_v4/results/training"
GUIDED = ROOT / "research_v4/caption/guided_v2"

GUIDED.mkdir(parents=True, exist_ok=True)

NAME = "aligned_resnet50_weighted_bce_standard_seed42_ep5"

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

labels = np.load(
    RESULTS / f"{NAME}_val_labels.npy"
)

scores = np.load(
    RESULTS / f"{NAME}_val_probabilities.npy"
)

ids = pd.read_csv(
    RESULTS / f"{NAME}_val_image_ids.csv"
)

guidance = pd.read_csv(
    GUIDED / "aligned_val_guidance.csv"
)

if labels.shape != (411, 8):
    raise ValueError(f"Unexpected labels shape: {labels.shape}")

if scores.shape != (411, 8):
    raise ValueError(f"Unexpected scores shape: {scores.shape}")

if len(ids) != 411 or len(guidance) != 411:
    raise ValueError("Validation population mismatch.")

if not np.array_equal(
    ids["image_id"].astype(str).to_numpy(),
    guidance["image_id"].astype(str).to_numpy()
):
    raise ValueError("Guidance/image order mismatch.")

thresholds = {}
rows = []

print("=" * 80)
print("ALIGNED VALIDATION-ONLY THRESHOLD OPTIMIZATION")
print("=" * 80)

for i, disease in enumerate(CLASSES):

    y = labels[:, i].astype(int)
    p = scores[:, i]

    positives = int(y.sum())
    negatives = int(len(y) - positives)

    # Insufficient support -> abstain.
    if positives < 10:

        thresholds[disease] = None

        rows.append({
            "finding": disease,
            "positive_samples": positives,
            "negative_samples": negatives,
            "threshold": np.nan,
            "validation_f1": np.nan,
            "status": "ABSTAIN_INSUFFICIENT_SUPPORT"
        })

        print(
            f"{disease:20s} "
            f"positives={positives:3d} -> ABSTAIN"
        )

        continue

    candidates = np.unique(
        np.concatenate([
            np.linspace(0.01, 0.99, 99),
            p
        ])
    )

    best_threshold = None
    best_f1 = -1.0

    for threshold in candidates:

        pred = (
            p >= threshold
        ).astype(int)

        score = f1_score(
            y,
            pred,
            zero_division=0
        )

        if score > best_f1:

            best_f1 = score
            best_threshold = float(threshold)

    thresholds[disease] = best_threshold

    rows.append({
        "finding": disease,
        "positive_samples": positives,
        "negative_samples": negatives,
        "threshold": best_threshold,
        "validation_f1": best_f1,
        "status": "VALIDATION_MAX_F1"
    })

    print(
        f"{disease:20s} "
        f"positives={positives:3d} "
        f"threshold={best_threshold:.6f} "
        f"F1={best_f1:.4f}"
    )

# ============================================================
# SAVE THRESHOLDS
# ============================================================

config = {
    "model": NAME,
    "population": "aligned_validation",
    "images": 411,
    "studies": int(ids["report_file"].nunique()),
    "selection_method": "validation_maximum_f1",
    "minimum_positive_support": 10,
    "thresholds": thresholds,
    "test_data_accessed": False,
    "clinically_validated_thresholds": False
}

with open(
    ROOT /
    "research_v4/results/aligned_guidance_thresholds.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        config,
        f,
        indent=2
    )

pd.DataFrame(rows).to_csv(
    ROOT /
    "research_v4/results/aligned_guidance_threshold_summary.csv",
    index=False
)

# ============================================================
# CREATE VALIDATION SUPPORT MASKS
# ============================================================

output = guidance.copy()

for disease in CLASSES:

    score_col = f"{disease}_score"
    support_col = f"{disease}_support"

    threshold = thresholds[disease]

    if threshold is None:

        output[support_col] = 0

    else:

        output[support_col] = (
            output[score_col].astype(float)
            >= threshold
        ).astype(int)

output.to_csv(
    GUIDED /
    "aligned_val_guidance_supported.csv",
    index=False
)

print("\n" + "=" * 80)
print("COMPLETE")
print("=" * 80)

print("Images:", len(output))
print("Studies:", ids["report_file"].nunique())

print("\nSupport-positive counts:")

for disease in CLASSES:
    print(
        f"{disease:20s}: "
        f"{int(output[f'{disease}_support'].sum())}"
    )

print("\nSaved:")
print("research_v4/results/aligned_guidance_thresholds.json")
print("research_v4/results/aligned_guidance_threshold_summary.csv")
print("research_v4/caption/guided_v2/aligned_val_guidance_supported.csv")

print("\nTest set was NOT accessed.")
print("Thresholds are experimental validation-derived operating points.")
print("Unsupported low-support classes use abstention.")

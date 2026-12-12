from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.metrics import (
    brier_score_loss,
    log_loss
)

ROOT = Path(".")
INPUT = ROOT / "research_v4/results/training"
OUTPUT = ROOT / "research_v4/results/final_calibration"

OUTPUT.mkdir(parents=True, exist_ok=True)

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

y = np.load(
    INPUT / f"{NAME}_val_labels.npy"
).astype(int)

p = np.load(
    INPUT / f"{NAME}_val_probabilities.npy"
).astype(float)

ids = pd.read_csv(
    INPUT / f"{NAME}_val_image_ids.csv"
)

if y.shape != (411, 8):
    raise ValueError(f"Labels: {y.shape}")

if p.shape != (411, 8):
    raise ValueError(f"Probabilities: {p.shape}")

if len(ids) != 411:
    raise ValueError("Expected 411 IDs.")

if not np.isfinite(p).all():
    raise ValueError("Non-finite probabilities.")

if ((p < 0) | (p > 1)).any():
    raise ValueError("Probabilities outside [0,1].")


def ece(labels, probabilities, bins=10):

    edges = np.linspace(0, 1, bins + 1)

    total = len(labels)
    result = 0.0

    for i in range(bins):

        lower = edges[i]
        upper = edges[i + 1]

        if i == bins - 1:
            mask = (
                (probabilities >= lower)
                & (probabilities <= upper)
            )
        else:
            mask = (
                (probabilities >= lower)
                & (probabilities < upper)
            )

        count = int(mask.sum())

        if count == 0:
            continue

        confidence = float(
            probabilities[mask].mean()
        )

        frequency = float(
            labels[mask].mean()
        )

        result += (
            count / total
        ) * abs(confidence - frequency)

    return float(result)


rows = []

for i, disease in enumerate(CLASSES):

    labels = y[:, i]
    probabilities = p[:, i]

    positives = int(labels.sum())

    brier = brier_score_loss(
        labels,
        probabilities
    )

    class_ece = ece(
        labels,
        probabilities,
        bins=10
    )

    clipped = np.clip(
        probabilities,
        1e-7,
        1 - 1e-7
    )

    nll = log_loss(
        labels,
        clipped,
        labels=[0, 1]
    )

    rows.append({
        "finding": disease,
        "positive_samples": positives,
        "negative_samples": int(
            len(labels) - positives
        ),
        "prevalence": float(labels.mean()),
        "mean_probability": float(
            probabilities.mean()
        ),
        "brier_score": float(brier),
        "ECE": float(class_ece),
        "NLL": float(nll)
    })

table = pd.DataFrame(rows)

summary = pd.DataFrame([{
    "model": NAME,
    "validation_images": len(y),
    "validation_studies":
        ids["report_file"].nunique(),
    "macro_brier":
        table["brier_score"].mean(),
    "macro_ECE":
        table["ECE"].mean(),
    "macro_NLL":
        table["NLL"].mean(),
    "bins": 10,
    "test_accessed": False
}])

table.to_csv(
    OUTPUT /
    "aligned_resnet50_validation_calibration_per_class.csv",
    index=False
)

summary.to_csv(
    OUTPUT /
    "aligned_resnet50_validation_calibration_summary.csv",
    index=False
)

print("=" * 80)
print("FINAL ALIGNED RESNET50 CALIBRATION ANALYSIS")
print("=" * 80)

print("\nPER CLASS")
print(table.to_string(index=False))

print("\nSUMMARY")
print(summary.to_string(index=False))

print("\nSaved:")
print(OUTPUT)

print("\nValidation population: 411 images.")
print("Test set was NOT accessed.")
print("No calibration model was fitted.")
print("These are validation calibration diagnostics.")

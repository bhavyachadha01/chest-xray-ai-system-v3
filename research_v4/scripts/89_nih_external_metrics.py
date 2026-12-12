from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score
)

ROOT = Path("research_v4/results/nih_external")
INPUT = ROOT / "nih_full_test_predictions.csv"

df = pd.read_csv(INPUT)

EXPECTED = 25596

if len(df) != EXPECTED:
    raise ValueError(
        f"Expected {EXPECTED} images, got {len(df)}"
    )

if df["image_id"].duplicated().any():
    raise ValueError("Duplicate image IDs.")

DISEASES = [
    "atelectasis",
    "cardiomegaly",
    "emphysema",
    "pleural_effusion",
    "nodule",
    "pneumothorax",
]

# ============================================================
# POINT ESTIMATES
# ============================================================

rows = []

for disease in DISEASES:

    y = df[f"{disease}_label"].to_numpy(
        dtype=int
    )

    p = df[f"{disease}_score"].to_numpy(
        dtype=float
    )

    if len(np.unique(y)) != 2:
        raise ValueError(
            f"{disease}: only one label class."
        )

    rows.append({
        "finding": disease,
        "images": len(y),
        "positives": int(y.sum()),
        "prevalence": float(y.mean()),
        "AUROC": roc_auc_score(y, p),
        "average_precision":
            average_precision_score(y, p)
    })

per_class = pd.DataFrame(rows)

macro_auc = per_class["AUROC"].mean()
macro_ap = per_class[
    "average_precision"
].mean()

# ============================================================
# PATIENT-LEVEL BOOTSTRAP
# ============================================================

patients = (
    df["patient_id"]
    .drop_duplicates()
    .to_numpy(copy=True)
)

rng = np.random.default_rng(42)

REPETITIONS = 2000

boot_rows = []

patient_groups = {
    patient:
        np.where(
            df["patient_id"].to_numpy()
            == patient
        )[0]
    for patient in patients
}

for repetition in range(REPETITIONS):

    sampled = rng.choice(
        patients,
        size=len(patients),
        replace=True
    )

    indices = np.concatenate([
        patient_groups[p]
        for p in sampled
    ])

    aucs = []
    aps = []

    for disease in DISEASES:

        y = df[
            f"{disease}_label"
        ].to_numpy(dtype=int)[indices]

        p = df[
            f"{disease}_score"
        ].to_numpy(dtype=float)[indices]

        if len(np.unique(y)) < 2:
            continue

        aucs.append(
            roc_auc_score(y, p)
        )

        aps.append(
            average_precision_score(y, p)
        )

    boot_rows.append({
        "macro_AUROC": np.mean(aucs),
        "macro_AP": np.mean(aps)
    })

    if (repetition + 1) % 250 == 0:
        print(
            f"Bootstrap "
            f"{repetition + 1}/{REPETITIONS}",
            flush=True
        )

boot = pd.DataFrame(boot_rows)

summary = pd.DataFrame([
    {
        "metric": "macro_AUROC",
        "point_estimate": macro_auc,
        "ci_2.5":
            boot["macro_AUROC"].quantile(0.025),
        "ci_97.5":
            boot["macro_AUROC"].quantile(0.975),
        "bootstrap_unit": "patient",
        "bootstrap_repetitions": REPETITIONS
    },
    {
        "metric": "macro_AP",
        "point_estimate": macro_ap,
        "ci_2.5":
            boot["macro_AP"].quantile(0.025),
        "ci_97.5":
            boot["macro_AP"].quantile(0.975),
        "bootstrap_unit": "patient",
        "bootstrap_repetitions": REPETITIONS
    }
])

per_class.to_csv(
    ROOT / "nih_external_per_class_metrics.csv",
    index=False
)

boot.to_csv(
    ROOT / "nih_external_patient_bootstrap_samples.csv",
    index=False
)

summary.to_csv(
    ROOT / "nih_external_summary.csv",
    index=False
)

print("\n" + "=" * 90)
print("FULL NIH EXTERNAL VALIDATION")
print("=" * 90)

print("Images:", len(df))
print(
    "Patients:",
    df["patient_id"].nunique()
)

print("\nPER-CLASS RESULTS")
print(
    per_class.to_string(index=False)
)

print("\nPRIMARY EXTERNAL RESULTS")
print(
    summary.to_string(index=False)
)

print("\nIMPORTANT:")
print(
    "Primary macro metrics use six direct NIH mappings only."
)
print(
    "Opacity and scarring excluded from primary external metric."
)
print(
    "No NIH training or threshold optimization was performed."
)

from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.metrics import (
    average_precision_score,
    roc_auc_score
)

ROOT = Path(".")
INPUT = ROOT / "research_v4/results/training"
OUTPUT = ROOT / "research_v4/results/final_statistics"

OUTPUT.mkdir(parents=True, exist_ok=True)

NAME = "aligned_resnet50_weighted_bce_standard_seed42_ep5"

y = np.load(
    INPUT / f"{NAME}_val_labels.npy"
).astype(int)

p = np.load(
    INPUT / f"{NAME}_val_probabilities.npy"
)

ids = pd.read_csv(
    INPUT / f"{NAME}_val_image_ids.csv"
)

if y.shape != (411, 8):
    raise ValueError(y.shape)

if p.shape != (411, 8):
    raise ValueError(p.shape)

if len(ids) != 411:
    raise ValueError(len(ids))

studies = ids["report_file"].astype(str).to_numpy()

unique_studies = np.unique(studies)

rng = np.random.default_rng(42)

repetitions = 2000

records = []

for repetition in range(repetitions):

    sampled = rng.choice(
        unique_studies,
        size=len(unique_studies),
        replace=True
    )

    indices = []

    for study in sampled:

        indices.extend(
            np.where(studies == study)[0].tolist()
        )

    indices = np.asarray(indices)

    yy = y[indices]
    pp = p[indices]

    aps = []
    aucs = []

    for c in range(8):

        labels = yy[:, c]

        if len(np.unique(labels)) < 2:
            continue

        aps.append(
            average_precision_score(
                labels,
                pp[:, c]
            )
        )

        aucs.append(
            roc_auc_score(
                labels,
                pp[:, c]
            )
        )

    if aps and aucs:

        records.append({
            "macro_AP": np.mean(aps),
            "macro_AUROC": np.mean(aucs)
        })

boot = pd.DataFrame(records)

summary = []

for metric in [
    "macro_AP",
    "macro_AUROC"
]:

    values = boot[metric].to_numpy()

    summary.append({
        "metric": metric,
        "point_estimate": (
            np.mean([
                average_precision_score(
                    y[:, c],
                    p[:, c]
                )
                for c in range(8)
                if len(np.unique(y[:, c])) == 2
            ])
            if metric == "macro_AP"
            else
            np.mean([
                roc_auc_score(
                    y[:, c],
                    p[:, c]
                )
                for c in range(8)
                if len(np.unique(y[:, c])) == 2
            ])
        ),
        "bootstrap_mean": values.mean(),
        "ci_2.5": np.percentile(values, 2.5),
        "ci_97.5": np.percentile(values, 97.5),
        "valid_repetitions": len(values)
    })

summary = pd.DataFrame(summary)

boot.to_csv(
    OUTPUT /
    "aligned_resnet50_validation_bootstrap_samples.csv",
    index=False
)

summary.to_csv(
    OUTPUT /
    "aligned_resnet50_validation_bootstrap_summary.csv",
    index=False
)

print("=" * 80)
print("ALIGNED RESNET50 STUDY-LEVEL BOOTSTRAP")
print("=" * 80)

print("Images:", len(y))
print("Studies:", len(unique_studies))
print("Repetitions:", repetitions)

print("\nRESULTS")
print(summary.to_string(index=False))

print("\nValidation data only.")
print("Resampling unit: report_file/study.")
print("Patient-level independence remains unverified.")
print("Test set was NOT accessed.")

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path("research_v4/results/evaluation")
OUT = Path("research_v4/results/statistical_comparison")
OUT.mkdir(parents=True, exist_ok=True)

A = "densenet121_focal_standard_seed42_ep5"
B = "densenet121_weighted_bce_standard_seed42_ep5"

N_BOOT = 2000
SEED = 42

print("=" * 80)
print("PAIRED STUDY-LEVEL BOOTSTRAP")
print("=" * 80)

labels_a = np.load(ROOT / f"{A}_val_labels.npy")
labels_b = np.load(ROOT / f"{B}_val_labels.npy")

probs_a = np.load(ROOT / f"{A}_val_probabilities.npy")
probs_b = np.load(ROOT / f"{B}_val_probabilities.npy")

ids_a = pd.read_csv(ROOT / f"{A}_val_image_ids.csv")
ids_b = pd.read_csv(ROOT / f"{B}_val_image_ids.csv")

# ============================================================
# VERIFY EXACT MATCHED POPULATION
# ============================================================

if labels_a.shape != labels_b.shape:
    raise ValueError("Label shapes differ.")

if probs_a.shape != probs_b.shape:
    raise ValueError("Probability shapes differ.")

if not np.array_equal(labels_a, labels_b):
    raise ValueError("Ground-truth arrays differ.")

for column in ["image_id", "report_file"]:

    a = ids_a[column].astype(str).to_numpy()
    b = ids_b[column].astype(str).to_numpy()

    if not np.array_equal(a, b):
        raise ValueError(
            f"Population/order differs for {column}."
        )

if len(ids_a) != len(labels_a):
    raise ValueError(
        "Identifier/label length mismatch."
    )

print("Matched images:", len(ids_a))
print(
    "Matched studies:",
    ids_a["report_file"]
    .astype(str)
    .nunique()
)

# ============================================================
# METRIC FUNCTION
# ============================================================

def macro_metrics(labels, probabilities):

    aps = []
    aucs = []

    for index in range(
        labels.shape[1]
    ):

        y = labels[:, index]
        p = probabilities[:, index]

        if len(np.unique(y)) < 2:
            continue

        aps.append(
            average_precision_score(
                y,
                p
            )
        )

        aucs.append(
            roc_auc_score(
                y,
                p
            )
        )

    return (
        float(np.mean(aps))
        if aps else np.nan,

        float(np.mean(aucs))
        if aucs else np.nan
    )

# ============================================================
# POINT ESTIMATES
# ============================================================

a_ap, a_auc = macro_metrics(
    labels_a,
    probs_a
)

b_ap, b_auc = macro_metrics(
    labels_b,
    probs_b
)

print("\nPOINT ESTIMATES")
print(
    f"Focal        AP={a_ap:.6f} "
    f"AUROC={a_auc:.6f}"
)
print(
    f"Weighted BCE AP={b_ap:.6f} "
    f"AUROC={b_auc:.6f}"
)

# ============================================================
# STUDY-LEVEL BOOTSTRAP
# ============================================================

studies = (
    ids_a["report_file"]
    .astype(str)
    .to_numpy()
)

unique_studies = np.unique(
    studies
)

study_indices = {
    study:
        np.where(
            studies == study
        )[0]
    for study in unique_studies
}

rng = np.random.default_rng(
    SEED
)

records = []

for repetition in range(
    N_BOOT
):

    sampled_studies = rng.choice(
        unique_studies,
        size=len(unique_studies),
        replace=True
    )

    indices = np.concatenate([
        study_indices[study]
        for study in sampled_studies
    ])

    y = labels_a[indices]

    focal_ap, focal_auc = (
        macro_metrics(
            y,
            probs_a[indices]
        )
    )

    weighted_ap, weighted_auc = (
        macro_metrics(
            y,
            probs_b[indices]
        )
    )

    records.append({
        "repetition":
            repetition + 1,

        "focal_macro_AP":
            focal_ap,

        "weighted_bce_macro_AP":
            weighted_ap,

        "delta_AP":
            focal_ap - weighted_ap,

        "focal_macro_AUROC":
            focal_auc,

        "weighted_bce_macro_AUROC":
            weighted_auc,

        "delta_AUROC":
            focal_auc - weighted_auc
    })

boot = pd.DataFrame(
    records
)

boot.to_csv(
    OUT /
    "focal_vs_weighted_bce_bootstrap.csv",
    index=False
)

# ============================================================
# SUMMARY
# ============================================================

summary_rows = []

for metric, column in [
    ("macro_AP", "delta_AP"),
    ("macro_AUROC", "delta_AUROC")
]:

    values = (
        boot[column]
        .dropna()
        .to_numpy()
    )

    low, high = np.percentile(
        values,
        [2.5, 97.5]
    )

    p = min(
        1.0,
        2 * min(
            np.mean(values <= 0),
            np.mean(values >= 0)
        )
    )

    summary_rows.append({
        "comparison":
            "focal_minus_weighted_bce",

        "metric":
            metric,

        "bootstrap_repetitions":
            N_BOOT,

        "valid_repetitions":
            len(values),

        "mean_delta":
            float(np.mean(values)),

        "median_delta":
            float(np.median(values)),

        "ci_2.5":
            float(low),

        "ci_97.5":
            float(high),

        "bootstrap_two_sided_p":
            float(p)
    })

summary = pd.DataFrame(
    summary_rows
)

summary.to_csv(
    OUT /
    "focal_vs_weighted_bce_summary.csv",
    index=False
)

print("\n" + "=" * 80)
print("PAIRED BOOTSTRAP RESULTS")
print("=" * 80)

print(
    summary.to_string(
        index=False
    )
)

print("\nPositive delta = Focal better.")
print(
    "A 95% CI containing zero means "
    "the difference is not clearly separated "
    "under this bootstrap analysis."
)

print("\nSaved:")
print(
    OUT /
    "focal_vs_weighted_bce_bootstrap.csv"
)
print(
    OUT /
    "focal_vs_weighted_bce_summary.csv"
)

print("\nValidation data only.")
print("Test set was not accessed.")
print(
    "Resampling unit: report_file/study."
)
print(
    "Patient-level independence remains unverified."
)
print("No neural-network training was performed.")

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from sklearn.metrics import brier_score_loss
from sklearn.calibration import calibration_curve

# ==========================================
# PATHS
# ==========================================

ROOT = Path.cwd()

INPUT = ROOT / "results/v3"
OUTPUT = ROOT / "research_v4/results"
FIGURES = ROOT / "research_v4/figures"

OUTPUT.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)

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

N_BINS = 10

# ==========================================
# LOAD VALIDATION ARRAYS
# ==========================================

y_true = np.load(
    INPUT / "classifier_v3_val_labels.npy",
    allow_pickle=False
)

y_prob = np.load(
    INPUT / "classifier_v3_val_probabilities.npy",
    allow_pickle=False
)

assert y_true.shape == y_prob.shape
assert y_true.ndim == 2
assert y_true.shape[1] == len(CLASSES)
assert len(y_true) > 0
assert np.isin(y_true, [0, 1]).all()
assert np.isfinite(y_prob).all()
assert ((y_prob >= 0) & (y_prob <= 1)).all()

print("=" * 65)
print("V3 VALIDATION CALIBRATION ANALYSIS")
print("=" * 65)

print("Validation images:", len(y_true))
print("Labels shape:", y_true.shape)
print("Probabilities shape:", y_prob.shape)

# ==========================================
# EXPECTED CALIBRATION ERROR
# ==========================================

def calculate_ece(labels, probabilities, n_bins=10):

    edges = np.linspace(0, 1, n_bins + 1)

    ece = 0.0
    records = []

    for i in range(n_bins):

        lower = edges[i]
        upper = edges[i + 1]

        if i == n_bins - 1:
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

        mean_probability = probabilities[mask].mean()

        observed_frequency = labels[mask].mean()

        gap = abs(
            mean_probability - observed_frequency
        )

        ece += (
            count / len(labels)
        ) * gap

        records.append({
            "bin_lower": lower,
            "bin_upper": upper,
            "sample_count": count,
            "mean_probability": mean_probability,
            "observed_frequency": observed_frequency,
            "calibration_gap": gap
        })

    return float(ece), records


# ==========================================
# PER-CLASS ANALYSIS
# ==========================================

rows = []
bin_rows = []

fig, axes = plt.subplots(
    2,
    4,
    figsize=(18, 9)
)

for i, disease in enumerate(CLASSES):

    labels = y_true[:, i]
    probabilities = y_prob[:, i]

    brier = brier_score_loss(
        labels,
        probabilities
    )

    ece, records = calculate_ece(
        labels,
        probabilities,
        N_BINS
    )

    prevalence = float(labels.mean())

    rows.append({
        "finding": disease,
        "validation_images": len(labels),
        "positive_samples": int(labels.sum()),
        "observed_prevalence": prevalence,
        "mean_model_score": probabilities.mean(),
        "brier_score": brier,
        "ECE": ece
    })

    for record in records:

        record["finding"] = disease

        bin_rows.append(record)

    observed, predicted = calibration_curve(
        labels,
        probabilities,
        n_bins=N_BINS,
        strategy="uniform"
    )

    ax = axes.flat[i]

    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Perfect calibration"
    )

    ax.plot(
        predicted,
        observed,
        marker="o",
        linewidth=2,
        label="V3"
    )

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    ax.set_title(
        disease.replace("_", " ").title()
        + f"\nECE={ece:.3f}, Brier={brier:.3f}"
    )

    ax.set_xlabel("Mean predicted score")
    ax.set_ylabel("Observed positive frequency")

    ax.grid(alpha=0.2)

    if i == 0:
        ax.legend(fontsize=8)

# ==========================================
# SAVE RELIABILITY DIAGRAMS
# ==========================================

fig.suptitle(
    "Classifier V3: Validation Reliability Diagrams",
    fontsize=17
)

fig.tight_layout()

fig.savefig(
    FIGURES / "v3_reliability_diagrams.png",
    dpi=300,
    bbox_inches="tight"
)

fig.savefig(
    FIGURES / "v3_reliability_diagrams.pdf",
    bbox_inches="tight"
)

plt.close(fig)

# ==========================================
# SAVE METRICS
# ==========================================

metrics = pd.DataFrame(rows)

metrics.to_csv(
    OUTPUT / "v3_calibration_metrics.csv",
    index=False
)

pd.DataFrame(bin_rows).to_csv(
    OUTPUT / "v3_calibration_bins.csv",
    index=False
)

# ==========================================
# CALIBRATION COMPARISON FIGURE
# ==========================================

plot_data = metrics.set_index("finding")[
    ["brier_score", "ECE"]
]

ax = plot_data.plot(
    kind="bar",
    figsize=(12, 6)
)

ax.set_ylabel("Calibration error")

ax.set_title(
    "V3 Validation Calibration Error by Finding"
)

ax.tick_params(axis="x", rotation=30)

ax.grid(axis="y", alpha=0.2)

plt.tight_layout()

plt.savefig(
    FIGURES / "v3_calibration_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.savefig(
    FIGURES / "v3_calibration_comparison.pdf",
    bbox_inches="tight"
)

plt.close()

# ==========================================
# OVERALL METRICS
# ==========================================

summary = {
    "validation_images": len(y_true),
    "macro_brier_score": metrics["brier_score"].mean(),
    "macro_ECE": metrics["ECE"].mean(),
    "number_of_bins": N_BINS
}

pd.DataFrame([summary]).to_csv(
    OUTPUT / "v3_calibration_summary.csv",
    index=False
)

print("\nPER-CLASS CALIBRATION RESULTS")
print("=" * 65)

print(
    metrics.round(4).to_string(index=False)
)

print("\nOVERALL CALIBRATION")

for key, value in summary.items():
    print(f"{key}: {value:.4f}")

print("\nCALIBRATION ANALYSIS COMPLETE")

print("Results:", OUTPUT)
print("Figures:", FIGURES)

print(
    "\nNOTE: This analysis uses validation data "
    "and extracted dataset labels."
)

print(
    "It does not establish clinical calibration."
)

print(
    "Rare classes and small bin counts can make "
    "calibration estimates unstable."
)

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]

EVAL = ROOT / "research_v4" / "results" / "training"
FINAL = ROOT / "research_v4" / "results" / "FINAL_RESULTS"

FINAL.mkdir(parents=True, exist_ok=True)

MODEL = "aligned_resnet50_weighted_bce_standard_seed42_ep5"

LABEL_FILE = EVAL / f"{MODEL}_val_labels.npy"
PROB_FILE = EVAL / f"{MODEL}_val_probabilities.npy"

CALIBRATION_FILE = (
    FINAL / "classifier_validation_calibration.csv"
)

PNG = FINAL / "Figure_6_Validation_Reliability_Analysis.png"
PDF = FINAL / "Figure_6_Validation_Reliability_Analysis.pdf"

CLASSES = [
    "Atelectasis",
    "Cardiomegaly",
    "Emphysema",
    "Opacity",
    "Pneumothorax",
    "Pleural Effusion",
    "Nodule",
    "Scarring",
]

N_BINS = 10

# ============================================================
# LOAD ACTUAL VALIDATION OUTPUT
# ============================================================

y_true = np.load(LABEL_FILE)
y_prob = np.load(PROB_FILE)

cal = pd.read_csv(CALIBRATION_FILE).iloc[0]

print("Validation labels:", y_true.shape)
print("Validation probabilities:", y_prob.shape)

if y_true.shape != y_prob.shape:
    raise ValueError(
        f"Shape mismatch: {y_true.shape} vs {y_prob.shape}"
    )

if y_true.shape[1] != 8:
    raise ValueError(
        f"Expected 8 classes, got {y_true.shape}"
    )

if int(cal["validation_images"]) != y_true.shape[0]:
    raise ValueError(
        "Validation image count does not match calibration record."
    )

if str(cal["test_accessed"]).strip().lower() != "false":
    raise RuntimeError(
        "Calibration record indicates test access. "
        "Figure 6 must remain validation-only."
    )

macro_brier = float(cal["macro_brier"])
macro_ece = float(cal["macro_ECE"])
macro_nll = float(cal["macro_NLL"])

# ============================================================
# RELIABILITY FUNCTION
# ============================================================

def reliability_points(truth, probability, n_bins=10):

    edges = np.linspace(
        0.0,
        1.0,
        n_bins + 1
    )

    mean_pred = []
    observed = []
    counts = []

    for i in range(n_bins):

        low = edges[i]
        high = edges[i + 1]

        if i == n_bins - 1:
            mask = (
                (probability >= low)
                &
                (probability <= high)
            )
        else:
            mask = (
                (probability >= low)
                &
                (probability < high)
            )

        count = int(mask.sum())

        if count == 0:
            continue

        mean_pred.append(
            float(probability[mask].mean())
        )

        observed.append(
            float(truth[mask].mean())
        )

        counts.append(count)

    return (
        np.asarray(mean_pred),
        np.asarray(observed),
        np.asarray(counts)
    )

# ============================================================
# CREATE FIGURE
# ============================================================

fig, axes = plt.subplots(
    1,
    2,
    figsize=(15.5, 6.6)
)

ax_micro, ax_class = axes

# ============================================================
# PANEL A — POOLED / MICRO RELIABILITY
# ============================================================

micro_true = y_true.reshape(-1)
micro_prob = y_prob.reshape(-1)

x, y, counts = reliability_points(
    micro_true,
    micro_prob,
    N_BINS
)

ax_micro.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    linewidth=1.5,
    color="gray",
    label="Perfect calibration"
)

ax_micro.plot(
    x,
    y,
    marker="o",
    linewidth=2.2,
    label="Frozen ResNet50"
)

# Scale point size by bin support.
if len(counts):

    sizes = (
        35
        +
        120
        *
        counts
        /
        counts.max()
    )

    ax_micro.scatter(
        x,
        y,
        s=sizes,
        alpha=0.55
    )

ax_micro.set_xlim(0, 1)
ax_micro.set_ylim(0, 1)

ax_micro.set_xlabel(
    "Mean Predicted Score",
    fontsize=11
)

ax_micro.set_ylabel(
    "Observed Positive Frequency",
    fontsize=11
)

ax_micro.set_title(
    "(a) Pooled reliability",
    fontsize=12,
    fontweight="bold"
)

ax_micro.grid(
    alpha=0.18
)

ax_micro.legend(
    loc="upper left",
    fontsize=9
)

ax_micro.text(
    0.97,
    0.05,
    (
        f"Validation images = {y_true.shape[0]}\n"
        f"Studies = {int(cal['validation_studies'])}\n"
        f"Bins = {N_BINS}\n"
        f"Macro ECE = {macro_ece:.3f}\n"
        f"Macro Brier = {macro_brier:.3f}\n"
        f"Macro NLL = {macro_nll:.3f}"
    ),
    transform=ax_micro.transAxes,
    ha="right",
    va="bottom",
    fontsize=9,
    bbox=dict(
        boxstyle="round,pad=0.4",
        facecolor="white",
        edgecolor="0.75",
        alpha=0.9
    )
)

# ============================================================
# PANEL B — PER-CLASS RELIABILITY
# ============================================================

ax_class.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    linewidth=1.5,
    color="gray",
    label="Perfect calibration"
)

for i, name in enumerate(CLASSES):

    truth = y_true[:, i]
    prob = y_prob[:, i]

    x, y, counts = reliability_points(
        truth,
        prob,
        N_BINS
    )

    if len(x) == 0:
        continue

    ax_class.plot(
        x,
        y,
        marker="o",
        markersize=4,
        linewidth=1.6,
        label=name
    )

ax_class.set_xlim(0, 1)
ax_class.set_ylim(0, 1)

ax_class.set_xlabel(
    "Mean Predicted Score",
    fontsize=11
)

ax_class.set_ylabel(
    "Observed Positive Frequency",
    fontsize=11
)

ax_class.set_title(
    "(b) Per-class reliability",
    fontsize=12,
    fontweight="bold"
)

ax_class.grid(
    alpha=0.18
)

ax_class.legend(
    loc="upper left",
    fontsize=8,
    frameon=True
)

# ============================================================
# TITLE + VALIDATION-ONLY STATEMENT
# ============================================================

fig.suptitle(
    "Validation Reliability Analysis — Frozen Aligned ResNet50",
    fontsize=15,
    fontweight="bold"
)

fig.text(
    0.5,
    0.012,
    (
        "Calibration analysis uses validation predictions only "
        "(411 images; 216 studies). "
        "The frozen internal test and NIH external-validation "
        "populations are not used for calibration."
    ),
    ha="center",
    fontsize=9
)

plt.tight_layout(
    rect=[0, 0.055, 1, 0.94]
)

# ============================================================
# SAVE
# ============================================================

fig.savefig(
    PNG,
    dpi=400,
    bbox_inches="tight",
    facecolor="white"
)

fig.savefig(
    PDF,
    bbox_inches="tight",
    facecolor="white"
)

plt.close(fig)

print()
print("=" * 78)
print("FIGURE 6 CREATED FROM ACTUAL VALIDATION PREDICTIONS")
print("=" * 78)

print("Validation images:", y_true.shape[0])
print(
    "Validation studies:",
    int(cal["validation_studies"])
)
print("Bins:", N_BINS)
print("Macro Brier:", macro_brier)
print("Macro ECE:", macro_ece)
print("Macro NLL:", macro_nll)
print("Test accessed:", cal["test_accessed"])

print()
print("PNG:", PNG)
print("PDF:", PDF)


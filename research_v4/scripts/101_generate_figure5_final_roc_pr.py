from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import (
    roc_curve,
    auc,
    precision_recall_curve,
    average_precision_score
)

ROOT = Path(__file__).resolve().parents[2]

EVAL = ROOT / "research_v4" / "results" / "evaluation"
OUT = ROOT / "research_v4" / "results" / "FINAL_RESULTS"
OUT.mkdir(parents=True, exist_ok=True)

PREFIX = (
    "aligned_resnet50_weighted_bce_standard_seed42_ep5_"
    "FINAL_TEST_test"
)

LABEL_FILE = EVAL / f"{PREFIX}_labels.npy"
PROB_FILE = EVAL / f"{PREFIX}_probabilities.npy"

PNG = OUT / "Figure_5_Final_ResNet50_ROC_PR_Curves.png"
PDF = OUT / "Figure_5_Final_ResNet50_ROC_PR_Curves.pdf"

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

# ------------------------------------------------------------
# LOAD ACTUAL FROZEN TEST OUTPUT
# ------------------------------------------------------------

y_true = np.load(LABEL_FILE)
y_prob = np.load(PROB_FILE)

print("Labels:", y_true.shape)
print("Probabilities:", y_prob.shape)

if y_true.shape != y_prob.shape:
    raise ValueError(
        f"Shape mismatch: labels={y_true.shape}, probs={y_prob.shape}"
    )

if y_true.ndim != 2 or y_true.shape[1] != 8:
    raise ValueError(
        f"Expected (N, 8), got {y_true.shape}"
    )

# ------------------------------------------------------------
# FIGURE
# ------------------------------------------------------------

fig, axes = plt.subplots(
    1,
    2,
    figsize=(15.5, 6.5)
)

ax_roc, ax_pr = axes

# ------------------------------------------------------------
# ROC
# ------------------------------------------------------------

roc_aurocs = []

for i, name in enumerate(CLASSES):

    truth = y_true[:, i]
    prob = y_prob[:, i]

    if len(np.unique(truth)) < 2:
        print(f"ROC skipped for {name}: only one class present.")
        continue

    fpr, tpr, _ = roc_curve(
        truth,
        prob
    )

    score = auc(
        fpr,
        tpr
    )

    roc_aurocs.append(score)

    ax_roc.plot(
        fpr,
        tpr,
        linewidth=1.8,
        label=f"{name} ({score:.3f})"
    )

ax_roc.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    linewidth=1,
    color="gray",
    label="Chance"
)

ax_roc.set_xlim(0, 1)
ax_roc.set_ylim(0, 1.02)

ax_roc.set_xlabel(
    "False Positive Rate",
    fontsize=11
)

ax_roc.set_ylabel(
    "True Positive Rate",
    fontsize=11
)

ax_roc.set_title(
    "(a) Per-class ROC curves",
    fontsize=12,
    fontweight="bold"
)

ax_roc.grid(
    alpha=0.18
)

ax_roc.legend(
    loc="lower right",
    fontsize=8,
    frameon=True
)

# ------------------------------------------------------------
# PRECISION–RECALL
# ------------------------------------------------------------

aps = []

for i, name in enumerate(CLASSES):

    truth = y_true[:, i]
    prob = y_prob[:, i]

    positives = int(truth.sum())

    if positives == 0:
        print(f"PR skipped for {name}: no positives.")
        continue

    precision, recall, _ = precision_recall_curve(
        truth,
        prob
    )

    ap = average_precision_score(
        truth,
        prob
    )

    aps.append(ap)

    ax_pr.plot(
        recall,
        precision,
        linewidth=1.8,
        label=f"{name} ({ap:.3f})"
    )

ax_pr.set_xlim(0, 1)
ax_pr.set_ylim(0, 1.02)

ax_pr.set_xlabel(
    "Recall",
    fontsize=11
)

ax_pr.set_ylabel(
    "Precision",
    fontsize=11
)

ax_pr.set_title(
    "(b) Per-class Precision–Recall curves",
    fontsize=12,
    fontweight="bold"
)

ax_pr.grid(
    alpha=0.18
)

ax_pr.legend(
    loc="upper right",
    fontsize=8,
    frameon=True
)

# ------------------------------------------------------------
# MAIN TITLE
# ------------------------------------------------------------

fig.suptitle(
    "Frozen Aligned ResNet50 — Final Internal Test Performance",
    fontsize=15,
    fontweight="bold"
)

fig.text(
    0.5,
    0.01,
    (
        f"Final frozen test set: {y_true.shape[0]} images. "
        "Curves are generated directly from saved test labels and "
        "probabilities; no post-test threshold or model tuning."
    ),
    ha="center",
    fontsize=9
)

plt.tight_layout(
    rect=[0, 0.05, 1, 0.94]
)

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
print("FIGURE 5 CREATED FROM ACTUAL FROZEN TEST OUTPUT")
print("=" * 78)

print("Images:", y_true.shape[0])
print(
    "Macro AUROC from plotted classes:",
    np.mean(roc_aurocs)
)
print(
    "Macro AP from plotted classes:",
    np.mean(aps)
)

print("PNG:", PNG)
print("PDF:", PDF)

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from sklearn.metrics import (
    roc_curve,
    roc_auc_score,
    precision_recall_curve,
    average_precision_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    f1_score,
    accuracy_score
)

# ============================================================
# PROJECT PATHS
# ============================================================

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

# ============================================================
# LOAD SAVED V3 RESULTS
# ============================================================

y_true = np.load(
    INPUT / "classifier_v3_test_labels.npy",
    allow_pickle=False
)

y_prob = np.load(
    INPUT / "classifier_v3_test_probabilities.npy",
    allow_pickle=False
)

y_pred = np.load(
    INPUT / "classifier_v3_test_predictions.npy",
    allow_pickle=False
)

print("=" * 70)
print("V3 COMPLETE RESEARCH EVALUATION")
print("=" * 70)

print("Labels shape:", y_true.shape)
print("Probabilities shape:", y_prob.shape)
print("Predictions shape:", y_pred.shape)

assert y_true.shape == y_prob.shape == y_pred.shape
assert y_true.ndim == 2
assert y_true.shape[1] == len(CLASSES)
assert len(y_true) > 0
assert np.isin(y_true, [0, 1]).all()
assert np.isin(y_pred, [0, 1]).all()
assert np.isfinite(y_prob).all()
assert ((y_prob >= 0) & (y_prob <= 1)).all()

y_true = y_true.astype(int)
y_pred = y_pred.astype(int)

print("Total test images:", len(y_true))

if len(y_true) != 366:
    print("WARNING: Expected historical test count of 366.")

# ============================================================
# HELPER FUNCTIONS
# ============================================================

def safe_div(a, b):
    return a / b if b != 0 else np.nan


def save_figure(fig, name):

    fig.tight_layout()

    fig.savefig(
        FIGURES / f"{name}.png",
        dpi=300,
        bbox_inches="tight"
    )

    fig.savefig(
        FIGURES / f"{name}.pdf",
        bbox_inches="tight"
    )

    plt.close(fig)

    print("Saved figure:", name)


# ============================================================
# TASK 7: ROC CURVES
# ============================================================

fig, ax = plt.subplots(figsize=(10, 8))

for i, disease in enumerate(CLASSES):

    actual = y_true[:, i]
    scores = y_prob[:, i]

    if len(np.unique(actual)) < 2:
        continue

    fpr, tpr, _ = roc_curve(actual, scores)

    auc = roc_auc_score(actual, scores)

    ax.plot(
        fpr,
        tpr,
        linewidth=2,
        label=(
            f"{disease.replace('_', ' ').title()} "
            f"(AUC = {auc:.3f})"
        )
    )

ax.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    color="gray",
    label="Random classifier"
)

ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")
ax.set_title("Classifier V3: Per-Class ROC Curves")
ax.legend(loc="lower right", fontsize=9)
ax.grid(alpha=0.2)

save_figure(fig, "v3_roc_curves")

# ============================================================
# TASK 8: PRECISION-RECALL CURVES
# ============================================================

fig, ax = plt.subplots(figsize=(10, 8))

for i, disease in enumerate(CLASSES):

    actual = y_true[:, i]
    scores = y_prob[:, i]

    if len(np.unique(actual)) < 2:
        continue

    precision, recall, _ = precision_recall_curve(
        actual,
        scores
    )

    ap = average_precision_score(
        actual,
        scores
    )

    ax.plot(
        recall,
        precision,
        linewidth=2,
        label=(
            f"{disease.replace('_', ' ').title()} "
            f"(AP = {ap:.3f})"
        )
    )

ax.set_xlabel("Recall")
ax.set_ylabel("Precision")
ax.set_title("Classifier V3: Precision-Recall Curves")
ax.legend(fontsize=9)
ax.grid(alpha=0.2)

save_figure(fig, "v3_precision_recall_curves")

# ============================================================
# TASK 9: CONFUSION MATRICES
# ============================================================

fig, axes = plt.subplots(
    2,
    4,
    figsize=(16, 8)
)

rows = []

for i, disease in enumerate(CLASSES):

    actual = y_true[:, i]
    predicted = y_pred[:, i]
    scores = y_prob[:, i]

    cm = confusion_matrix(
        actual,
        predicted,
        labels=[0, 1]
    )

    tn, fp, fn, tp = cm.ravel()

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Negative", "Positive"]
    )

    display.plot(
        ax=axes.flat[i],
        cmap="Blues",
        colorbar=False,
        values_format="d"
    )

    axes.flat[i].set_title(
        disease.replace("_", " ").title()
    )

    precision = safe_div(tp, tp + fp)
    recall = safe_div(tp, tp + fn)
    specificity = safe_div(tn, tn + fp)
    npv = safe_div(tn, tn + fn)

    f1 = safe_div(
        2 * tp,
        2 * tp + fp + fn
    )

    if len(np.unique(actual)) == 2:

        auc = roc_auc_score(
            actual,
            scores
        )

        ap = average_precision_score(
            actual,
            scores
        )

    else:

        auc = np.nan
        ap = np.nan

    rows.append({
        "finding": disease,
        "positive_samples": int(actual.sum()),
        "negative_samples": int((actual == 0).sum()),
        "TP": int(tp),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "precision": precision,
        "recall": recall,
        "sensitivity": recall,
        "specificity": specificity,
        "PPV": precision,
        "NPV": npv,
        "F1": f1,
        "AUROC": auc,
        "average_precision": ap,
        "false_positive_rate": safe_div(fp, fp + tn),
        "false_negative_rate": safe_div(fn, fn + tp)
    })

fig.suptitle(
    "Classifier V3: Per-Class Confusion Matrices",
    fontsize=16
)

save_figure(fig, "v3_confusion_matrices")

metrics = pd.DataFrame(rows)

metrics.to_csv(
    OUTPUT / "v3_complete_class_metrics.csv",
    index=False
)

# ============================================================
# TASK 10: PER-CLASS PERFORMANCE FIGURE
# ============================================================

plot_data = metrics.set_index("finding")[
    ["precision", "recall", "F1", "AUROC"]
].copy()

plot_data.index = [
    name.replace("_", " ").title()
    for name in plot_data.index
]

ax = plot_data.plot(
    kind="bar",
    figsize=(14, 7),
    width=0.8
)

ax.set_ylim(0, 1.05)
ax.set_ylabel("Metric score")
ax.set_title("Classifier V3: Per-Class Performance")
ax.tick_params(axis="x", rotation=30)
ax.grid(axis="y", alpha=0.2)

save_figure(
    ax.figure,
    "v3_per_class_performance"
)

# ============================================================
# FALSE POSITIVE AND FALSE NEGATIVE ANALYSIS
# ============================================================

ax = metrics.set_index("finding")[
    ["FP", "FN"]
].plot(
    kind="bar",
    figsize=(12, 6)
)

ax.set_ylabel("Number of errors")
ax.set_title("Classifier V3: False Positives and False Negatives")
ax.tick_params(axis="x", rotation=30)
ax.grid(axis="y", alpha=0.2)

save_figure(
    ax.figure,
    "v3_false_positive_negative_analysis"
)

error_rows = []

for i, disease in enumerate(CLASSES):

    for j in range(len(y_true)):

        actual = int(y_true[j, i])
        predicted = int(y_pred[j, i])

        if actual != predicted:

            error_rows.append({
                "array_row_index": j,
                "finding": disease,
                "actual": actual,
                "predicted": predicted,
                "model_score": float(y_prob[j, i]),
                "error_type": (
                    "false_positive"
                    if predicted == 1
                    else "false_negative"
                )
            })

pd.DataFrame(
    error_rows,
    columns=[
        "array_row_index",
        "finding",
        "actual",
        "predicted",
        "model_score",
        "error_type"
    ]
).to_csv(
    OUTPUT / "v3_prediction_errors.csv",
    index=False
)

# ============================================================
# NORMAL-LABELLED VS ABNORMAL-LABELLED ANALYSIS
# ============================================================

# A row with any selected positive label is abnormal-labelled.
# All-zero labels do not establish clinical normality.

actual_abnormal = (
    y_true.sum(axis=1) > 0
).astype(int)

predicted_abnormal = (
    y_pred.sum(axis=1) > 0
).astype(int)

binary_cm = confusion_matrix(
    actual_abnormal,
    predicted_abnormal,
    labels=[0, 1]
)

tn, fp, fn, tp = binary_cm.ravel()

binary_results = {
    "test_images": len(y_true),
    "all_zero_label_images": int(
        (actual_abnormal == 0).sum()
    ),
    "abnormal_labelled_images": int(
        actual_abnormal.sum()
    ),
    "TP": int(tp),
    "TN": int(tn),
    "FP": int(fp),
    "FN": int(fn),
    "abnormal_flagging_sensitivity": safe_div(tp, tp + fn),
    "all_zero_label_specificity": safe_div(tn, tn + fp),
    "false_positive_rate": safe_div(fp, fp + tn),
    "PPV": safe_div(tp, tp + fp),
    "NPV": safe_div(tn, tn + fn)
}

pd.DataFrame(
    [binary_results]
).to_csv(
    OUTPUT / "v3_normal_abnormal_metrics.csv",
    index=False
)

fig, ax = plt.subplots(figsize=(7, 6))

ConfusionMatrixDisplay(
    confusion_matrix=binary_cm,
    display_labels=[
        "All-zero labels",
        "Abnormal-labelled"
    ]
).plot(
    ax=ax,
    cmap="Blues",
    colorbar=False
)

ax.set_title(
    "V3: Any Selected Finding Flagged"
)

save_figure(
    fig,
    "v3_normal_abnormal_confusion"
)

# ============================================================
# OVERALL CLASSIFIER METRICS
# ============================================================

overall = {
    "test_images": len(y_true),
    "micro_f1": f1_score(
        y_true,
        y_pred,
        average="micro",
        zero_division=0
    ),
    "macro_f1": f1_score(
        y_true,
        y_pred,
        average="macro",
        zero_division=0
    ),
    "macro_auroc": metrics["AUROC"].mean(),
    "macro_average_precision": (
        metrics["average_precision"].mean()
    ),
    "exact_match_accuracy": accuracy_score(
        y_true,
        y_pred
    )
}

pd.DataFrame(
    [overall]
).to_csv(
    OUTPUT / "v3_overall_metrics.csv",
    index=False
)

# ============================================================
# VERIFY HISTORICAL RESULTS
# ============================================================

historical = {
    "micro_f1": 0.2879,
    "macro_f1": 0.2648,
    "macro_auroc": 0.7007
}

comparison = []

for metric, previous in historical.items():

    current = overall[metric]

    comparison.append({
        "metric": metric,
        "historical": previous,
        "reproduced": current,
        "difference": current - previous,
        "matches_rounded_result": (
            abs(current - previous) <= 0.0001
        )
    })

pd.DataFrame(comparison).to_csv(
    OUTPUT / "v3_reproduction_check.csv",
    index=False
)

# ============================================================
# FINAL OUTPUT
# ============================================================

print("\nPER-CLASS METRICS")
print("=" * 70)

print(
    metrics.round(4).to_string(index=False)
)

print("\nOVERALL METRICS")
print("=" * 70)

for key, value in overall.items():
    print(f"{key:35s}: {value:.4f}")

print("\nNORMAL / ABNORMAL LABEL ANALYSIS")
print("=" * 70)

for key, value in binary_results.items():
    print(f"{key:35s}: {value:.4f}")

print("\nHISTORICAL RESULT VERIFICATION")

print(
    pd.DataFrame(comparison)
    .round(6)
    .to_string(index=False)
)

print("\nPHASE 1 EVALUATION COMPLETE")
print("Figures:", FIGURES)
print("Results:", OUTPUT)

print(
    "\nNOTE: Saved predictions were used without "
    "retuning thresholds on test data."
)

print(
    "All-zero annotations do not prove "
    "clinical normality."
)

print(
    "Verify class order, array alignment and "
    "threshold provenance from the original "
    "evaluation script."
)

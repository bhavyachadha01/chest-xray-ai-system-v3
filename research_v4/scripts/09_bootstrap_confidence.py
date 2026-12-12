from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    f1_score,
    confusion_matrix
)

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

N_BOOTSTRAP = 2000
SEED = 42

rng = np.random.default_rng(SEED)

# ============================================================
# LOAD ORIGINAL V3 TEST RESULTS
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

N = len(y_true)

print("=" * 75)
print("TASK 18: BOOTSTRAP CONFIDENCE INTERVALS")
print("=" * 75)

print("Test images:", N)
print("Bootstrap repetitions:", N_BOOTSTRAP)

# ============================================================
# VERIFY STUDY GROUPING
# ============================================================

test_csv = ROOT / "processed/classifier_v3_test.csv"

df = pd.read_csv(test_csv)

required = ["report_file"] + CLASSES

missing = [
    col for col in required
    if col not in df.columns
]

if missing:
    raise ValueError(
        f"Missing CSV columns: {missing}"
    )

if len(df) != N:
    raise ValueError(
        "CSV and prediction array lengths differ."
    )

if not np.array_equal(
    df[CLASSES].to_numpy(),
    y_true
):
    raise ValueError(
        "CSV labels do not align with saved arrays."
    )

if df["report_file"].isna().any():
    raise ValueError("Missing study identifiers.")

groups = [
    np.asarray(indices, dtype=int)
    for indices in df.groupby(
        "report_file",
        sort=False
    ).indices.values()
]

print("Independent sampling units:", len(groups))
print("Bootstrap method: study-level resampling")
print("Patient-level independence not established.")

# ============================================================
# METRIC FUNCTIONS
# ============================================================

def safe_div(a, b):
    return float(a / b) if b else np.nan


def class_metrics(actual, scores, predicted):

    tn, fp, fn, tp = confusion_matrix(
        actual,
        predicted,
        labels=[0, 1]
    ).ravel()

    both_classes = len(np.unique(actual)) == 2

    return {
        "AUROC": (
            roc_auc_score(actual, scores)
            if both_classes else np.nan
        ),
        "average_precision": (
            average_precision_score(actual, scores)
            if both_classes else np.nan
        ),
        "F1": (
            f1_score(
                actual,
                predicted,
                zero_division=0
            )
            if actual.sum() > 0 else np.nan
        ),
        "sensitivity": safe_div(tp, tp + fn),
        "specificity": safe_div(tn, tn + fp),
        "precision": safe_div(tp, tp + fp),
        "NPV": safe_div(tn, tn + fn)
    }


def overall_metrics(actual, scores, predicted):

    auc_values = []
    ap_values = []

    for i in range(len(CLASSES)):

        if len(np.unique(actual[:, i])) == 2:

            auc_values.append(
                roc_auc_score(
                    actual[:, i],
                    scores[:, i]
                )
            )

            ap_values.append(
                average_precision_score(
                    actual[:, i],
                    scores[:, i]
                )
            )

    actual_abnormal = (
        actual.sum(axis=1) > 0
    ).astype(int)

    predicted_abnormal = (
        predicted.sum(axis=1) > 0
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        actual_abnormal,
        predicted_abnormal,
        labels=[0, 1]
    ).ravel()

    return {
        "micro_F1": f1_score(
            actual,
            predicted,
            average="micro",
            zero_division=0
        ),
        "macro_F1": (
            f1_score(
                actual,
                predicted,
                average="macro",
                zero_division=0
            )
            if (actual.sum(axis=0) > 0).all()
            else np.nan
        ),
        "macro_AUROC": (
            np.mean(auc_values)
            if len(auc_values) == len(CLASSES)
            else np.nan
        ),
        "macro_average_precision": (
            np.mean(ap_values)
            if len(ap_values) == len(CLASSES)
            else np.nan
        ),
        "abnormal_flagging_sensitivity": (
            safe_div(tp, tp + fn)
        ),
        "all_zero_label_specificity": (
            safe_div(tn, tn + fp)
        ),
        "image_balanced_accuracy": (
            safe_div(tp, tp + fn)
            + safe_div(tn, tn + fp)
        ) / 2
    }

# ============================================================
# ORIGINAL POINT ESTIMATES
# ============================================================

point_estimates = {}

for i, disease in enumerate(CLASSES):

    point_estimates[disease] = class_metrics(
        y_true[:, i],
        y_prob[:, i],
        y_pred[:, i]
    )

overall_point = overall_metrics(
    y_true,
    y_prob,
    y_pred
)

# ============================================================
# BOOTSTRAP STORAGE
# ============================================================

bootstrap_class = {
    disease: {
        metric: []
        for metric in point_estimates[disease]
    }
    for disease in CLASSES
}

bootstrap_overall = {
    metric: []
    for metric in overall_point
}

# ============================================================
# STUDY-LEVEL BOOTSTRAP
# ============================================================

for iteration in range(N_BOOTSTRAP):

    selected_groups = rng.integers(
        0,
        len(groups),
        size=len(groups)
    )

    indices = np.concatenate([
        groups[g]
        for g in selected_groups
    ])

    actual = y_true[indices]
    scores = y_prob[indices]
    predicted = y_pred[indices]

    for i, disease in enumerate(CLASSES):

        result = class_metrics(
            actual[:, i],
            scores[:, i],
            predicted[:, i]
        )

        for metric, value in result.items():

            bootstrap_class[disease][metric].append(
                value
            )

    result = overall_metrics(
        actual,
        scores,
        predicted
    )

    for metric, value in result.items():

        bootstrap_overall[metric].append(value)

    if (iteration + 1) % 100 == 0:

        print(
            f"Bootstrap {iteration + 1}/"
            f"{N_BOOTSTRAP}",
            flush=True
        )

# ============================================================
# CONFIDENCE INTERVAL FUNCTION
# ============================================================

def confidence_interval(values):

    values = np.asarray(
        values,
        dtype=float
    )

    valid = values[np.isfinite(values)]

    if len(valid) == 0:
        return np.nan, np.nan, 0

    lower, upper = np.percentile(
        valid,
        [2.5, 97.5]
    )

    return (
        float(lower),
        float(upper),
        len(valid)
    )

# ============================================================
# PER-CLASS CONFIDENCE INTERVALS
# ============================================================

rows = []

for disease in CLASSES:

    i = CLASSES.index(disease)

    for metric, point in point_estimates[disease].items():

        lower, upper, valid = confidence_interval(
            bootstrap_class[disease][metric]
        )

        rows.append({
            "finding": disease,
            "metric": metric,
            "point_estimate": point,
            "CI_95_lower": lower,
            "CI_95_upper": upper,
            "positive_samples": int(y_true[:, i].sum()),
            "valid_bootstrap_samples": valid,
            "total_bootstrap_samples": N_BOOTSTRAP,
            "valid_fraction": valid / N_BOOTSTRAP,
            "bootstrap_unit": "study"
        })

class_df = pd.DataFrame(rows)

class_df.to_csv(
    OUTPUT / "v3_per_class_confidence_intervals.csv",
    index=False
)

# ============================================================
# OVERALL CONFIDENCE INTERVALS
# ============================================================

overall_rows = []

for metric, point in overall_point.items():

    lower, upper, valid = confidence_interval(
        bootstrap_overall[metric]
    )

    overall_rows.append({
        "metric": metric,
        "point_estimate": point,
        "CI_95_lower": lower,
        "CI_95_upper": upper,
        "valid_bootstrap_samples": valid,
        "total_bootstrap_samples": N_BOOTSTRAP,
        "valid_fraction": valid / N_BOOTSTRAP,
        "bootstrap_unit": "study"
    })

overall_df = pd.DataFrame(overall_rows)

overall_df.to_csv(
    OUTPUT / "v3_overall_confidence_intervals.csv",
    index=False
)

# ============================================================
# FOREST PLOTS
# ============================================================

for metric in [
    "AUROC",
    "F1",
    "sensitivity",
    "specificity",
    "average_precision"
]:

    plot_df = class_df[
        class_df["metric"] == metric
    ].dropna(
        subset=[
            "point_estimate",
            "CI_95_lower",
            "CI_95_upper"
        ]
    ).copy()

    if plot_df.empty:
        continue

    positions = np.arange(len(plot_df))

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.hlines(
        positions,
        plot_df["CI_95_lower"],
        plot_df["CI_95_upper"],
        linewidth=2
    )

    ax.scatter(
        plot_df["point_estimate"],
        positions,
        s=45,
        label="Point estimate"
    )

    ax.set_yticks(positions)

    ax.set_yticklabels([
        name.replace("_", " ").title()
        for name in plot_df["finding"]
    ])

    ax.invert_yaxis()
    ax.set_xlim(0, 1.05)

    ax.set_xlabel(metric.replace("_", " ").title())

    ax.set_title(
        f"V3 {metric.replace('_', ' ').title()} "
        "with 95% Bootstrap Confidence Intervals"
    )

    ax.grid(axis="x", alpha=0.2)
    ax.legend()

    fig.tight_layout()

    for ext in ["png", "pdf"]:

        fig.savefig(
            FIGURES /
            f"v3_{metric}_confidence_intervals.{ext}",
            dpi=300,
            bbox_inches="tight"
        )

    plt.close(fig)

# ============================================================
# FINAL OUTPUT
# ============================================================

print("\nOVERALL 95% CONFIDENCE INTERVALS")
print("=" * 75)

print(
    overall_df.round(4).to_string(index=False)
)

print("\nPER-CLASS AUROC CONFIDENCE INTERVALS")
print("=" * 75)

print(
    class_df[
        class_df["metric"] == "AUROC"
    ].round(4).to_string(index=False)
)

print("\nPER-CLASS F1 CONFIDENCE INTERVALS")
print("=" * 75)

print(
    class_df[
        class_df["metric"] == "F1"
    ].round(4).to_string(index=False)
)

print("\nTASK 18 COMPLETE")

print("Results:", OUTPUT)
print("Figures:", FIGURES)

print("\nLIMITATIONS:")
print("Original V3 test predictions were used.")
print("No thresholds were optimized on test data.")
print("Study-level bootstrap assumes correct row alignment.")
print("Identical label rows cannot prove exact image alignment.")
print("Patient-level independence remains unverified.")
print("Rare-class confidence intervals may be unstable.")
print("Undefined bootstrap replicates were excluded.")
print("These intervals do not account for training variability.")
print("These are not clinically validated performance estimates.")

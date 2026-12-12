from pathlib import Path
import json

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score
)

# ============================================================
# TASK 15 AND 16
# VALIDATION-ONLY THRESHOLD OPTIMIZATION
# SENSITIVITY AND SPECIFICITY ANALYSIS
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

MIN_POSITIVES = 10
MIN_NEGATIVES = 10

# Experimental targets, not clinical requirements.
TARGET_SENSITIVITY = 0.80
TARGET_SPECIFICITY = 0.70

# ============================================================
# LOAD VALIDATION DATA
# ============================================================

y_true = np.load(
    INPUT / "classifier_v3_val_labels.npy",
    allow_pickle=False
).astype(int)

original_probs = np.load(
    INPUT / "classifier_v3_val_probabilities.npy",
    allow_pickle=False
)

calibrated_probs = np.load(
    OUTPUT / "v3_val_platt_probabilities.npy",
    allow_pickle=False
)

with open(
    OUTPUT / "v3_calibration_parameters.json",
    encoding="utf-8"
) as f:
    calibration = json.load(f)

assert calibration["classes"] == CLASSES

assert (
    y_true.shape
    == original_probs.shape
    == calibrated_probs.shape
)

assert y_true.ndim == 2
assert y_true.shape[1] == len(CLASSES)
assert np.isin(y_true, [0, 1]).all()
assert np.isfinite(calibrated_probs).all()
assert np.isfinite(original_probs).all()
assert ((calibrated_probs >= 0) & (calibrated_probs <= 1)).all()
assert ((original_probs >= 0) & (original_probs <= 1)).all()

print("=" * 75)
print("VALIDATION-ONLY THRESHOLD OPTIMIZATION")
print("=" * 75)

print("Validation images:", len(y_true))
print("Calibration method: Platt scaling")
print("Neural-network training: None")

# ============================================================
# METRIC FUNCTIONS
# ============================================================

def safe_div(a, b):

    return float(a / b) if b else np.nan


def calculate_metrics(actual, predicted):

    tn, fp, fn, tp = confusion_matrix(
        actual,
        predicted,
        labels=[0, 1]
    ).ravel()

    sensitivity = safe_div(tp, tp + fn)
    specificity = safe_div(tn, tn + fp)

    return {
        "TP": int(tp),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "precision": precision_score(
            actual,
            predicted,
            zero_division=0
        ),
        "recall": sensitivity,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "F1": f1_score(
            actual,
            predicted,
            zero_division=0
        ),
        "PPV": safe_div(tp, tp + fp),
        "NPV": safe_div(tn, tn + fn),
        "false_positive_rate": safe_div(fp, fp + tn),
        "false_negative_rate": safe_div(fn, fn + tp),
        "balanced_accuracy": (
            sensitivity + specificity
        ) / 2,
        "youden_j": sensitivity + specificity - 1
    }


def threshold_candidates(scores):

    return np.unique(
        np.concatenate([
            [0.0],
            scores,
            [np.nextafter(1.0, 2.0)]
        ])
    )


def evaluate_thresholds(actual, scores):

    records = []

    for threshold in threshold_candidates(scores):

        predicted = (
            scores >= threshold
        ).astype(int)

        metrics = calculate_metrics(
            actual,
            predicted
        )

        records.append({
            "threshold": float(threshold),
            **metrics
        })

    return pd.DataFrame(records)


# ============================================================
# CLASS-SPECIFIC THRESHOLD SELECTION
# ============================================================

threshold_rows = []
sweep_rows = []

selected_thresholds = {}
supported_indices = []

strategies = [
    "maximum_f1",
    "youden_j",
    "target_sensitivity",
    "target_specificity"
]

strategy_thresholds = {
    strategy: {}
    for strategy in strategies
}

for i, disease in enumerate(CLASSES):

    actual = y_true[:, i]
    scores = calibrated_probs[:, i]

    positives = int(actual.sum())
    negatives = len(actual) - positives

    print("\nFinding:", disease)
    print("Positive samples:", positives)
    print("Negative samples:", negatives)

    if (
        positives < MIN_POSITIVES
        or negatives < MIN_NEGATIVES
        or calibration["parameters"][disease]["status"] != "fitted"
    ):

        selected_thresholds[disease] = None

        for strategy in strategies:
            strategy_thresholds[strategy][disease] = None

        threshold_rows.append({
            "finding": disease,
            "strategy": "not_selected",
            "positive_samples": positives,
            "negative_samples": negatives,
            "threshold": np.nan,
            "status": "insufficient_support_or_calibration"
        })

        print(
            "Automatic flagging disabled for this "
            "experimental decision framework."
        )

        continue

    supported_indices.append(i)

    sweep = evaluate_thresholds(
        actual,
        scores
    )

    sweep["finding"] = disease

    sweep_rows.append(sweep)

    # --------------------------------------------------------
    # STRATEGY 1: MAXIMUM F1
    # --------------------------------------------------------

    best_f1 = sweep.sort_values(
        ["F1", "specificity", "threshold"],
        ascending=[False, False, False]
    ).iloc[0]

    # --------------------------------------------------------
    # STRATEGY 2: YOUDEN'S J
    # --------------------------------------------------------

    best_youden = sweep.sort_values(
        ["youden_j", "specificity", "threshold"],
        ascending=[False, False, False]
    ).iloc[0]

    # --------------------------------------------------------
    # STRATEGY 3: TARGET SENSITIVITY
    # --------------------------------------------------------

    sensitivity_candidates = sweep[
        sweep["sensitivity"] >= TARGET_SENSITIVITY
    ]

    best_sensitivity = sensitivity_candidates.sort_values(
        ["specificity", "F1", "threshold"],
        ascending=[False, False, False]
    ).iloc[0]

    # --------------------------------------------------------
    # STRATEGY 4: TARGET SPECIFICITY
    # --------------------------------------------------------

    specificity_candidates = sweep[
        sweep["specificity"] >= TARGET_SPECIFICITY
    ]

    best_specificity = specificity_candidates.sort_values(
        ["sensitivity", "F1", "threshold"],
        ascending=[False, False, False]
    ).iloc[0]

    choices = {
        "maximum_f1": best_f1,
        "youden_j": best_youden,
        "target_sensitivity": best_sensitivity,
        "target_specificity": best_specificity
    }

    for strategy, result in choices.items():

        threshold = float(result["threshold"])

        strategy_thresholds[strategy][disease] = threshold

        threshold_rows.append({
            "finding": disease,
            "strategy": strategy,
            "positive_samples": positives,
            "negative_samples": negatives,
            "status": "selected_on_validation",
            **result.to_dict()
        })

        print(
            f"{strategy:22s} "
            f"Threshold={threshold:.4f} | "
            f"F1={result['F1']:.4f} | "
            f"Sensitivity={result['sensitivity']:.4f} | "
            f"Specificity={result['specificity']:.4f}"
        )

    selected_thresholds[disease] = float(
        best_f1["threshold"]
    )

if not supported_indices:

    raise RuntimeError(
        "No classes have sufficient validation support."
    )

threshold_df = pd.DataFrame(threshold_rows)

threshold_df.to_csv(
    OUTPUT / "v3_threshold_strategy_comparison.csv",
    index=False
)

pd.concat(
    sweep_rows,
    ignore_index=True
).to_csv(
    OUTPUT / "v3_threshold_sweep.csv",
    index=False
)

# ============================================================
# APPLY THRESHOLDS
# ============================================================

def apply_thresholds(probabilities, thresholds):

    predictions = np.zeros(
        probabilities.shape,
        dtype=int
    )

    for i, disease in enumerate(CLASSES):

        threshold = thresholds[disease]

        if threshold is not None:

            predictions[:, i] = (
                probabilities[:, i] >= threshold
            ).astype(int)

    return predictions


# ============================================================
# IMAGE-LEVEL EVALUATION
# ============================================================

# Compare all strategies on the same supported classes.
# Unsupported classes are not considered confirmed negatives.
# All-zero labels do not establish clinical normality.

def image_level_metrics(predictions):

    actual = (
        y_true[:, supported_indices].sum(axis=1) > 0
    ).astype(int)

    predicted = (
        predictions[:, supported_indices].sum(axis=1) > 0
    ).astype(int)

    return calculate_metrics(
        actual,
        predicted
    )


def overall_metrics(predictions):

    actual = y_true[:, supported_indices]
    predicted = predictions[:, supported_indices]

    image_metrics = image_level_metrics(predictions)

    return {
        "evaluated_classes": len(supported_indices),
        "micro_f1": f1_score(
            actual,
            predicted,
            average="micro",
            zero_division=0
        ),
        "macro_f1": f1_score(
            actual,
            predicted,
            average="macro",
            zero_division=0
        ),
        "micro_precision": precision_score(
            actual,
            predicted,
            average="micro",
            zero_division=0
        ),
        "micro_recall": recall_score(
            actual,
            predicted,
            average="micro",
            zero_division=0
        ),
        "abnormal_flagging_sensitivity": (
            image_metrics["sensitivity"]
        ),
        "all_zero_label_specificity": (
            image_metrics["specificity"]
        ),
        "image_false_positive_rate": (
            image_metrics["false_positive_rate"]
        ),
        "image_balanced_accuracy": (
            image_metrics["balanced_accuracy"]
        ),
        "image_PPV": image_metrics["PPV"],
        "image_NPV": image_metrics["NPV"],
        "image_TP": image_metrics["TP"],
        "image_TN": image_metrics["TN"],
        "image_FP": image_metrics["FP"],
        "image_FN": image_metrics["FN"]
    }


# ============================================================
# COMPARE THRESHOLD STRATEGIES
# ============================================================

comparison_rows = []

baseline_predictions = (
    original_probs >= 0.50
).astype(int)

comparison_rows.append({
    "strategy": "original_fixed_0.50",
    **overall_metrics(baseline_predictions)
})

calibrated_fixed_predictions = (
    calibrated_probs >= 0.50
).astype(int)

comparison_rows.append({
    "strategy": "platt_fixed_0.50",
    **overall_metrics(calibrated_fixed_predictions)
})

for strategy in strategies:

    predictions = apply_thresholds(
        calibrated_probs,
        strategy_thresholds[strategy]
    )

    comparison_rows.append({
        "strategy": strategy,
        **overall_metrics(predictions)
    })

# ============================================================
# JOINT IMAGE-LEVEL THRESHOLD OPTIMIZATION
# ============================================================

# Multiplying class thresholds changes the overall
# image-level sensitivity/specificity trade-off.
# Optimization uses validation data exclusively.

joint_rows = []

for multiplier in np.linspace(0.25, 4.0, 151):

    adjusted = {}

    for disease in CLASSES:

        threshold = selected_thresholds[disease]

        if threshold is None:

            adjusted[disease] = None

        else:

            adjusted[disease] = float(
                min(
                    threshold * multiplier,
                    np.nextafter(1.0, 2.0)
                )
            )

    predictions = apply_thresholds(
        calibrated_probs,
        adjusted
    )

    joint_rows.append({
        "multiplier": float(multiplier),
        **overall_metrics(predictions)
    })

joint_df = pd.DataFrame(joint_rows)

joint_df.to_csv(
    OUTPUT / "v3_joint_threshold_sweep.csv",
    index=False
)

# ============================================================
# SELECT JOINT OPERATING POINT
# ============================================================

eligible = joint_df[
    (
        joint_df["abnormal_flagging_sensitivity"]
        >= TARGET_SENSITIVITY
    )
    &
    (
        joint_df["all_zero_label_specificity"]
        >= TARGET_SPECIFICITY
    )
]

if len(eligible) > 0:

    best_joint = eligible.sort_values(
        [
            "macro_f1",
            "image_balanced_accuracy",
            "all_zero_label_specificity"
        ],
        ascending=False
    ).iloc[0]

    selection_status = "both_validation_targets_met"

else:

    best_joint = joint_df.sort_values(
        [
            "image_balanced_accuracy",
            "macro_f1",
            "all_zero_label_specificity"
        ],
        ascending=False
    ).iloc[0]

    selection_status = (
        "targets_not_met_balanced_accuracy_fallback"
    )

best_multiplier = float(
    best_joint["multiplier"]
)

final_thresholds = {}

for disease in CLASSES:

    threshold = selected_thresholds[disease]

    if threshold is None:

        final_thresholds[disease] = None

    else:

        final_thresholds[disease] = float(
            min(
                threshold * best_multiplier,
                np.nextafter(1.0, 2.0)
            )
        )

final_predictions = apply_thresholds(
    calibrated_probs,
    final_thresholds
)

comparison_rows.append({
    "strategy": "joint_optimized",
    **overall_metrics(final_predictions)
})

comparison = pd.DataFrame(
    comparison_rows
)

comparison.to_csv(
    OUTPUT / "v3_operating_point_comparison.csv",
    index=False
)

# ============================================================
# SAVE FINAL VALIDATION METRICS
# ============================================================

final_rows = []

for i, disease in enumerate(CLASSES):

    actual = y_true[:, i]
    scores = calibrated_probs[:, i]

    threshold = final_thresholds[disease]

    row = {
        "finding": disease,
        "threshold": threshold,
        "positive_samples": int(actual.sum()),
        "negative_samples": int((actual == 0).sum()),
        "AUROC": (
            roc_auc_score(actual, scores)
            if len(np.unique(actual)) == 2
            else np.nan
        ),
        "average_precision": (
            average_precision_score(actual, scores)
            if actual.sum() > 0
            else np.nan
        )
    }

    if threshold is None:

        row["status"] = "abstain_insufficient_support"

    else:

        row["status"] = "experimental_threshold_selected"

        row.update(
            calculate_metrics(
                actual,
                final_predictions[:, i]
            )
        )

    final_rows.append(row)

final_df = pd.DataFrame(final_rows)

final_df.to_csv(
    OUTPUT / "v3_optimized_validation_metrics.csv",
    index=False
)

np.save(
    OUTPUT / "v3_optimized_val_predictions.npy",
    final_predictions
)

# ============================================================
# SAVE THRESHOLD CONFIGURATION
# ============================================================

configuration = {
    "model": "best_classifier_v3.pth",
    "calibration_method": "platt",
    "selection_dataset": "validation_only",
    "validation_images": len(y_true),
    "classes": CLASSES,
    "minimum_positive_samples": MIN_POSITIVES,
    "minimum_negative_samples": MIN_NEGATIVES,
    "target_sensitivity": TARGET_SENSITIVITY,
    "target_specificity": TARGET_SPECIFICITY,
    "selection_status": selection_status,
    "joint_threshold_multiplier": best_multiplier,
    "class_specific_f1_thresholds": selected_thresholds,
    "alternative_threshold_strategies": strategy_thresholds,
    "final_thresholds": final_thresholds,
    "supported_classes": [
        CLASSES[i] for i in supported_indices
    ],
    "unsupported_classes": [
        disease
        for disease in CLASSES
        if final_thresholds[disease] is None
    ],
    "unsupported_class_action": "abstain",
    "clinical_validation": False
}

with open(
    OUTPUT / "v3_optimized_thresholds.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        configuration,
        f,
        indent=4,
        allow_nan=False
    )

# ============================================================
# FIGURE 1: THRESHOLD TRADE-OFF
# ============================================================

fig, ax = plt.subplots(figsize=(11, 7))

ax.plot(
    joint_df["multiplier"],
    joint_df["abnormal_flagging_sensitivity"],
    label="Abnormal-labelled sensitivity",
    linewidth=2
)

ax.plot(
    joint_df["multiplier"],
    joint_df["all_zero_label_specificity"],
    label="All-zero-label specificity",
    linewidth=2
)

ax.plot(
    joint_df["multiplier"],
    joint_df["image_balanced_accuracy"],
    label="Balanced accuracy",
    linewidth=2
)

ax.axvline(
    best_multiplier,
    linestyle="--",
    label=f"Selected multiplier: {best_multiplier:.3f}"
)

ax.set_xlabel("Threshold multiplier")
ax.set_ylabel("Metric score")
ax.set_ylim(0, 1.05)
ax.set_title("Validation Sensitivity-Specificity Trade-off")
ax.legend()
ax.grid(alpha=0.2)

fig.tight_layout()

for extension in ["png", "pdf"]:

    fig.savefig(
        FIGURES / f"v3_threshold_tradeoff.{extension}",
        dpi=300,
        bbox_inches="tight"
    )

plt.close(fig)

# ============================================================
# FIGURE 2: OPERATING POINT COMPARISON
# ============================================================

plot_df = comparison.set_index("strategy")[
    [
        "abnormal_flagging_sensitivity",
        "all_zero_label_specificity",
        "macro_f1"
    ]
]

ax = plot_df.plot(
    kind="bar",
    figsize=(14, 7)
)

ax.set_ylabel("Metric score")
ax.set_ylim(0, 1.05)
ax.set_title("V3 Validation Operating Point Comparison")
ax.tick_params(axis="x", rotation=30)
ax.grid(axis="y", alpha=0.2)

plt.tight_layout()

for extension in ["png", "pdf"]:

    plt.savefig(
        FIGURES / f"v3_operating_point_comparison.{extension}",
        dpi=300,
        bbox_inches="tight"
    )

plt.close()

# ============================================================
# FIGURE 3: OPTIMIZED CLASS PERFORMANCE
# ============================================================

plot_df = final_df.set_index("finding")[
    ["precision", "sensitivity", "specificity", "F1"]
]

ax = plot_df.plot(
    kind="bar",
    figsize=(14, 7)
)

ax.set_ylabel("Metric score")
ax.set_ylim(0, 1.05)
ax.set_title("V3 Optimized Validation Performance")
ax.tick_params(axis="x", rotation=30)
ax.grid(axis="y", alpha=0.2)

plt.tight_layout()

for extension in ["png", "pdf"]:

    plt.savefig(
        FIGURES / f"v3_optimized_class_performance.{extension}",
        dpi=300,
        bbox_inches="tight"
    )

plt.close()

# ============================================================
# FINAL OUTPUT
# ============================================================

print("\nOPERATING POINT COMPARISON")
print("=" * 100)

print(
    comparison[
        [
            "strategy",
            "micro_f1",
            "macro_f1",
            "abnormal_flagging_sensitivity",
            "all_zero_label_specificity",
            "image_false_positive_rate",
            "image_balanced_accuracy"
        ]
    ].round(4).to_string(index=False)
)

print("\nFINAL CLASS-SPECIFIC THRESHOLDS")
print("=" * 75)

for disease, threshold in final_thresholds.items():

    if threshold is None:

        print(
            f"{disease:22s}: ABSTAIN"
        )

    else:

        print(
            f"{disease:22s}: {threshold:.6f}"
        )

print("\nFINAL VALIDATION PERFORMANCE")
print("=" * 75)

print(
    final_df.round(4).to_string(index=False)
)

print("\nSelection status:", selection_status)
print("Selected multiplier:", best_multiplier)

print("\nTASK 15 COMPLETE")
print("TASK 16 COMPLETE")

print("\nResults:", OUTPUT)
print("Figures:", FIGURES)

print(
    "\nNOTE: Platt scaling and threshold selection "
    "used the same validation data. These results "
    "are exploratory and may be optimistic."
)

print(
    "The minimum class support and sensitivity/"
    "specificity targets are experimental design "
    "choices, not clinically validated requirements."
)

print(
    "Unsupported classes require abstention. "
    "They must not be interpreted as disease absent."
)

print(
    "The test set was not accessed. Freeze this "
    "configuration before independent evaluation."
)

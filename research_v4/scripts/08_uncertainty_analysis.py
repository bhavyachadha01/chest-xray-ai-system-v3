from pathlib import Path
import json

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.metrics import f1_score

ROOT = Path.cwd()
INPUT = ROOT / "results/v3"
OUTPUT = ROOT / "research_v4/results"
FIGURES = ROOT / "research_v4/figures"

OUTPUT.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)

with open(
    OUTPUT / "v3_optimized_thresholds.json",
    encoding="utf-8"
) as f:
    config = json.load(f)

CLASSES = config["classes"]
THRESHOLDS = config["final_thresholds"]

y_true = np.load(
    INPUT / "classifier_v3_val_labels.npy",
    allow_pickle=False
)

y_prob = np.load(
    OUTPUT / "v3_val_platt_probabilities.npy",
    allow_pickle=False
)

assert y_true.shape == y_prob.shape
assert y_true.ndim == 2
assert y_true.shape[1] == len(CLASSES)
assert np.isin(y_true, [0, 1]).all()
assert np.isfinite(y_prob).all()
assert ((y_prob >= 0) & (y_prob <= 1)).all()

# Decision codes:
#  1 = possible finding
#  0 = no finding flagged
# -1 = abstain / uncertain

supported = [
    i for i, name in enumerate(CLASSES)
    if THRESHOLDS[name] is not None
]

if not supported:
    raise RuntimeError("No supported classes.")

# Experimental targets, not clinical requirements.
MIN_COVERAGE = 0.70
TARGET_SELECTIVE_ERROR = 0.10

MARGINS = np.linspace(0, 2.0, 81)

EPS = 1e-7

def logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def safe_div(a, b):
    return float(a / b) if b else np.nan

# ============================================================
# SELECTIVE DECISION FUNCTION
# ============================================================

def selective_predict(probabilities, margin):

    decisions = np.full(
        probabilities.shape,
        -1,
        dtype=int
    )

    for i, disease in enumerate(CLASSES):

        threshold = THRESHOLDS[disease]

        if threshold is None:
            continue

        center = logit(threshold)

        lower = sigmoid(center - margin)
        upper = sigmoid(center + margin)

        decisions[
            probabilities[:, i] < lower,
            i
        ] = 0

        decisions[
            probabilities[:, i] >= upper,
            i
        ] = 1

    return decisions

# ============================================================
# SELECTIVE PERFORMANCE
# ============================================================

def evaluate_decisions(decisions):

    actual = y_true[:, supported]
    predicted = decisions[:, supported]

    accepted = predicted != -1

    coverage = float(accepted.mean())

    errors = (
        (actual != predicted)
        & accepted
    )

    selective_error = safe_div(
        errors.sum(),
        accepted.sum()
    )

    selective_f1 = (
        f1_score(
            actual[accepted],
            predicted[accepted],
            zero_division=0
        )
        if accepted.any()
        else np.nan
    )

    positive_mask = actual == 1
    negative_mask = actual == 0

    tp = int(
        ((actual == 1) & (predicted == 1)).sum()
    )

    tn = int(
        ((actual == 0) & (predicted == 0)).sum()
    )

    fp = int(
        ((actual == 0) & (predicted == 1)).sum()
    )

    fn = int(
        ((actual == 1) & (predicted == 0)).sum()
    )

    abstained_positive = int(
        (positive_mask & ~accepted).sum()
    )

    abstained_negative = int(
        (negative_mask & ~accepted).sum()
    )

    # Include abstained positives in the denominator.
    # Prevent abstention from hiding missed findings.

    effective_sensitivity = safe_div(
        tp,
        positive_mask.sum()
    )

    effective_specificity = safe_div(
        tn,
        negative_mask.sum()
    )

    return {
        "coverage": coverage,
        "abstention_rate": 1 - coverage,
        "selective_error": selective_error,
        "selective_f1": selective_f1,
        "selective_sensitivity": safe_div(tp, tp + fn),
        "selective_specificity": safe_div(tn, tn + fp),
        "effective_sensitivity": effective_sensitivity,
        "effective_specificity": effective_specificity,
        "positive_coverage": safe_div(
            (positive_mask & accepted).sum(),
            positive_mask.sum()
        ),
        "negative_coverage": safe_div(
            (negative_mask & accepted).sum(),
            negative_mask.sum()
        ),
        "TP": tp,
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "abstained_positive": abstained_positive,
        "abstained_negative": abstained_negative
    }

# ============================================================
# VALIDATION-ONLY MARGIN SEARCH
# ============================================================

rows = []

for margin in MARGINS:

    decisions = selective_predict(
        y_prob,
        margin
    )

    rows.append({
        "margin": float(margin),
        **evaluate_decisions(decisions)
    })

sweep = pd.DataFrame(rows)

sweep.to_csv(
    OUTPUT / "v3_uncertainty_margin_sweep.csv",
    index=False
)

eligible = sweep[
    (sweep["coverage"] >= MIN_COVERAGE)
    &
    (
        sweep["selective_error"]
        <= TARGET_SELECTIVE_ERROR
    )
]

if not eligible.empty:

    selected = eligible.sort_values(
        [
            "selective_f1",
            "effective_sensitivity",
            "coverage"
        ],
        ascending=False
    ).iloc[0]

    status = "experimental_targets_met"

else:

    fallback = sweep[
        sweep["coverage"] >= MIN_COVERAGE
    ]

    if fallback.empty:
        raise RuntimeError("No eligible coverage.")

    selected = fallback.sort_values(
        [
            "selective_f1",
            "effective_sensitivity",
            "coverage"
        ],
        ascending=False
    ).iloc[0]

    status = "targets_not_met_f1_fallback"

best_margin = float(selected["margin"])

final_decisions = selective_predict(
    y_prob,
    best_margin
)

np.save(
    OUTPUT / "v3_selective_val_predictions.npy",
    final_decisions
)

# ============================================================
# PER-CLASS RESULTS
# ============================================================

class_rows = []
boundaries = {}

for i, disease in enumerate(CLASSES):

    threshold = THRESHOLDS[disease]

    actual = y_true[:, i]
    predicted = final_decisions[:, i]

    if threshold is None:

        boundaries[disease] = {
            "lower": None,
            "upper": None,
            "status": "always_abstain"
        }

        class_rows.append({
            "finding": disease,
            "status": "insufficient_support",
            "coverage": 0.0,
            "abstention_rate": 1.0,
            "abstained_positive": int(actual.sum()),
            "abstained_negative": int(
                (actual == 0).sum()
            )
        })

        continue

    center = logit(threshold)

    lower = float(
        sigmoid(center - best_margin)
    )

    upper = float(
        sigmoid(center + best_margin)
    )

    boundaries[disease] = {
        "lower": lower,
        "upper": upper,
        "status": "experimental"
    }

    accepted = predicted != -1

    tp = int(
        ((actual == 1) & (predicted == 1)).sum()
    )

    tn = int(
        ((actual == 0) & (predicted == 0)).sum()
    )

    fp = int(
        ((actual == 0) & (predicted == 1)).sum()
    )

    fn = int(
        ((actual == 1) & (predicted == 0)).sum()
    )

    class_rows.append({
        "finding": disease,
        "status": "experimental",
        "lower_threshold": lower,
        "upper_threshold": upper,
        "coverage": accepted.mean(),
        "abstention_rate": (~accepted).mean(),
        "TP": tp,
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "selective_precision": safe_div(tp, tp + fp),
        "selective_sensitivity": safe_div(tp, tp + fn),
        "selective_specificity": safe_div(tn, tn + fp),
        "effective_sensitivity": safe_div(
            tp, (actual == 1).sum()
        ),
        "effective_specificity": safe_div(
            tn, (actual == 0).sum()
        ),
        "abstained_positive": int(
            ((actual == 1) & ~accepted).sum()
        ),
        "abstained_negative": int(
            ((actual == 0) & ~accepted).sum()
        )
    })

class_df = pd.DataFrame(class_rows)

class_df.to_csv(
    OUTPUT / "v3_uncertainty_class_metrics.csv",
    index=False
)

# ============================================================
# SAVE FROZEN CONFIGURATION
# ============================================================

configuration = {
    "model": "best_classifier_v3.pth",
    "calibration": "platt",
    "selection_dataset": "validation_only",
    "classes": CLASSES,
    "margin_type": "symmetric_calibrated_logit_margin",
    "selected_margin": best_margin,
    "minimum_coverage": MIN_COVERAGE,
    "target_selective_error": TARGET_SELECTIVE_ERROR,
    "selection_status": status,
    "decision_boundaries": boundaries,
    "unsupported_class_action": "always_abstain",
    "clinical_validation": False
}

with open(
    OUTPUT / "v3_uncertainty_config.json",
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
# IMAGE-LEVEL DECISION STATES
# ============================================================

# Restrict this analysis to supported classes.
# Unsupported findings always require separate review.

supported_decisions = final_decisions[:, supported]

possible = (
    supported_decisions == 1
).any(axis=1)

uncertain = (
    (~possible)
    &
    (supported_decisions == -1).any(axis=1)
)

no_flag = (
    (~possible)
    &
    (~uncertain)
)

image_states = pd.DataFrame({
    "array_row_index": np.arange(len(y_true)),
    "state": np.select(
        [possible, uncertain],
        ["possible_finding", "uncertain"],
        default="no_supported_finding_flagged"
    ),
    "reference_has_supported_positive": (
        y_true[:, supported].sum(axis=1) > 0
    ),
    "reference_has_unsupported_positive": (
        y_true[:, [
            i for i in range(len(CLASSES))
            if i not in supported
        ]].sum(axis=1) > 0
    )
})

image_states.to_csv(
    OUTPUT / "v3_uncertainty_image_states.csv",
    index=False
)

# ============================================================
# FIGURE 1: RISK-COVERAGE CURVE
# ============================================================

fig, ax = plt.subplots(figsize=(9, 6))

ax.plot(
    sweep["coverage"],
    sweep["selective_error"],
    linewidth=2,
    label="Validation risk-coverage"
)

ax.scatter(
    selected["coverage"],
    selected["selective_error"],
    s=80,
    label="Selected operating point"
)

ax.set_xlabel("Coverage")
ax.set_ylabel("Selective classification error")
ax.set_title("V3 Selective Prediction: Risk-Coverage")
ax.grid(alpha=0.2)
ax.legend()

fig.tight_layout()

for ext in ["png", "pdf"]:
    fig.savefig(
        FIGURES / f"v3_risk_coverage_curve.{ext}",
        dpi=300,
        bbox_inches="tight"
    )

plt.close(fig)

# ============================================================
# FIGURE 2: ABSTENTION TRADE-OFF
# ============================================================

fig, ax = plt.subplots(figsize=(11, 7))

for metric in [
    "coverage",
    "selective_f1",
    "selective_sensitivity",
    "effective_sensitivity",
    "effective_specificity"
]:

    ax.plot(
        sweep["margin"],
        sweep[metric],
        label=metric.replace("_", " ").title()
    )

ax.axvline(
    best_margin,
    linestyle="--",
    label="Selected margin"
)

ax.set_xlabel("Calibrated logit margin")
ax.set_ylabel("Metric score")
ax.set_ylim(0, 1.05)
ax.set_title("Uncertainty and Abstention Trade-off")
ax.grid(alpha=0.2)
ax.legend()

fig.tight_layout()

for ext in ["png", "pdf"]:
    fig.savefig(
        FIGURES / f"v3_abstention_tradeoff.{ext}",
        dpi=300,
        bbox_inches="tight"
    )

plt.close(fig)

# ============================================================
# FIGURE 3: CLASS COVERAGE
# ============================================================

ax = class_df.set_index("finding")[
    ["coverage", "abstention_rate"]
].plot(
    kind="bar",
    stacked=True,
    figsize=(12, 6)
)

ax.set_ylabel("Fraction of validation examples")
ax.set_title("V3 Class-wise Coverage and Abstention")
ax.tick_params(axis="x", rotation=30)
ax.set_ylim(0, 1.05)

plt.tight_layout()

for ext in ["png", "pdf"]:
    plt.savefig(
        FIGURES / f"v3_class_abstention.{ext}",
        dpi=300,
        bbox_inches="tight"
    )

plt.close()

# ============================================================
# FINAL SUMMARY
# ============================================================

summary = {
    "validation_images": len(y_true),
    "supported_classes": len(supported),
    "selection_status": status,
    "possible_finding_images": int(possible.sum()),
    "uncertain_images": int(uncertain.sum()),
    "no_supported_finding_flagged_images": int(no_flag.sum()),
    **selected.to_dict()
}

pd.DataFrame([summary]).to_csv(
    OUTPUT / "v3_uncertainty_summary.csv",
    index=False
)

print("=" * 75)
print("TASK 17: UNCERTAINTY ANALYSIS")
print("=" * 75)

print("\nSELECTED OPERATING POINT")

for key, value in summary.items():

    if isinstance(value, (float, np.floating)):
        print(f"{key:40s}: {value:.4f}")
    else:
        print(f"{key:40s}: {value}")

print("\nPER-CLASS RESULTS")
print(class_df.round(4).to_string(index=False))

print("\nTASK 17 COMPLETE")

print("Results:", OUTPUT)
print("Figures:", FIGURES)

print("\nLIMITATIONS:")
print("Validation-only exploratory optimization.")
print("No test data used for selecting margins.")
print("Selective error may hide rare positive-class errors.")
print("Effective sensitivity includes abstained positives.")
print("This margin is a decision rule, not a validated")
print("estimate of epistemic or aleatoric uncertainty.")
print("No finding flagged does not establish normality.")
print("Do not deploy for clinical decision-making.")

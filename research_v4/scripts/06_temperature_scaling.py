from pathlib import Path
import json

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scipy.special import expit, logit
from scipy.optimize import minimize_scalar

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    brier_score_loss,
    log_loss,
    roc_auc_score
)
from sklearn.calibration import calibration_curve

# ============================================================
# SETTINGS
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

EPS = 1e-7
N_BINS = 10

# Conservative minimum support for class-specific fitting.
MIN_POSITIVES = 10
MIN_NEGATIVES = 10

# ============================================================
# LOAD VALIDATION DATA ONLY
# ============================================================

y_true = np.load(
    INPUT / "classifier_v3_val_labels.npy",
    allow_pickle=False
)

y_prob = np.load(
    INPUT / "classifier_v3_val_probabilities.npy",
    allow_pickle=False
).astype(float)

assert y_true.shape == y_prob.shape
assert y_true.ndim == 2
assert y_true.shape[1] == len(CLASSES)
assert np.isin(y_true, [0, 1]).all()
assert np.isfinite(y_prob).all()
assert ((y_prob >= 0) & (y_prob <= 1)).all()

# Recover approximate logits from saved sigmoid scores.
logits = logit(
    np.clip(y_prob, EPS, 1 - EPS)
)

print("=" * 70)
print("V3 POST-HOC CALIBRATION")
print("=" * 70)

print("Validation images:", len(y_true))
print("No neural-network training required.")

# ============================================================
# CALIBRATION METRICS
# ============================================================

def calculate_ece(labels, probabilities):

    edges = np.linspace(0, 1, N_BINS + 1)

    ece = 0.0

    for i in range(N_BINS):

        lower = edges[i]
        upper = edges[i + 1]

        if i == N_BINS - 1:
            mask = (
                (probabilities >= lower)
                & (probabilities <= upper)
            )
        else:
            mask = (
                (probabilities >= lower)
                & (probabilities < upper)
            )

        if not mask.any():
            continue

        gap = abs(
            probabilities[mask].mean()
            - labels[mask].mean()
        )

        ece += mask.mean() * gap

    return float(ece)


def get_metrics(labels, probabilities):

    return {
        "brier": float(
            brier_score_loss(labels, probabilities)
        ),
        "ECE": calculate_ece(
            labels, probabilities
        ),
        "NLL": float(
            log_loss(
                labels,
                np.clip(probabilities, EPS, 1 - EPS),
                labels=[0, 1]
            )
        ),
        "AUROC": (
            float(roc_auc_score(labels, probabilities))
            if len(np.unique(labels)) == 2
            else np.nan
        )
    }

# ============================================================
# TEMPERATURE SCALING
# ============================================================

def fit_temperature(labels, class_logits):

    def objective(log_temperature):

        temperature = np.exp(log_temperature)

        probabilities = expit(
            class_logits / temperature
        )

        return log_loss(
            labels,
            np.clip(probabilities, EPS, 1 - EPS),
            labels=[0, 1]
        )

    result = minimize_scalar(
        objective,
        bounds=(-4, 4),
        method="bounded"
    )

    if not result.success:
        raise RuntimeError(
            "Temperature optimization failed."
        )

    return float(np.exp(result.x))

# ============================================================
# FIT CALIBRATION MODELS
# ============================================================

temperature_probs = y_prob.copy()
platt_probs = y_prob.copy()

parameters = {}
rows = []

for i, disease in enumerate(CLASSES):

    labels = y_true[:, i]
    class_logits = logits[:, i]

    positives = int(labels.sum())
    negatives = len(labels) - positives

    print("\nFinding:", disease)
    print("Positive examples:", positives)

    if (
        positives < MIN_POSITIVES
        or negatives < MIN_NEGATIVES
    ):

        print(
            "Insufficient class support. "
            "Keeping original scores."
        )

        temperature = 1.0
        slope = 1.0
        intercept = 0.0
        status = "insufficient_support"

    else:

        # Method 1: Temperature scaling
        temperature = fit_temperature(
            labels,
            class_logits
        )

        temperature_probs[:, i] = expit(
            class_logits / temperature
        )

        # Method 2: Regularized Platt scaling
        calibrator = LogisticRegression(
            C=1.0,
            solver="lbfgs",
            max_iter=2000,
            random_state=42
        )

        calibrator.fit(
            class_logits.reshape(-1, 1),
            labels
        )

        slope = float(
            calibrator.coef_[0, 0]
        )

        intercept = float(
            calibrator.intercept_[0]
        )

        # Avoid reversing the original ranking.
        if slope <= 0:

            print(
                "Non-positive Platt slope. "
                "Using identity mapping instead."
            )

            slope = 1.0
            intercept = 0.0
            status = "platt_identity_fallback"

        else:

            status = "fitted"

        platt_probs[:, i] = expit(
            slope * class_logits + intercept
        )

    parameters[disease] = {
        "positive_samples": positives,
        "negative_samples": negatives,
        "temperature": temperature,
        "platt_slope": slope,
        "platt_intercept": intercept,
        "status": status
    }

    methods = {
        "original": y_prob[:, i],
        "temperature": temperature_probs[:, i],
        "platt": platt_probs[:, i]
    }

    for method, probabilities in methods.items():

        metrics = get_metrics(
            labels,
            probabilities
        )

        rows.append({
            "finding": disease,
            "method": method,
            "positive_samples": positives,
            "status": status,
            **metrics
        })

# ============================================================
# SAVE CALIBRATION PARAMETERS
# ============================================================

configuration = {
    "model": "best_classifier_v3.pth",
    "fitted_on": "V3 validation data",
    "classes": CLASSES,
    "minimum_positive_samples": MIN_POSITIVES,
    "minimum_negative_samples": MIN_NEGATIVES,
    "probability_clip": EPS,
    "parameters": parameters
}

with open(
    OUTPUT / "v3_calibration_parameters.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        configuration,
        f,
        indent=4
    )

np.save(
    OUTPUT / "v3_val_temperature_probabilities.npy",
    temperature_probs
)

np.save(
    OUTPUT / "v3_val_platt_probabilities.npy",
    platt_probs
)

# ============================================================
# METRIC COMPARISON
# ============================================================

metrics_df = pd.DataFrame(rows)

metrics_df.to_csv(
    OUTPUT / "v3_calibration_method_comparison.csv",
    index=False
)

summary = metrics_df.groupby("method")[
    ["brier", "ECE", "NLL", "AUROC"]
].mean()

summary.to_csv(
    OUTPUT / "v3_calibration_method_summary.csv"
)

# ============================================================
# RELIABILITY DIAGRAMS
# ============================================================

fig, axes = plt.subplots(
    2, 4,
    figsize=(18, 9)
)

for i, disease in enumerate(CLASSES):

    ax = axes.flat[i]

    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Perfect calibration"
    )

    methods = {
        "Original": y_prob[:, i],
        "Temperature": temperature_probs[:, i],
        "Platt": platt_probs[:, i]
    }

    for name, probabilities in methods.items():

        observed, predicted = calibration_curve(
            y_true[:, i],
            probabilities,
            n_bins=N_BINS,
            strategy="uniform"
        )

        ax.plot(
            predicted,
            observed,
            marker="o",
            label=name
        )

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    ax.set_title(
        disease.replace("_", " ").title()
    )

    ax.set_xlabel("Mean predicted score")
    ax.set_ylabel("Observed positive frequency")
    ax.grid(alpha=0.2)

    if i == 0:
        ax.legend(fontsize=8)

fig.suptitle(
    "V3 Calibration Methods: Validation Fit",
    fontsize=17
)

fig.tight_layout()

fig.savefig(
    FIGURES / "v3_calibration_methods.png",
    dpi=300,
    bbox_inches="tight"
)

fig.savefig(
    FIGURES / "v3_calibration_methods.pdf",
    bbox_inches="tight"
)

plt.close(fig)

# ============================================================
# SUMMARY FIGURE
# ============================================================

ax = summary[["brier", "ECE"]].plot(
    kind="bar",
    figsize=(9, 6)
)

ax.set_ylabel("Calibration error")
ax.set_title("V3 Calibration Method Comparison")
ax.tick_params(axis="x", rotation=0)
ax.grid(axis="y", alpha=0.2)

plt.tight_layout()

plt.savefig(
    FIGURES / "v3_calibration_before_after.png",
    dpi=300,
    bbox_inches="tight"
)

plt.savefig(
    FIGURES / "v3_calibration_before_after.pdf",
    bbox_inches="tight"
)

plt.close()

# ============================================================
# PRINT RESULTS
# ============================================================

print("\nPER-CLASS CALIBRATION RESULTS")
print("=" * 70)

print(
    metrics_df.round(4).to_string(index=False)
)

print("\nOVERALL CALIBRATION COMPARISON")
print("=" * 70)

print(summary.round(4).to_string())

print("\nCALIBRATION FIT COMPLETE")

print("Parameters saved.")
print("Calibrated validation scores saved.")
print("Comparison figures saved.")

print(
    "\nIMPORTANT: These are in-sample validation "
    "calibration results."
)

print(
    "They do not independently demonstrate "
    "generalization or clinical calibration."
)

print(
    "The test set has not been used for fitting "
    "or selecting calibration parameters."
)

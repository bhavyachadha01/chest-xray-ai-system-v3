from pathlib import Path
import json
import numpy as np
import pandas as pd

from scipy.special import expit, logit

from sklearn.metrics import (
    brier_score_loss,
    log_loss,
    roc_auc_score,
    f1_score,
    confusion_matrix
)

ROOT = Path.cwd()
INPUT = ROOT / "results/v3"
OUTPUT = ROOT / "research_v4/results"

with open(OUTPUT / "v3_calibration_parameters.json") as f:
    calibration = json.load(f)

with open(OUTPUT / "v3_optimized_thresholds.json") as f:
    thresholds = json.load(f)

with open(OUTPUT / "v3_uncertainty_config.json") as f:
    uncertainty = json.load(f)

CLASSES = calibration["classes"]

assert thresholds["classes"] == CLASSES
assert uncertainty["classes"] == CLASSES

y = np.load(
    INPUT / "classifier_v3_test_labels.npy",
    allow_pickle=False
)

p = np.load(
    INPUT / "classifier_v3_test_probabilities.npy",
    allow_pickle=False
).astype(float)

original_predictions = np.load(
    INPUT / "classifier_v3_test_predictions.npy",
    allow_pickle=False
)

assert y.shape == p.shape == original_predictions.shape
assert y.ndim == 2
assert y.shape[1] == len(CLASSES)
assert np.isin(y, [0, 1]).all()
assert np.isin(original_predictions, [0, 1]).all()
assert np.isfinite(p).all()
assert ((p >= 0) & (p <= 1)).all()

EPS = calibration["probability_clip"]

z = logit(np.clip(p, EPS, 1-EPS))

platt = p.copy()
temperature = p.copy()

for i, disease in enumerate(CLASSES):

    params = calibration["parameters"][disease]

    temperature[:, i] = expit(
        z[:, i] / params["temperature"]
    )

    platt[:, i] = expit(
        params["platt_slope"] * z[:, i]
        + params["platt_intercept"]
    )

def ece(actual, scores):

    total = 0.0

    edges = np.linspace(0, 1, 11)

    for i in range(10):

        mask = (
            (scores >= edges[i])
            &
            (
                (scores <= edges[i+1])
                if i == 9
                else (scores < edges[i+1])
            )
        )

        if mask.any():

            total += mask.mean() * abs(
                actual[mask].mean()
                - scores[mask].mean()
            )

    return float(total)

rows = []

for method, scores in {
    "original": p,
    "temperature": temperature,
    "platt": platt
}.items():

    for i, disease in enumerate(CLASSES):

        actual = y[:, i]
        prob = scores[:, i]

        rows.append({
            "method": method,
            "finding": disease,
            "brier": brier_score_loss(actual, prob),
            "ECE": ece(actual, prob),
            "NLL": log_loss(
                actual,
                np.clip(prob, EPS, 1-EPS),
                labels=[0, 1]
            ),
            "AUROC": (
                roc_auc_score(actual, prob)
                if len(np.unique(actual)) == 2
                else np.nan
            )
        })

calibration_df = pd.DataFrame(rows)

calibration_df.to_csv(
    OUTPUT / "v3_test_calibration_metrics.csv",
    index=False
)

summary = calibration_df.groupby("method")[
    ["brier", "ECE", "NLL", "AUROC"]
].mean()

summary.to_csv(
    OUTPUT / "v3_test_calibration_summary.csv"
)

print("=" * 70)
print("FROZEN V3 TEST CALIBRATION")
print("=" * 70)

print("Test images:", len(y))
print(summary.round(4).to_string())

# =====================================================
# FROZEN THRESHOLD EVALUATION
# =====================================================

supported = [
    i for i, disease in enumerate(CLASSES)
    if thresholds["final_thresholds"][disease] is not None
]

optimized = np.full(y.shape, -1, dtype=int)

for i in supported:

    threshold = thresholds["final_thresholds"][CLASSES[i]]

    optimized[:, i] = (
        platt[:, i] >= threshold
    ).astype(int)

def divide(a, b):
    return float(a / b) if b else np.nan

def evaluate_binary(predictions):

    actual = y[:, supported]
    predicted = predictions[:, supported]

    actual_image = (
        actual.sum(axis=1) > 0
    ).astype(int)

    predicted_image = (
        predicted.sum(axis=1) > 0
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        actual_image,
        predicted_image,
        labels=[0, 1]
    ).ravel()

    sensitivity = divide(tp, tp+fn)
    specificity = divide(tn, tn+fp)

    return {
        "micro_f1": f1_score(
            actual, predicted,
            average="micro",
            zero_division=0
        ),
        "macro_f1": f1_score(
            actual, predicted,
            average="macro",
            zero_division=0
        ),
        "image_sensitivity": sensitivity,
        "all_zero_label_specificity": specificity,
        "false_positive_rate": divide(fp, fp+tn),
        "balanced_accuracy": (
            sensitivity + specificity
        ) / 2,
        "TP": tp,
        "TN": tn,
        "FP": fp,
        "FN": fn
    }

comparison = pd.DataFrame([
    {
        "method": "original_saved_predictions",
        **evaluate_binary(original_predictions)
    },
    {
        "method": "platt_optimized_thresholds",
        **evaluate_binary(optimized)
    }
])

comparison.to_csv(
    OUTPUT / "v3_test_threshold_comparison.csv",
    index=False
)

print("\nFROZEN TEST THRESHOLD COMPARISON")
print(comparison.round(4).to_string(index=False))

# =====================================================
# FROZEN UNCERTAINTY EVALUATION
# =====================================================

decisions = np.full(y.shape, -1, dtype=int)

for i, disease in enumerate(CLASSES):

    boundary = uncertainty["decision_boundaries"][disease]

    lower = boundary["lower"]
    upper = boundary["upper"]

    if lower is None or upper is None:
        continue

    decisions[platt[:, i] < lower, i] = 0
    decisions[platt[:, i] >= upper, i] = 1

actual = y[:, supported]
predicted = decisions[:, supported]

accepted = predicted != -1

tp = int(((actual == 1) & (predicted == 1)).sum())
tn = int(((actual == 0) & (predicted == 0)).sum())
fp = int(((actual == 0) & (predicted == 1)).sum())
fn = int(((actual == 1) & (predicted == 0)).sum())

possible = (predicted == 1).any(axis=1)

uncertain = (
    ~possible
    & (predicted == -1).any(axis=1)
)

no_flag = ~possible & ~uncertain

result = {
    "test_images": len(y),
    "supported_classes": len(supported),
    "coverage": accepted.mean(),
    "all_eight_class_coverage": (decisions != -1).mean(),
    "abstention_rate": (~accepted).mean(),
    "selective_error": divide(
        fp + fn,
        accepted.sum()
    ),
    "selective_sensitivity": divide(tp, tp+fn),
    "selective_specificity": divide(tn, tn+fp),
    "effective_sensitivity": divide(
        tp, (actual == 1).sum()
    ),
    "effective_specificity": divide(
        tn, (actual == 0).sum()
    ),
    "abstained_positives": int(
        ((actual == 1) & ~accepted).sum()
    ),
    "possible_finding_images": int(possible.sum()),
    "uncertain_images": int(uncertain.sum()),
    "no_supported_finding_flagged_images": int(no_flag.sum())
}

pd.DataFrame([result]).to_csv(
    OUTPUT / "v3_test_uncertainty_metrics.csv",
    index=False
)

np.save(
    OUTPUT / "v3_test_platt_probabilities.npy",
    platt
)

np.save(
    OUTPUT / "v3_test_temperature_probabilities.npy",
    temperature
)

np.save(
    OUTPUT / "v3_test_optimized_predictions.npy",
    optimized
)

np.save(
    OUTPUT / "v3_test_selective_predictions.npy",
    decisions
)

print("\nFROZEN TEST UNCERTAINTY RESULTS")

for key, value in result.items():
    print(f"{key:40s}: {value:.4f}")

print("\nEVALUATION COMPLETE")
print("Results saved:", OUTPUT)

print("\nLIMITATIONS")
print("All parameters were previously selected on validation.")
print("No test-based fitting or threshold changes performed.")
print("Historical test data has already been examined.")
print("A fresh external evaluation is still required.")
print("Threshold comparisons use the same supported classes.")
print("Unsupported findings require separate review.")
print("All-zero labels do not establish clinical normality.")
print("These results do not establish clinical safety.")

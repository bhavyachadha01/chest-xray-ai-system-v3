from pathlib import Path
import numpy as np
import pandas as pd
import json

ROOT = Path.cwd()

RESULT_DIR = ROOT / "research_v4" / "results" / "evaluation"

PREFIX = "aligned_resnet50_weighted_bce_standard_seed42_ep5_FINAL_TEST_test"

labels_file = RESULT_DIR / f"{PREFIX}_labels.npy"
probs_file  = RESULT_DIR / f"{PREFIX}_probabilities.npy"

# Search if exact paths differ
if not labels_file.exists():
    matches = list(ROOT.rglob(f"{PREFIX}*labels.npy"))
    labels_file = matches[0] if matches else None

if not probs_file.exists():
    matches = list(ROOT.rglob(f"{PREFIX}*probabilities.npy"))
    probs_file = matches[0] if matches else None

if labels_file is None or probs_file is None:
    print("ERROR: Final-test labels/probabilities were not found.")
    print()
    print("Possible ResNet50 final-test arrays:")

    for p in ROOT.rglob("*.npy"):
        name = p.name.lower()
        if "resnet50" in name and "test" in name:
            print(" ", p.relative_to(ROOT))

    raise SystemExit(1)


y_true = np.load(labels_file)
y_prob = np.load(probs_file)

if y_true.shape != y_prob.shape:
    print("ERROR: Label/probability shapes do not match.")
    print("Labels:", y_true.shape)
    print("Probabilities:", y_prob.shape)
    raise SystemExit(1)

if y_true.ndim != 2 or y_true.shape[1] != 8:
    print("ERROR: Expected 8-label final-test arrays.")
    print("Shape:", y_true.shape)
    raise SystemExit(1)


# ------------------------------------------------------------
# FROZEN VALIDATION-DERIVED OPERATING RULE
# ------------------------------------------------------------

# Supported classes only.
# Pneumothorax and Nodule intentionally abstain.
thresholds = np.array([
    0.615,      # Atelectasis
    0.630,      # Cardiomegaly
    0.745,      # Emphysema
    0.498,      # Opacity
    np.inf,     # Pneumothorax - abstain
    0.835,      # Pleural Effusion
    np.inf,     # Nodule - abstain
    0.389,      # Scarring
])

supported = np.isfinite(thresholds)

# Ground truth:
# abnormal = at least one positive among all 8 dataset labels.
actual_abnormal = (y_true.sum(axis=1) > 0)

# Application classifier decision:
# abnormal flag = at least one SUPPORTED finding crosses its
# frozen validation-derived operating threshold.
pred_positive = np.zeros_like(y_true, dtype=bool)

for c in range(8):
    if supported[c]:
        pred_positive[:, c] = y_prob[:, c] >= thresholds[c]

pred_abnormal = pred_positive.any(axis=1)


# ------------------------------------------------------------
# BINARY CONFUSION MATRIX
# ------------------------------------------------------------

TP = int(np.sum(actual_abnormal & pred_abnormal))
FN = int(np.sum(actual_abnormal & ~pred_abnormal))
TN = int(np.sum(~actual_abnormal & ~pred_abnormal))
FP = int(np.sum(~actual_abnormal & pred_abnormal))

abnormal_n = int(actual_abnormal.sum())
normal_n = int((~actual_abnormal).sum())

sensitivity = TP / (TP + FN) if (TP + FN) else float("nan")
specificity = TN / (TN + FP) if (TN + FP) else float("nan")
fpr = FP / (FP + TN) if (FP + TN) else float("nan")
ppv = TP / (TP + FP) if (TP + FP) else float("nan")
npv = TN / (TN + FN) if (TN + FN) else float("nan")
accuracy = (TP + TN) / len(y_true)


def borderless_table(headers, rows):
    rows = [[str(x) for x in row] for row in rows]

    widths = []

    for i, h in enumerate(headers):
        w = len(str(h))

        for row in rows:
            w = max(w, len(row[i]))

        widths.append(w + 5)

    print("".join(
        str(headers[i]).center(widths[i])
        for i in range(len(headers))
    ))

    for row in rows:
        print("".join(
            row[i].center(widths[i])
            for i in range(len(headers))
        ))


print()
print("Table 22. Final Normal-Abnormal Operating Performance")
print()

borderless_table(
    ["Measure", "Result"],
    [
        ["Test images", len(y_true)],
        ["Abnormal-labelled images", abnormal_n],
        ["Normal-labelled images", normal_n],
        ["Abnormal sensitivity", f"{sensitivity:.4f}"],
        ["Normal specificity", f"{specificity:.4f}"],
        ["False-positive rate", f"{fpr:.4f}"],
        ["Positive predictive value", f"{ppv:.4f}"],
        ["Negative predictive value", f"{npv:.4f}"],
        ["Binary accuracy", f"{accuracy:.4f}"],
    ]
)

print()
print("Table 22B. Normal-Abnormal Confusion Matrix")
print()

borderless_table(
    ["Measure", "Count"],
    [
        ["True positives", TP],
        ["False negatives", FN],
        ["True negatives", TN],
        ["False positives", FP],
    ]
)

print()
print("Model: Frozen aligned ResNet50")
print("Ground-truth abnormality: >=1 positive among the 8 dataset labels")
print("Prediction: >=1 supported finding exceeds its frozen validation threshold")
print("Pneumothorax and Nodule: abstention / excluded from confident positive decisions")
print("Threshold retuning on final test: No")
print()
print("Labels:", labels_file.relative_to(ROOT))
print("Probabilities:", probs_file.relative_to(ROOT))

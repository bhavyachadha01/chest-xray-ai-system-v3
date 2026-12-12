import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    accuracy_score,
    roc_auc_score
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from predict_disease import predict_diseases


# ============================================================
# SETTINGS
# ============================================================

DATA_CSV = PROJECT_ROOT / "processed" / "classifier_v2_val.csv"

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

UNCERTAINTY_MARGIN = 0.03


# ============================================================
# LOAD DATA
# ============================================================

df = pd.read_csv(DATA_CSV)

print("=" * 80)
print("FINAL CLASSIFIER TEST")
print("=" * 80)

print("Images:", len(df))
print()


all_true = []
all_pred = []
all_prob = []

normal_total = 0
normal_false_positive = 0

abnormal_total = 0
abnormal_detected = 0

uncertain_count = 0


# ============================================================
# TEST EVERY IMAGE
# ============================================================

for index, row in df.iterrows():

    image_path = row["image_path"]

    results = predict_diseases(
        image_path
    )

    result_map = {
        r["finding"]: r
        for r in results
    }

    true_labels = np.array(
        [
            int(row[c])
            for c in CLASSES
        ]
    )

    probabilities = np.array(
        [
            result_map[c]["probability"]
            for c in CLASSES
        ]
    )

    thresholds = np.array(
        [
            result_map[c]["threshold"]
            for c in CLASSES
        ]
    )


    # ========================================================
    # FINAL APP DECISION RULE
    # ========================================================

    positive_predictions = (
        probabilities
        >=
        (
            thresholds
            +
            UNCERTAINTY_MARGIN
        )
    ).astype(int)


    uncertain = np.logical_and(
        probabilities
        >=
        (
            thresholds
            -
            UNCERTAINTY_MARGIN
        ),
        probabilities
        <
        (
            thresholds
            +
            UNCERTAINTY_MARGIN
        )
    )


    if uncertain.any():
        uncertain_count += 1


    # ========================================================
    # NORMAL / ABNORMAL IMAGE CHECK
    # ========================================================

    is_abnormal = (
        true_labels.sum() > 0
    )

    predicted_abnormal = (
        positive_predictions.sum() > 0
    )


    if is_abnormal:

        abnormal_total += 1

        if predicted_abnormal:
            abnormal_detected += 1

    else:

        normal_total += 1

        if predicted_abnormal:
            normal_false_positive += 1


    all_true.append(
        true_labels
    )

    all_pred.append(
        positive_predictions
    )

    all_prob.append(
        probabilities
    )


    if (
        (index + 1) % 25 == 0
        or
        (index + 1) == len(df)
    ):

        print(
            f"Processed "
            f"{index + 1}/{len(df)}"
        )


# ============================================================
# ARRAYS
# ============================================================

y_true = np.array(all_true)
y_pred = np.array(all_pred)
y_prob = np.array(all_prob)


# ============================================================
# OVERALL METRICS
# ============================================================

exact_accuracy = accuracy_score(
    y_true,
    y_pred
)

micro_precision = precision_score(
    y_true,
    y_pred,
    average="micro",
    zero_division=0
)

micro_recall = recall_score(
    y_true,
    y_pred,
    average="micro",
    zero_division=0
)

micro_f1 = f1_score(
    y_true,
    y_pred,
    average="micro",
    zero_division=0
)

macro_precision = precision_score(
    y_true,
    y_pred,
    average="macro",
    zero_division=0
)

macro_recall = recall_score(
    y_true,
    y_pred,
    average="macro",
    zero_division=0
)

macro_f1 = f1_score(
    y_true,
    y_pred,
    average="macro",
    zero_division=0
)


try:

    macro_auc = roc_auc_score(
        y_true,
        y_prob,
        average="macro"
    )

except ValueError:

    macro_auc = float("nan")


# ============================================================
# NORMAL / ABNORMAL PERFORMANCE
# ============================================================

normal_correct = (
    normal_total
    -
    normal_false_positive
)

normal_specificity = (
    normal_correct / normal_total
    if normal_total > 0
    else 0
)

abnormal_detection_rate = (
    abnormal_detected / abnormal_total
    if abnormal_total > 0
    else 0
)


# ============================================================
# PRINT OVERALL RESULTS
# ============================================================

print()
print("=" * 80)
print("FINAL RESULTS")
print("=" * 80)

print(
    f"Exact-match Accuracy: "
    f"{exact_accuracy:.4f}"
)

print()

print("MICRO")
print(
    f"Precision: {micro_precision:.4f}"
)
print(
    f"Recall:    {micro_recall:.4f}"
)
print(
    f"F1:        {micro_f1:.4f}"
)

print()

print("MACRO")
print(
    f"Precision: {macro_precision:.4f}"
)
print(
    f"Recall:    {macro_recall:.4f}"
)
print(
    f"F1:        {macro_f1:.4f}"
)
print(
    f"ROC-AUC:   {macro_auc:.4f}"
)


# ============================================================
# NORMAL / ABNORMAL SUMMARY
# ============================================================

print()
print("=" * 80)
print("NORMAL / ABNORMAL IMAGE RESULTS")
print("=" * 80)

print(
    "Normal images:",
    normal_total
)

print(
    "Normal correctly not flagged:",
    normal_correct
)

print(
    "Normal false-positive images:",
    normal_false_positive
)

print(
    f"Normal-image specificity: "
    f"{normal_specificity:.4f}"
)

print()

print(
    "Abnormal images:",
    abnormal_total
)

print(
    "Abnormal images with at least "
    "one detected finding:",
    abnormal_detected
)

print(
    f"Abnormal-image detection rate: "
    f"{abnormal_detection_rate:.4f}"
)

print()

print(
    "Images entering uncertainty zone:",
    uncertain_count
)


# ============================================================
# PER-CLASS RESULTS
# ============================================================

print()
print("=" * 80)
print("PER-CLASS RESULTS")
print("=" * 80)


rows = []


for i, class_name in enumerate(CLASSES):

    precision = precision_score(
        y_true[:, i],
        y_pred[:, i],
        zero_division=0
    )

    recall = recall_score(
        y_true[:, i],
        y_pred[:, i],
        zero_division=0
    )

    f1 = f1_score(
        y_true[:, i],
        y_pred[:, i],
        zero_division=0
    )

    accuracy = accuracy_score(
        y_true[:, i],
        y_pred[:, i]
    )


    try:

        auc = roc_auc_score(
            y_true[:, i],
            y_prob[:, i]
        )

    except ValueError:

        auc = float("nan")


    rows.append({
        "class": class_name,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "roc_auc": auc
    })


results_df = pd.DataFrame(
    rows
)


print(
    results_df.to_string(
        index=False,
        float_format=lambda x:
            f"{x:.4f}"
    )
)


# ============================================================
# SAVE RESULTS
# ============================================================

RESULT_PATH = (
    PROJECT_ROOT
    / "results"
    / "final_classifier_test.csv"
)

results_df.to_csv(
    RESULT_PATH,
    index=False
)


print()
print("=" * 80)
print("TEST COMPLETE")
print("=" * 80)

print(
    "Saved:",
    RESULT_PATH
)

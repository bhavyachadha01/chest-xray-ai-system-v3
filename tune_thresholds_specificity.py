import numpy as np
import pandas as pd

from sklearn.metrics import confusion_matrix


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

TARGET_SPECIFICITY = 0.95

LABEL_PATH = "results/classifier_v2_labels.npy"
PROB_PATH = "results/classifier_v2_probabilities.npy"


# ============================================================
# LOAD SAVED VALIDATION RESULTS
# ============================================================

y_true = np.load(LABEL_PATH)
y_prob = np.load(PROB_PATH)

rows = []

print()
print("=" * 80)
print("HIGH-SPECIFICITY THRESHOLD TUNING")
print("=" * 80)

print(
    f"Target specificity: "
    f"{TARGET_SPECIFICITY * 100:.0f}%"
)

print()


# ============================================================
# FIND THRESHOLD FOR EACH CLASS
# ============================================================

for i, class_name in enumerate(CLASSES):

    true = y_true[:, i]
    prob = y_prob[:, i]

    best_result = None

    # Search from 0.10 to 0.95
    for threshold in np.arange(
        0.10,
        0.951,
        0.005
    ):

        prediction = (
            prob >= threshold
        ).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            true,
            prediction,
            labels=[0, 1]
        ).ravel()

        specificity = (
            tn / (tn + fp)
            if (tn + fp) > 0
            else 0.0
        )

        sensitivity = (
            tp / (tp + fn)
            if (tp + fn) > 0
            else 0.0
        )

        precision = (
            tp / (tp + fp)
            if (tp + fp) > 0
            else 0.0
        )

        # Choose the LOWEST threshold that achieves
        # at least the target specificity.
        #
        # This keeps sensitivity as high as possible
        # while reducing false positives.
        if specificity >= TARGET_SPECIFICITY:

            best_result = {
                "class": class_name,
                "threshold": float(threshold),
                "specificity": specificity,
                "sensitivity": sensitivity,
                "precision": precision,
                "tn": int(tn),
                "fp": int(fp),
                "fn": int(fn),
                "tp": int(tp)
            }

            break


    # --------------------------------------------------------
    # FALLBACK
    # --------------------------------------------------------

    if best_result is None:

        threshold = 0.95

        prediction = (
            prob >= threshold
        ).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            true,
            prediction,
            labels=[0, 1]
        ).ravel()

        specificity = (
            tn / (tn + fp)
            if (tn + fp) > 0
            else 0.0
        )

        sensitivity = (
            tp / (tp + fn)
            if (tp + fn) > 0
            else 0.0
        )

        precision = (
            tp / (tp + fp)
            if (tp + fp) > 0
            else 0.0
        )

        best_result = {
            "class": class_name,
            "threshold": threshold,
            "specificity": specificity,
            "sensitivity": sensitivity,
            "precision": precision,
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp)
        }


    rows.append(best_result)


    print(
        f"{class_name:20s} "
        f"threshold={best_result['threshold']:.3f} | "
        f"specificity={best_result['specificity']:.3f} | "
        f"sensitivity={best_result['sensitivity']:.3f} | "
        f"precision={best_result['precision']:.3f}"
    )


# ============================================================
# SAVE
# ============================================================

results_df = pd.DataFrame(rows)

results_df.to_csv(
    "results/classifier_v2_specificity_thresholds.csv",
    index=False
)


print()
print("=" * 80)
print("COMPLETE")
print("=" * 80)

print(
    "Saved: "
    "results/classifier_v2_specificity_thresholds.csv"
)
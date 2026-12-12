import numpy as np
from sklearn.metrics import precision_score, recall_score, f1_score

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

y = np.load(
    "results/classifier_v2_labels.npy"
).astype(int)

p = np.load(
    "results/classifier_v2_probabilities.npy"
)

# Candidate base thresholds centered around the
# current 85%-specificity operating point.
BASE = np.array([
    0.575,
    0.635,
    0.520,
    0.600,
    0.255,
    0.590,
    0.560,
    0.505
])

abnormal = y.any(axis=1)
normal = ~abnormal

print("=" * 90)
print("FINAL PARAMETER SEARCH")
print("=" * 90)

candidates = []

# Shift all base thresholds slightly up/down.
for shift in np.arange(-0.04, 0.041, 0.01):

    thresholds = np.clip(
        BASE + shift,
        0.05,
        0.95
    )

    for margin in [
        0.00,
        0.005,
        0.01,
        0.015,
        0.02
    ]:

        # Clear positive requires threshold + margin
        pred = (
            p >= (thresholds + margin)
        ).astype(int)

        detected = pred.any(axis=1)

        normal_specificity = (
            ((~detected) & normal).sum()
            / max(1, normal.sum())
        )

        abnormal_detection = (
            (detected & abnormal).sum()
            / max(1, abnormal.sum())
        )

        micro_precision = precision_score(
            y,
            pred,
            average="micro",
            zero_division=0
        )

        micro_recall = recall_score(
            y,
            pred,
            average="micro",
            zero_division=0
        )

        micro_f1 = f1_score(
            y,
            pred,
            average="micro",
            zero_division=0
        )

        # Balanced research score:
        # normal rejection + abnormal detection + multilabel F1
        score = (
            0.40 * normal_specificity
            + 0.40 * abnormal_detection
            + 0.20 * micro_f1
        )

        candidates.append({
            "score": score,
            "shift": shift,
            "margin": margin,
            "thresholds": thresholds,
            "normal_specificity": normal_specificity,
            "abnormal_detection": abnormal_detection,
            "precision": micro_precision,
            "recall": micro_recall,
            "f1": micro_f1
        })


candidates.sort(
    key=lambda x: x["score"],
    reverse=True
)


print("\nTOP 10 PARAMETER SETTINGS\n")

for rank, result in enumerate(
    candidates[:10],
    start=1
):

    print(
        f"{rank:2d}. "
        f"shift={result['shift']:+.3f} "
        f"margin={result['margin']:.3f} | "
        f"normal specificity="
        f"{result['normal_specificity']:.3f} | "
        f"abnormal detection="
        f"{result['abnormal_detection']:.3f} | "
        f"precision={result['precision']:.3f} | "
        f"recall={result['recall']:.3f} | "
        f"F1={result['f1']:.3f}"
    )


best = candidates[0]

print("\n" + "=" * 90)
print("BEST PARAMETERS")
print("=" * 90)

print(
    "Threshold shift:",
    round(best["shift"], 3)
)

print(
    "Uncertainty margin:",
    round(best["margin"], 3)
)

print(
    "Normal specificity:",
    round(best["normal_specificity"], 4)
)

print(
    "Abnormal detection:",
    round(best["abnormal_detection"], 4)
)

print(
    "Micro precision:",
    round(best["precision"], 4)
)

print(
    "Micro recall:",
    round(best["recall"], 4)
)

print(
    "Micro F1:",
    round(best["f1"], 4)
)

print("\nFINAL THRESHOLDS")

for name, threshold in zip(
    CLASSES,
    best["thresholds"]
):

    print(
        f'"{name}": {threshold:.3f},'
    )
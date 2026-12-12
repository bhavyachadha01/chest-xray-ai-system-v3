from pathlib import Path
import pandas as pd
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.calibration import calibration_curve

RESULTS = Path("research_v4/results")
FIGURES = Path("research_v4/figures")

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

def save(fig, name):

    fig.tight_layout()

    for ext in ["png", "pdf"]:

        fig.savefig(
            FIGURES / f"{name}.{ext}",
            dpi=300,
            bbox_inches="tight"
        )

    plt.close(fig)

summary = pd.read_csv(
    RESULTS / "v3_test_calibration_summary.csv",
    index_col=0
)

ax = summary[
    ["brier", "ECE", "NLL"]
].plot(
    kind="bar",
    figsize=(10, 6)
)

ax.set_title("V3 Test Calibration Comparison")
ax.set_ylabel("Error (lower is better)")
ax.tick_params(axis="x", rotation=0)
ax.grid(axis="y", alpha=0.2)

save(ax.figure, "v3_final_test_calibration")

thresholds = pd.read_csv(
    RESULTS / "v3_test_threshold_comparison.csv"
)

ax = thresholds.set_index("method")[
    [
        "image_sensitivity",
        "all_zero_label_specificity",
        "balanced_accuracy"
    ]
].plot(
    kind="bar",
    figsize=(11, 6)
)

ax.set_title("V3 Test Operating Point Comparison")
ax.set_ylabel("Metric score")
ax.set_ylim(0, 1)
ax.tick_params(axis="x", rotation=10)

save(ax.figure, "v3_final_threshold_comparison")

y = np.load(
    "results/v3/classifier_v3_test_labels.npy",
    allow_pickle=False
)

original = np.load(
    "results/v3/classifier_v3_test_probabilities.npy",
    allow_pickle=False
)

platt = np.load(
    RESULTS / "v3_test_platt_probabilities.npy",
    allow_pickle=False
)

temperature = np.load(
    RESULTS / "v3_test_temperature_probabilities.npy",
    allow_pickle=False
)

assert y.shape == original.shape == platt.shape == temperature.shape

fig, axes = plt.subplots(2, 4, figsize=(18, 9))

for i, disease in enumerate(CLASSES):

    ax = axes.flat[i]

    ax.plot(
        [0, 1], [0, 1],
        linestyle="--",
        label="Perfect calibration"
    )

    for name, scores in {
        "Original": original,
        "Temperature": temperature,
        "Platt": platt
    }.items():

        observed, predicted = calibration_curve(
            y[:, i],
            scores[:, i],
            n_bins=10,
            strategy="uniform"
        )

        ax.plot(
            predicted,
            observed,
            marker="o",
            label=name
        )

    ax.set_title(disease.replace("_", " ").title())
    ax.set_xlabel("Predicted score")
    ax.set_ylabel("Observed frequency")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.2)

    if i == 0:
        ax.legend(fontsize=8)

fig.suptitle(
    "V3 Frozen Test Reliability Diagrams",
    fontsize=17
)

save(fig, "v3_final_test_reliability")

print(summary.round(4).to_string())
print("\nPARALLEL TASK 4 COMPLETE")

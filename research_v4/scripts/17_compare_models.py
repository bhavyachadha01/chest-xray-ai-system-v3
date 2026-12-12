from pathlib import Path
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path("research_v4/results")
FIGURES = Path("research_v4/figures")
TRAINING = ROOT / "training"

rows = []

for path in TRAINING.glob("*_history.csv"):

    try:
        df = pd.read_csv(path)
    except pd.errors.EmptyDataError:
        continue

    if df.empty:
        continue

    required = [
        "epoch",
        "macro_average_precision",
        "macro_auroc"
    ]

    if not all(c in df.columns for c in required):
        continue

    valid = df.dropna(
        subset=["macro_average_precision"]
    )

    if valid.empty:
        continue

    best = valid.loc[
        valid["macro_average_precision"].idxmax()
    ]

    rows.append({
        "experiment": path.stem.replace("_history", ""),
        "epochs_recorded": len(df),
        "best_epoch": int(best["epoch"]),
        "validation_macro_AP": best["macro_average_precision"],
        "validation_macro_AUROC": best["macro_auroc"],
        "validation_loss": best["validation_loss"],
        "total_recorded_minutes": df["epoch_minutes"].sum()
    })

if not rows:

    print("No completed epoch records available yet.")
    print("Run this script again after training progresses.")

else:

    comparison = pd.DataFrame(rows).sort_values(
        "validation_macro_AP",
        ascending=False
    )

    comparison.to_csv(
        ROOT / "research_model_comparison.csv",
        index=False
    )

    ax = comparison.set_index("experiment")[
        [
            "validation_macro_AP",
            "validation_macro_AUROC"
        ]
    ].plot(
        kind="barh",
        figsize=(13, 7)
    )

    ax.set_xlabel("Validation metric")
    ax.set_xlim(0, 1)
    ax.set_title("Research Classifier Comparison")
    ax.grid(axis="x", alpha=0.2)

    plt.tight_layout()

    for ext in ["png", "pdf"]:

        plt.savefig(
            FIGURES / f"research_model_comparison.{ext}",
            dpi=300,
            bbox_inches="tight"
        )

    plt.close()

    print(comparison.round(4).to_string(index=False))

print("\nIncomplete training runs are provisional.")
print("Validation results are not final test results.")
print("PARALLEL TASK 6 COMPLETE")

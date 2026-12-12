from pathlib import Path
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

TRAINING = Path("research_v4/results/training")
FIGURES = Path("research_v4/figures")

for path in TRAINING.glob("*_history.csv"):

    try:
        df = pd.read_csv(path)
    except pd.errors.EmptyDataError:
        continue

    if df.empty:
        continue

    name = path.stem.replace("_history", "")

    fig, ax = plt.subplots(figsize=(9, 6))

    ax.plot(
        df["epoch"],
        df["train_loss"],
        marker="o",
        label="Training loss"
    )

    ax.plot(
        df["epoch"],
        df["validation_loss"],
        marker="o",
        label="Validation loss"
    )

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title(name)
    ax.set_xticks(df["epoch"])
    ax.grid(alpha=0.2)
    ax.legend()

    fig.tight_layout()

    for ext in ["png", "pdf"]:

        fig.savefig(
            FIGURES / f"{name}_loss.{ext}",
            dpi=300,
            bbox_inches="tight"
        )

    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 6))

    ax.plot(
        df["epoch"],
        df["macro_auroc"],
        marker="o",
        label="Macro AUROC"
    )

    ax.plot(
        df["epoch"],
        df["macro_average_precision"],
        marker="o",
        label="Macro AP"
    )

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation score")
    ax.set_ylim(0, 1)
    ax.set_xticks(df["epoch"])
    ax.set_title(name)
    ax.grid(alpha=0.2)
    ax.legend()

    fig.tight_layout()

    for ext in ["png", "pdf"]:

        fig.savefig(
            FIGURES / f"{name}_validation_metrics.{ext}",
            dpi=300,
            bbox_inches="tight"
        )

    plt.close(fig)

    print("Generated curves:", name)

print("\nOnly recorded epoch values were used.")
print("PARALLEL TASK 7 COMPLETE")

from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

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

FIGURES = Path("research_v4/figures")
RESULTS = Path("research_v4/results")

FIGURES.mkdir(parents=True, exist_ok=True)
RESULTS.mkdir(parents=True, exist_ok=True)

df = pd.read_csv("processed/disease_labels.csv")

counts = df[CLASSES].sum().sort_values(ascending=False)

summary = pd.DataFrame({
    "finding": counts.index,
    "positive_images": counts.values,
    "total_images": len(df),
    "positive_percentage": counts.values / len(df) * 100
})

summary.to_csv(
    RESULTS / "class_distribution.csv",
    index=False
)

names = [
    name.replace("_", " ").title()
    for name in counts.index
]

fig, ax = plt.subplots(figsize=(10, 6))

bars = ax.barh(
    names,
    counts.values
)

ax.bar_label(bars, padding=4)
ax.invert_yaxis()

ax.set_xlabel("Number of annotated positive images")
ax.set_ylabel("Radiological finding")
ax.set_title("IU X-Ray Dataset: Class Distribution")

ax.set_xlim(0, counts.max() * 1.15)
ax.grid(axis="x", alpha=0.2)

fig.tight_layout()

fig.savefig(
    FIGURES / "class_distribution.png",
    dpi=300,
    bbox_inches="tight"
)

fig.savefig(
    FIGURES / "class_distribution.pdf",
    bbox_inches="tight"
)

plt.close(fig)

split_counts = {}

for split in ["train", "val", "test"]:

    split_df = pd.read_csv(
        f"processed/classifier_{split}.csv"
    )

    split_counts[split] = split_df[CLASSES].sum()

distribution = pd.DataFrame(split_counts)

distribution.to_csv(
    RESULTS / "split_class_distribution.csv"
)

distribution.index = [
    x.replace("_", " ").title()
    for x in distribution.index
]

ax = distribution.plot(
    kind="bar",
    figsize=(12, 6)
)

ax.set_ylabel("Positive image rows")
ax.set_title("Class Distribution Across Dataset Splits")
ax.tick_params(axis="x", rotation=35)
ax.grid(axis="y", alpha=0.2)

plt.tight_layout()

plt.savefig(
    FIGURES / "split_class_distribution.png",
    dpi=300,
    bbox_inches="tight"
)

plt.savefig(
    FIGURES / "split_class_distribution.pdf",
    bbox_inches="tight"
)

plt.close()

print(summary.to_string(index=False))
print("\nFigures and CSV files saved successfully.")

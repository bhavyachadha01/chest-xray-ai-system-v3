from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = Path("research_v4/results/FINAL_RESULTS")
OUT.mkdir(parents=True, exist_ok=True)


def box(ax, x, y, w, h, text, fontsize=10, lw=1.4):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.012,rounding_size=0.018",
        linewidth=lw,
        facecolor="white",
        edgecolor="black"
    )
    ax.add_patch(patch)
    ax.text(
        x + w / 2,
        y + h / 2,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        fontweight="semibold",
        wrap=True
    )


def arrow(ax, x1, y1, x2, y2):
    ax.add_patch(
        FancyArrowPatch(
            (x1, y1),
            (x2, y2),
            arrowstyle="-|>",
            mutation_scale=14,
            linewidth=1.3,
            color="black"
        )
    )


def setup(title):
    fig, ax = plt.subplots(figsize=(13, 6.5))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.text(
        0.5, 0.96,
        title,
        ha="center",
        va="top",
        fontsize=17,
        fontweight="bold"
    )
    return fig, ax


# ============================================================
# FIGURE 2
# Dataset and preprocessing
# ============================================================

fig, ax = setup(
    "Dataset Construction and Preprocessing Pipeline"
)

box(ax, 0.03, 0.58, 0.13, 0.16,
    "Open-I / IU X-Ray\nXML Reports")
box(ax, 0.03, 0.28, 0.13, 0.16,
    "Chest X-ray\nPNG Images")

box(ax, 0.23, 0.43, 0.15, 0.16,
    "XML Parsing &\nImage-Report Matching")

box(ax, 0.45, 0.43, 0.13, 0.16,
    "Text / Metadata\nCleaning")

box(ax, 0.65, 0.43, 0.13, 0.16,
    "8-Finding\nLabel Mapping")

box(ax, 0.84, 0.61, 0.13, 0.16,
    "Study-Safe\nClassifier Data")

box(ax, 0.84, 0.25, 0.13, 0.16,
    "Study-Safe\nCaption Data")

arrow(ax, 0.16, 0.66, 0.23, 0.53)
arrow(ax, 0.16, 0.36, 0.23, 0.49)
arrow(ax, 0.38, 0.51, 0.45, 0.51)
arrow(ax, 0.58, 0.51, 0.65, 0.51)
arrow(ax, 0.78, 0.53, 0.84, 0.67)
arrow(ax, 0.78, 0.49, 0.84, 0.33)

ax.text(
    0.5, 0.10,
    "Image-report alignment and study-safe partitioning are "
    "performed before classifier and report-generation experiments.",
    ha="center",
    fontsize=10
)

fig.tight_layout()

fig.savefig(
    OUT / "Figure_2_Dataset_and_Preprocessing.png",
    dpi=300,
    bbox_inches="tight"
)

fig.savefig(
    OUT / "Figure_2_Dataset_and_Preprocessing.pdf",
    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# FIGURE 3
# Caption architecture comparison
# ============================================================

fig, ax = setup(
    "Comparison of Report-Generation Architectures"
)

ys = [0.76, 0.58, 0.40, 0.22]

labels = [
    (
        "R1  Baseline LSTM",
        "CXR → CNN visual representation → LSTM → Generated report"
    ),
    (
        "R2  Attention-LSTM",
        "CXR → spatial CNN features → visual attention → LSTM → Generated report"
    ),
    (
        "R3  Independent Transformer",
        "CXR → DenseNet121 spatial tokens → Transformer decoder → Generated report"
    ),
    (
        "R4  Guided Transformer",
        "CXR → visual tokens + classifier guidance token → Transformer decoder → Generated report"
    ),
]

for y, (name, flow) in zip(ys, labels):

    ax.text(
        0.04, y + 0.055,
        name,
        fontsize=11,
        fontweight="bold",
        va="center"
    )

    box(
        ax,
        0.25,
        y,
        0.69,
        0.11,
        flow,
        fontsize=9.5
    )

# Guidance callout
ax.annotate(
    "Classifier scores + support masks\nONLY R4 receives classifier guidance",
    xy=(0.60, 0.275),
    xytext=(0.60, 0.08),
    ha="center",
    va="center",
    fontsize=10,
    fontweight="bold",
    arrowprops=dict(
        arrowstyle="-|>",
        linewidth=1.4
    )
)

fig.tight_layout()

fig.savefig(
    OUT / "Figure_3_Caption_Architecture_Comparison.png",
    dpi=300,
    bbox_inches="tight"
)

fig.savefig(
    OUT / "Figure_3_Caption_Architecture_Comparison.pdf",
    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# FIGURE 4
# Final ResNet50 classifier
# ============================================================

fig, ax = setup(
    "Final Aligned ResNet50 Classification and Decision Pipeline"
)

x = [
    0.03,
    0.21,
    0.40,
    0.59,
    0.78
]

texts = [
    "Input\nChest X-ray",
    "Image\nPreprocessing",
    "ImageNet\nResNet50",
    "8 Sigmoid\nFinding Scores",
    "Validation-Derived\nDecision Rules"
]

for xi, text in zip(x, texts):
    box(
        ax,
        xi,
        0.49,
        0.14,
        0.17,
        text,
        fontsize=10
    )

for i in range(len(x) - 1):
    arrow(
        ax,
        x[i] + 0.14,
        0.575,
        x[i + 1],
        0.575
    )

box(
    ax,
    0.69,
    0.18,
    0.13,
    0.15,
    "Supported Class\nThreshold Decision",
    fontsize=9
)

box(
    ax,
    0.85,
    0.18,
    0.12,
    0.15,
    "Abstain\nInsufficient Support",
    fontsize=9
)

arrow(
    ax,
    0.85,
    0.49,
    0.76,
    0.33
)

arrow(
    ax,
    0.89,
    0.49,
    0.91,
    0.33
)

ax.text(
    0.5,
    0.08,
    "Class-specific thresholds were selected on aligned validation data "
    "by maximum F1. Classes with fewer than 10 validation positives "
    "(pneumothorax and nodule) use abstention.",
    ha="center",
    fontsize=9.5,
    wrap=True
)

fig.tight_layout()

fig.savefig(
    OUT / "Figure_4_Final_ResNet50_Classifier.png",
    dpi=300,
    bbox_inches="tight"
)

fig.savefig(
    OUT / "Figure_4_Final_ResNet50_Classifier.pdf",
    bbox_inches="tight"
)

plt.close(fig)


print("=" * 80)
print("FIGURES 2-4 CREATED")
print("=" * 80)

for n in range(2, 5):
    for p in sorted(OUT.glob(f"Figure_{n}_*")):
        print(p)

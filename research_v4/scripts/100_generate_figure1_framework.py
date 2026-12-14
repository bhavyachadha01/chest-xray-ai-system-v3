from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = Path(__file__).resolve().parents[2]

OUT_DIR = ROOT / "research_v4" / "results" / "FINAL_RESULTS"
OUT_DIR.mkdir(parents=True, exist_ok=True)

PNG = OUT_DIR / "Figure_1_Overall_Proposed_Framework.png"
PDF = OUT_DIR / "Figure_1_Overall_Proposed_Framework.pdf"


# ============================================================
# CANVAS
# ============================================================

fig, ax = plt.subplots(figsize=(18, 10))

ax.set_xlim(0, 18)
ax.set_ylim(0, 10)
ax.axis("off")


# ============================================================
# HELPERS
# ============================================================

def box(x, y, w, h, text, fontsize=10, linewidth=1.6):

    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.03,rounding_size=0.08",
        linewidth=linewidth,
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
        wrap=True
    )


def arrow(x1, y1, x2, y2, style="-|>", linewidth=1.6):

    patch = FancyArrowPatch(
        (x1, y1),
        (x2, y2),
        arrowstyle=style,
        mutation_scale=15,
        linewidth=linewidth,
        color="black"
    )

    ax.add_patch(patch)


# ============================================================
# TITLE
# ============================================================

ax.text(
    9,
    9.65,
    "Overall Proposed Framework",
    ha="center",
    va="center",
    fontsize=20,
    fontweight="bold"
)


# ============================================================
# STAGE 1 — INTERNAL DATA
# ============================================================

box(
    0.4, 7.3, 2.2, 1.2,
    "IU X-Ray / Open-I\nChest X-rays + Reports",
    fontsize=10
)

box(
    3.2, 7.3, 2.4, 1.2,
    "Preprocessing\nImage–Report Alignment\n8 Finding Labels",
    fontsize=9
)

box(
    6.2, 7.3, 2.4, 1.2,
    "Study-Safe\nTrain / Validation /\nTest Splits",
    fontsize=9
)

arrow(2.6, 7.9, 3.2, 7.9)
arrow(5.6, 7.9, 6.2, 7.9)


# ============================================================
# STAGE 2 — CLASSIFIER
# ============================================================

box(
    9.2, 7.3, 2.5, 1.2,
    "Classifier Experiments\nMulti-label CNNs\nWeighted BCE",
    fontsize=9
)

box(
    12.3, 7.3, 2.5, 1.2,
    "Selected Classifier\nAligned ResNet50",
    fontsize=10
)

box(
    15.2, 7.3, 2.3, 1.2,
    "Validation-Derived\nClass Thresholds\n+ Abstention",
    fontsize=9
)

arrow(8.6, 7.9, 9.2, 7.9)
arrow(11.7, 7.9, 12.3, 7.9)
arrow(14.8, 7.9, 15.2, 7.9)


# ============================================================
# STAGE 3 — STRICT OOF GUIDANCE
# ============================================================

box(
    5.8, 5.0, 3.1, 1.35,
    "Strict 5-Fold Study-Grouped\nOut-of-Fold Classifier Training\nLeakage-Safe Guidance",
    fontsize=9
)

arrow(
    13.55, 7.3,
    8.4, 6.35
)


# ============================================================
# STAGE 4 — CAPTION MODELS
# ============================================================

box(
    0.5, 2.7, 2.5, 1.25,
    "R1\nBaseline LSTM",
    fontsize=10
)

box(
    3.5, 2.7, 2.5, 1.25,
    "R2\nAttention LSTM",
    fontsize=10
)

box(
    6.5, 2.7, 2.5, 1.25,
    "R3\nIndependent\nTransformer",
    fontsize=10
)

box(
    9.5, 2.7, 2.5, 1.25,
    "R4\nClassifier-Guided\nTransformer",
    fontsize=10
)

arrow(7.35, 5.0, 10.75, 3.95)


# Caption data path
arrow(4.4, 7.3, 1.75, 3.95)
arrow(4.4, 7.3, 4.75, 3.95)
arrow(4.4, 7.3, 7.75, 3.95)


# ============================================================
# STAGE 5 — MODEL COMPARISON
# ============================================================

box(
    12.8, 2.7, 2.2, 1.25,
    "Matched R1–R4\nEvaluation\n+ R3 vs R4 Ablation",
    fontsize=9
)

arrow(12.0, 3.325, 12.8, 3.325)


# ============================================================
# STAGE 6 — FREEZE
# ============================================================

box(
    15.5, 2.7, 2.1, 1.25,
    "FINAL MODEL\nFREEZE",
    fontsize=11,
    linewidth=2.2
)

arrow(15.0, 3.325, 15.5, 3.325)


# ============================================================
# NIH EXTERNAL VALIDATION
# ============================================================

box(
    12.4, 0.45, 2.8, 1.2,
    "NIH ChestX-ray14\n25,596 Images\n2,797 Patients",
    fontsize=9
)

box(
    15.5, 0.45, 2.1, 1.2,
    "Frozen External\nValidation Only",
    fontsize=9
)

arrow(15.2, 1.05, 15.5, 1.05)

# Freeze -> external evaluation
arrow(16.55, 2.7, 16.55, 1.65)


# ============================================================
# GRADIO APPLICATION
# ============================================================

box(
    9.0, 0.45, 2.7, 1.2,
    "Final Gradio Application\nResNet50 → Guidance → R4\nFinding + Impression",
    fontsize=9
)

arrow(16.0, 2.7, 11.2, 1.65)


# ============================================================
# ANNOTATIONS
# ============================================================

ax.text(
    7.35,
    4.65,
    "OOF predictions only",
    ha="center",
    fontsize=8,
    fontstyle="italic"
)

ax.text(
    13.8,
    0.12,
    "NIH data are never used for training, threshold selection, or model selection.",
    ha="center",
    fontsize=8,
    fontstyle="italic"
)

ax.text(
    9,
    8.95,
    "Internal Development and Validation Pathway",
    ha="center",
    fontsize=11,
    fontweight="bold"
)


# ============================================================
# SAVE
# ============================================================

plt.tight_layout()

plt.savefig(
    PNG,
    dpi=300,
    bbox_inches="tight"
)

plt.savefig(
    PDF,
    bbox_inches="tight"
)

print("=" * 80)
print("FIGURE 1 CREATED")
print("=" * 80)
print("PNG:", PNG)
print("PDF:", PDF)

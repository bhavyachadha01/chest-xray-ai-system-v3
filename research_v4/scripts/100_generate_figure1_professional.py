from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "research_v4/results/FINAL_RESULTS"
OUT.mkdir(parents=True, exist_ok=True)

PNG = OUT / "Figure_1_Professional_Framework.png"
PDF = OUT / "Figure_1_Professional_Framework.pdf"

# ============================================================
# FIGURE
# ============================================================

fig, ax = plt.subplots(figsize=(20, 8.5))
ax.set_xlim(0, 20)
ax.set_ylim(0, 10)
ax.axis("off")

# ============================================================
# COLORS
# ============================================================

NAVY = "#16324F"
BLUE = "#DCEAF7"
BLUE2 = "#EDF5FB"
GREEN = "#E4F2EA"
GREEN_DARK = "#2E6F4E"
GOLD = "#F6E8C8"
GOLD_DARK = "#9A6B16"
PURPLE = "#EEE8F7"
PURPLE_DARK = "#62478A"
GRAY = "#F3F4F6"
DARK = "#1F2937"
MUTED = "#667085"
WHITE = "#FFFFFF"
RED = "#8F3D3D"

# ============================================================
# HELPERS
# ============================================================

def node(x, y, w, h, title, subtitle="",
         fc=WHITE, ec=NAVY, title_color=DARK):

    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.025,rounding_size=0.10",
        linewidth=1.5,
        edgecolor=ec,
        facecolor=fc
    )
    ax.add_patch(patch)

    if subtitle:
        ax.text(
            x + w/2,
            y + h*0.63,
            title,
            ha="center",
            va="center",
            fontsize=10.5,
            fontweight="bold",
            color=title_color
        )

        ax.text(
            x + w/2,
            y + h*0.30,
            subtitle,
            ha="center",
            va="center",
            fontsize=8.2,
            color=MUTED,
            linespacing=1.25
        )
    else:
        ax.text(
            x + w/2,
            y + h/2,
            title,
            ha="center",
            va="center",
            fontsize=10,
            fontweight="bold",
            color=title_color
        )


def arrow(x1, y1, x2, y2, color=NAVY,
          lw=1.7, connectionstyle="arc3"):

    a = FancyArrowPatch(
        (x1, y1),
        (x2, y2),
        arrowstyle="-|>",
        mutation_scale=15,
        linewidth=lw,
        color=color,
        connectionstyle=connectionstyle,
        shrinkA=3,
        shrinkB=3
    )
    ax.add_patch(a)


def phase_label(x, y, text, color=NAVY):

    ax.text(
        x, y,
        text.upper(),
        fontsize=8.5,
        fontweight="bold",
        color=color,
        ha="left",
        va="center"
    )


# ============================================================
# TITLE
# ============================================================

ax.text(
    10, 9.55,
    "Overall Proposed Framework",
    ha="center",
    va="center",
    fontsize=20,
    fontweight="bold",
    color=DARK
)

ax.text(
    10, 9.12,
    "Leakage-aware chest X-ray classification and classifier-guided radiology impression generation",
    ha="center",
    va="center",
    fontsize=10,
    color=MUTED
)

# divider
ax.plot(
    [0.6, 19.4],
    [8.75, 8.75],
    linewidth=0.8,
    color="#D0D5DD"
)

# ============================================================
# PHASE LABELS
# ============================================================

phase_label(0.65, 8.35, "01  Data")
phase_label(4.15, 8.35, "02  Classification")
phase_label(8.15, 8.35, "03  Leakage-safe guidance")
phase_label(12.15, 8.35, "04  Caption generation")
phase_label(16.55, 8.35, "05  Freeze & deployment")

# ============================================================
# MAIN INTERNAL PIPELINE
# ============================================================

node(
    0.65, 6.45, 2.65, 1.35,
    "IU X-Ray / Open-I",
    "Chest X-rays\n+ radiology reports",
    fc=BLUE2
)

node(
    3.75, 6.45, 3.05, 1.35,
    "Preprocessing & Splitting",
    "Image-report alignment • 8 labels\nStudy-safe train / val / test",
    fc=BLUE
)

node(
    7.25, 6.45, 3.05, 1.35,
    "Classifier Experiments",
    "Multi-label CNN evaluation\nWeighted BCE • calibration",
    fc=GREEN
)

node(
    10.75, 6.45, 3.05, 1.35,
    "Strict 5-Fold OOF Guidance",
    "Study-grouped held-out predictions\nNo in-sample guidance",
    fc=GREEN
)

node(
    14.25, 6.45, 2.75, 1.35,
    "Caption Experiments",
    "R1 • R2 • R3 • R4\nMatched evaluation",
    fc=PURPLE
)

node(
    17.45, 6.45, 1.9, 1.35,
    "Model Freeze",
    "Selected models\nlocked before test",
    fc=GOLD,
    ec=GOLD_DARK
)

arrow(3.30, 7.125, 3.75, 7.125)
arrow(6.80, 7.125, 7.25, 7.125)
arrow(10.30, 7.125, 10.75, 7.125)
arrow(13.80, 7.125, 14.25, 7.125)
arrow(17.00, 7.125, 17.45, 7.125)

# ============================================================
# CAPTION MODEL DETAIL
# ============================================================

ax.text(
    10,
    5.65,
    "CAPTION MODEL COMPARISON",
    ha="center",
    fontsize=8.5,
    fontweight="bold",
    color=PURPLE_DARK
)

node(
    4.15, 4.35, 2.3, 0.95,
    "R1  Baseline LSTM",
    fc=PURPLE,
    ec=PURPLE_DARK
)

node(
    6.75, 4.35, 2.3, 0.95,
    "R2  Attention LSTM",
    fc=PURPLE,
    ec=PURPLE_DARK
)

node(
    9.35, 4.35, 2.3, 0.95,
    "R3  Independent\nTransformer",
    fc=PURPLE,
    ec=PURPLE_DARK
)

node(
    11.95, 4.35, 2.3, 0.95,
    "R4  Guided\nTransformer",
    fc=PURPLE,
    ec=PURPLE_DARK
)

node(
    14.55, 4.35, 2.3, 0.95,
    "R3 vs R4 Ablation",
    fc=GRAY,
    ec=PURPLE_DARK
)

# OOF -> R4
arrow(
    12.25, 6.45,
    13.10, 5.30,
    color=GREEN_DARK,
    lw=1.8
)

ax.text(
    12.25, 5.72,
    "classifier guidance",
    fontsize=7.8,
    color=GREEN_DARK,
    fontweight="bold"
)

# models -> ablation
arrow(11.65, 4.825, 14.55, 4.825,
      color=PURPLE_DARK, lw=1.3)

arrow(14.25, 4.825, 14.55, 4.825,
      color=PURPLE_DARK, lw=1.3)

# ============================================================
# VALIDATION / THRESHOLDS
# ============================================================

node(
    1.15, 2.45, 3.45, 1.15,
    "Validation-Derived Operating Policy",
    "Class-specific thresholds • uncertainty\nNodule & pneumothorax abstention",
    fc=GOLD,
    ec=GOLD_DARK
)

node(
    5.05, 2.45, 3.15, 1.15,
    "Clinical Evaluation",
    "BLEU / ROUGE • CheXbert • RadGraph\nfalse-normal analysis",
    fc=GRAY
)

node(
    8.65, 2.45, 3.15, 1.15,
    "Frozen Internal Test",
    "Classifier + R4 evaluation\nGrouped bootstrap confidence intervals",
    fc=GRAY
)

node(
    12.25, 2.45, 3.15, 1.15,
    "Gradio Research Application",
    "ResNet50 → guidance → R4\nfinding • impression • management",
    fc=BLUE
)

# freeze connections
arrow(
    18.40, 6.45,
    10.20, 3.60,
    color=GOLD_DARK,
    lw=1.5,
    connectionstyle="arc3,rad=0.12"
)

arrow(
    18.40, 6.45,
    13.80, 3.60,
    color=GOLD_DARK,
    lw=1.5,
    connectionstyle="arc3,rad=-0.08"
)

# threshold -> app
arrow(
    4.60, 3.025,
    12.25, 3.025,
    color=GOLD_DARK,
    lw=1.3
)

# caption evaluation
arrow(
    10.0, 4.35,
    6.60, 3.60,
    color=PURPLE_DARK,
    lw=1.3,
    connectionstyle="arc3,rad=0.08"
)

# ============================================================
# EXTERNAL VALIDATION LANE
# ============================================================

ax.plot(
    [0.65, 19.35],
    [1.75, 1.75],
    linewidth=0.8,
    color="#D0D5DD"
)

phase_label(
    0.65, 1.40,
    "External validation — isolated from model development",
    RED
)

node(
    4.2, 0.35, 3.4, 0.95,
    "NIH ChestX-ray14",
    "25,596 images • 2,797 patients",
    fc="#FBECEC",
    ec=RED
)

node(
    8.4, 0.35, 3.6, 0.95,
    "Frozen External Validation",
    "6 direct label mappings\npatient-level bootstrap",
    fc="#FBECEC",
    ec=RED
)

node(
    12.8, 0.35, 3.2, 0.95,
    "Generalization Analysis",
    "Internal vs external performance\ncross-dataset domain shift",
    fc="#FBECEC",
    ec=RED
)

arrow(
    7.60, 0.825,
    8.40, 0.825,
    color=RED
)

arrow(
    12.00, 0.825,
    12.80, 0.825,
    color=RED
)

# freeze -> external
arrow(
    18.40, 6.45,
    10.20, 1.30,
    color=RED,
    lw=1.7,
    connectionstyle="arc3,rad=0.22"
)

ax.text(
    17.55,
    1.05,
    "Frozen models only",
    fontsize=8,
    color=RED,
    fontweight="bold",
    ha="center"
)

# ============================================================
# FOOTNOTE
# ============================================================

ax.text(
    19.3,
    0.05,
    "NIH data are not used for training, model selection, or threshold optimization.",
    ha="right",
    va="bottom",
    fontsize=7.5,
    color=MUTED,
    fontstyle="italic"
)

# ============================================================
# SAVE
# ============================================================

plt.subplots_adjust(
    left=0.02,
    right=0.98,
    top=0.97,
    bottom=0.04
)

fig.savefig(
    PNG,
    dpi=400,
    bbox_inches="tight",
    facecolor="white"
)

fig.savefig(
    PDF,
    bbox_inches="tight",
    facecolor="white"
)

plt.close(fig)

print("=" * 75)
print("PROFESSIONAL FIGURE 1 CREATED")
print("=" * 75)
print("PNG:", PNG)
print("PDF:", PDF)

from pathlib import Path
import sys
import textwrap

import matplotlib.pyplot as plt
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import app


OUT = ROOT / "research_v4" / "results" / "FINAL_RESULTS"
OUT.mkdir(parents=True, exist_ok=True)

PNG = OUT / "Figure_7_Representative_Application_Examples.png"
PDF = OUT / "Figure_7_Representative_Application_Examples.pdf"


CASES = [
    {
        "panel": "(a)",
        "title": "Dataset-negative case",
        "image": ROOT / "data/images/CXR1025_IM-0020-1001.png",
        "note": "Selected positive labels = 0",
        "focus": "negative",
    },
    {
        "panel": "(b)",
        "title": "Strong cardiomegaly case",
        "image": ROOT / "data/images/CXR1_1_IM-0001-3001.png",
        "note": "Cardiomegaly: 77.01% | threshold: 63.0%",
        "focus": "cardiomegaly",
    },
    {
        "panel": "(c)",
        "title": "Low-support pneumothorax case",
        "image": ROOT / "data/images/CXR1021_IM-0017-1001-0001.png",
        "note": "GT pneumothorax = 1 | model score: 2.44%",
        "focus": "pneumothorax",
    },
]


def wrap(text, width=46):
    paragraphs = str(text).splitlines()

    out = []

    for p in paragraphs:
        if not p.strip():
            out.append("")
        else:
            out.extend(
                textwrap.wrap(
                    p,
                    width=width,
                    break_long_words=False
                )
            )

    return "\n".join(out)


# ============================================================
# RUN ACTUAL FINAL APPLICATION
# ============================================================

outputs = []

for case in CASES:

    if not case["image"].exists():
        raise FileNotFoundError(case["image"])

    result = app.analyze_xray(
        str(case["image"])
    )

    if len(result) != 6:
        raise RuntimeError(
            f"Expected six outputs, got {len(result)}"
        )

    outputs.append(result)


# ============================================================
# VALIDATE EXPECTED CONTROLLED CASES
# ============================================================

negative = outputs[0]
cardio = outputs[1]
pneumo = outputs[2]

if "NO DISEASE CONFIDENTLY DETECTED" not in negative[0]:
    raise RuntimeError(
        "Negative controlled case no longer produces expected output."
    )

if "Cardiomegaly" not in cardio[0]:
    raise RuntimeError(
        "Cardiomegaly controlled case no longer produces expected output."
    )

if "Pneumothorax" not in pneumo[1]:
    raise RuntimeError(
        "Pneumothorax score missing from controlled case."
    )

if "ABSTENTION" not in pneumo[1]:
    raise RuntimeError(
        "Pneumothorax is not marked as abstention/low support."
    )


# ============================================================
# FIGURE
# ============================================================

fig = plt.figure(
    figsize=(17, 11.5),
    facecolor="white"
)

gs = fig.add_gridspec(
    2,
    3,
    height_ratios=[1.00, 1.45],
    hspace=0.12,
    wspace=0.08
)


# ============================================================
# TOP: X-RAYS
# ============================================================

for i, case in enumerate(CASES):

    ax = fig.add_subplot(gs[0, i])

    image = Image.open(case["image"]).convert("L")

    ax.imshow(
        image,
        cmap="gray"
    )

    ax.axis("off")

    ax.set_title(
        f'{case["panel"]} {case["title"]}',
        fontsize=12,
        fontweight="bold",
        pad=10
    )

    ax.text(
        0.5,
        -0.055,
        case["note"],
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=9
    )


# ============================================================
# BOTTOM: ACTUAL APPLICATION OUTPUTS
# ============================================================

for i, (case, result) in enumerate(
    zip(CASES, outputs)
):

    status = result[0]
    scores = result[1]
    r4 = result[2]
    medicine = result[4]

    ax = fig.add_subplot(gs[1, i])

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # --------------------------------
    # Disease / finding
    # --------------------------------

    ax.text(
        0.03,
        0.96,
        "Disease / Finding Detection",
        fontsize=10,
        fontweight="bold",
        va="top"
    )

    ax.text(
        0.03,
        0.90,
        wrap(status, 47),
        fontsize=8.3,
        va="top",
        linespacing=1.25
    )

    # --------------------------------
    # Relevant score
    # --------------------------------

    if case["focus"] == "negative":

        relevant = (
            "No strong selected finding."
        )

    elif case["focus"] == "cardiomegaly":

        relevant = next(
            (
                line
                for line in scores.splitlines()
                if line.startswith("Cardiomegaly")
            ),
            "Cardiomegaly score unavailable"
        )

    else:

        relevant = next(
            (
                line
                for line in scores.splitlines()
                if line.startswith("Pneumothorax")
            ),
            "Pneumothorax score unavailable"
        )

    ax.text(
        0.03,
        0.57,
        "Relevant Frozen ResNet50 Output",
        fontsize=10,
        fontweight="bold",
        va="top"
    )

    ax.text(
        0.03,
        0.51,
        wrap(relevant, 49),
        fontsize=8.4,
        va="top",
        family="monospace"
    )

    # --------------------------------
    # R4
    # --------------------------------

    ax.text(
        0.03,
        0.40,
        "R4 Guided Transformer Impression",
        fontsize=10,
        fontweight="bold",
        va="top"
    )

    # Remove prototype disclaimer for compact display,
    # but preserve actual generated impression.
    impression = r4.split(
        "\n\nResearch prototype"
    )[0]

    # Preserve actual generated output, but truncate very long
    # text transparently for publication layout.
    if len(impression) > 180:
        impression_display = (
            impression[:180].rstrip()
            + " [...]"
        )
    else:
        impression_display = impression

    ax.text(
        0.03,
        0.34,
        wrap(impression_display, 48),
        fontsize=8.0,
        va="top",
        linespacing=1.20
    )

    # --------------------------------
    # Medicine / management
    # Compact publication display.
    # Full information remains in the Gradio application.
    # --------------------------------

    ax.text(
        0.03,
        0.19,
        "Medicine / Management",
        fontsize=10,
        fontweight="bold",
        va="top"
    )

    if case["focus"] == "negative":

        compact_medicine = (
            "No disease-specific medicine suggested. "
            "Borderline and abstention outputs are not "
            "used to select medicine."
        )

    elif case["focus"] == "cardiomegaly":

        compact_medicine = (
            "Educational medication information "
            "(after clinical confirmation):\n"
            "- Diuretics\n"
            "- ACE inhibitors / ARBs\n"
            "- Beta-blockers\n"
            "Selection depends on the confirmed underlying "
            "cardiac condition; no dosage is provided."
        )

    else:

        compact_medicine = (
            "No pneumothorax-specific medicine is "
            "suggested because pneumothorax is an "
            "abstention/low-support class. Cardiomegaly "
            "management information is shown separately "
            "because cardiomegaly was strongly flagged."
        )

    ax.text(
        0.03,
        0.13,
        wrap(compact_medicine, 47),
        fontsize=7.7,
        va="top",
        linespacing=1.22
    )

    # panel border
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.8)


# ============================================================
# TITLE / FOOTNOTE
# ============================================================

fig.suptitle(
    "Representative Controlled Outputs of the Final Gradio Research Prototype",
    fontsize=16,
    fontweight="bold",
    y=0.985
)

# ============================================================
# SAVE
# ============================================================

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


# ============================================================
# TERMINAL VERIFICATION
# ============================================================

print("=" * 80)
print("FIGURE 7 - ACTUAL CONTROLLED APPLICATION OUTPUTS")
print("=" * 80)

for case, result in zip(CASES, outputs):

    print()
    print(case["panel"], case["image"].name)
    print("-" * 70)

    print("DISEASE:")
    print(result[0])

    print()
    print("RELEVANT SCORES:")

    if case["focus"] == "cardiomegaly":
        for line in result[1].splitlines():
            if line.startswith("Cardiomegaly"):
                print(line)

    elif case["focus"] == "pneumothorax":
        for line in result[1].splitlines():
            if line.startswith("Pneumothorax"):
                print(line)

    else:
        print("No strong selected finding.")

    print()
    print("R4:")
    print(result[2].split("\n\nResearch prototype")[0])

print()
print("PNG:", PNG)
print("PDF:", PDF)


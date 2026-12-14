from pathlib import Path

p = Path("research_v4/scripts/103_generate_figure7_controlled_examples.py")
s = p.read_text(encoding="utf-8-sig")

# ------------------------------------------------------------
# 1. TRUNCATE LONG R4 TEXT FOR FIGURE DISPLAY ONLY
# ------------------------------------------------------------

old_r4 = '''    impression = r4.split(
        "\\n\\nResearch prototype"
    )[0]

    ax.text(
        0.03,
        0.34,
        wrap(impression, 48),
        fontsize=8.4,
        va="top",
        linespacing=1.25
    )
'''

new_r4 = '''    impression = r4.split(
        "\\n\\nResearch prototype"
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
'''

if old_r4 not in s:
    raise RuntimeError(
        "Could not locate existing R4 display block."
    )

s = s.replace(
    old_r4,
    new_r4,
    1
)


# ------------------------------------------------------------
# 2. REPLACE LONG MEDICINE TEXT WITH COMPACT PAPER DISPLAY
# ------------------------------------------------------------

start_marker = '''    # --------------------------------
    # Medicine / management
    # --------------------------------
'''

end_marker = '''    # panel border
'''

start = s.find(start_marker)

if start < 0:
    raise RuntimeError(
        "Medicine display section not found."
    )

end = s.find(
    end_marker,
    start
)

if end < 0:
    raise RuntimeError(
        "Panel border marker not found."
    )

new_medicine = '''    # --------------------------------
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
            "Educational information only: medication "
            "classes such as diuretics, ACE inhibitors/"
            "ARBs, or beta-blockers may be used for "
            "appropriate clinically confirmed cardiac "
            "conditions. No dosage is provided."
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

'''

s = (
    s[:start]
    + new_medicine
    + s[end:]
)


# ------------------------------------------------------------
# 3. GIVE OUTPUT PANELS MORE VERTICAL SPACE
# ------------------------------------------------------------

s = s.replace(
    'figsize=(17, 10.5)',
    'figsize=(17, 11.5)'
)

s = s.replace(
    'height_ratios=[1.05, 1.25]',
    'height_ratios=[1.00, 1.45]'
)


# ------------------------------------------------------------
# 4. REMOVE FOOTER THAT WAS OVERLAPPING THE PANELS
# ------------------------------------------------------------

footer_start = s.find(
    '''fig.text(
    0.5,
    0.018,
'''
)

if footer_start >= 0:

    save_marker = '''# ============================================================
# SAVE
# ============================================================
'''

    footer_end = s.find(
        save_marker,
        footer_start
    )

    if footer_end < 0:
        raise RuntimeError(
            "Could not locate SAVE section."
        )

    s = (
        s[:footer_start]
        + "\\n"
        + s[footer_end:]
    )


p.write_text(
    s,
    encoding="utf-8"
)

print("FIGURE 7 PUBLICATION LAYOUT PATCHED")
print("Actual model/application outputs were not changed.")

from pathlib import Path

p = Path("app.py")
s = p.read_text(encoding="utf-8-sig")

marker = "def create_status(results):"

if marker not in s:
    raise RuntimeError("create_status not found")

# Add helper only if it does not already exist.
if "DISPLAY_STRONG_MARGIN = 0.05" not in s:

    helper = '''# ============================================================
# APPLICATION DISPLAY CONFIDENCE
# ============================================================

# Presentation-only margin.
# DOES NOT alter frozen classifier thresholds or predictions.
DISPLAY_STRONG_MARGIN = 0.05


def split_display_findings(results):

    strong = []
    borderline = []

    for result in results:

        if not result.get("positive", False):
            continue

        margin = (
            float(result["probability"])
            - float(result["threshold"])
        )

        if margin >= DISPLAY_STRONG_MARGIN:
            strong.append(result)
        else:
            borderline.append(result)

    return strong, borderline


'''

    s = s.replace(
        marker,
        helper + marker,
        1
    )

start = s.find("def create_status(results):")

end = s.find(
    "# ============================================================",
    start + len(marker)
)

if start < 0 or end < 0:
    raise RuntimeError(
        "Could not isolate create_status."
    )

new_status = '''def create_status(results):

    strong, borderline = split_display_findings(results)
    uncertain = get_uncertain_findings(results)

    lines = []

    if strong:

        lines.extend([
            "MODEL-FLAGGED FINDING(S)",
            ""
        ])

        for result in strong:

            margin = (
                result["probability"]
                - result["threshold"]
            )

            lines.append(
                f"- {display_name(result['finding'])}: "
                f"{result['probability'] * 100:.2f}% "
                f"(threshold "
                f"{result['threshold'] * 100:.1f}%, "
                f"margin +{margin * 100:.1f}%)"
            )

        lines.extend([
            "",
            "These are model flags, not confirmed diagnoses."
        ])

    if borderline:

        if lines:
            lines.append("")

        lines.extend([
            "BORDERLINE MODEL FLAG(S) - REQUIRES CONFIRMATION",
            ""
        ])

        for result in borderline:

            margin = (
                result["probability"]
                - result["threshold"]
            )

            lines.append(
                f"- {display_name(result['finding'])}: "
                f"{result['probability'] * 100:.2f}% "
                f"(threshold "
                f"{result['threshold'] * 100:.1f}%, "
                f"margin +{margin * 100:.1f}%)"
            )

        lines.extend([
            "",
            "A score only slightly above a validation-derived "
            "threshold does not confirm that the finding is present."
        ])

    if uncertain:

        if lines:
            lines.append("")

        lines.append(
            "Additional borderline / abstained output(s):"
        )

        for result in uncertain:

            extra = ""

            if result.get("low_support", False):
                extra = " [ABSTENTION / LOW SUPPORT]"

            lines.append(
                f"- {display_name(result['finding'])}: "
                f"{result['probability'] * 100:.2f}%"
                f"{extra}"
            )

    if not lines:

        return (
            "NO SELECTED FINDING DETECTED\\n\\n"
            "None of the eight selected findings crossed "
            "its frozen validation-derived threshold.\\n\\n"
            "This does not establish that the chest X-ray "
            "is normal. Professional interpretation is still required."
        )

    lines.extend([
        "",
        "Professional radiologist review is recommended."
    ])

    return "\\n".join(lines)


'''

s = s[:start] + new_status + s[end:]

p.write_text(
    s,
    encoding="utf-8"
)

print("STATUS SAFETY PATCH COMPLETE")
print("Frozen model/thresholds unchanged.")

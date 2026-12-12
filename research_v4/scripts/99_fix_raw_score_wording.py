from pathlib import Path

p = Path("app.py")
s = p.read_text(encoding="utf-8-sig")

start = s.find("def create_scores(results):")

end = s.find(
    "# ============================================================\n# STRUCTURED RADIOLOGY SUMMARY",
    start
)

if start < 0 or end < 0:
    raise RuntimeError("create_scores block not found")

new_function = '''def create_scores(results):

    lines = []

    for result in results:

        finding = display_name(
            result["finding"]
        )

        probability_raw = float(
            result["probability"]
        )

        threshold_raw = float(
            result["threshold"]
        )

        probability = probability_raw * 100
        threshold = threshold_raw * 100

        marker = ""

        # ----------------------------------------------------
        # ABSTENTION / LOW SUPPORT
        # ----------------------------------------------------

        if result.get("low_support", False):

            marker = (
                "  <-- ABSTENTION / LOW SUPPORT"
            )

        # ----------------------------------------------------
        # ABOVE FROZEN THRESHOLD
        # ----------------------------------------------------

        elif result.get("positive", False):

            margin = (
                probability_raw
                - threshold_raw
            )

            if margin >= DISPLAY_STRONG_MARGIN:

                marker = (
                    "  <-- STRONG MODEL FLAG"
                )

            else:

                marker = (
                    "  <-- ABOVE THRESHOLD / BORDERLINE"
                )

        # ----------------------------------------------------
        # JUST BELOW THRESHOLD
        # ----------------------------------------------------

        elif result.get("uncertain", False):

            marker = (
                "  <-- BELOW THRESHOLD / BORDERLINE"
            )

        lines.append(
            f"{finding:22s}: "
            f"{probability:6.2f}% "
            f"| threshold {threshold:.1f}%"
            f"{marker}"
        )

    return "\\n".join(lines)


'''

s = s[:start] + new_function + s[end:]

p.write_text(
    s,
    encoding="utf-8"
)

print("RAW SCORE WORDING UPDATED")
print("Frozen scores and thresholds unchanged.")

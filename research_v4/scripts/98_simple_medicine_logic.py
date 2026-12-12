from pathlib import Path

p = Path("app.py")
s = p.read_text(encoding="utf-8-sig")

start = s.find("def create_treatment(results):")

end = s.find(
    "# ============================================================\n# SPECIALIST",
    start
)

if start < 0 or end < 0:
    raise RuntimeError("create_treatment block not found")

new_treatment = '''def create_treatment(results):

    strong, borderline = split_display_findings(results)

    # ========================================================
    # NO CONFIDENT DISEASE/FINDING
    # ========================================================

    if not strong:

        return (
            "NO DISEASE-SPECIFIC MEDICINE SUGGESTED\\n\\n"
            "No selected X-ray finding was confidently detected, "
            "so disease-specific medicine is not suggested from "
            "this image.\\n\\n"
            "Borderline AI outputs are not used to select medicine."
        )

    # ========================================================
    # STRONG MODEL FINDING
    # ========================================================

    sections = []

    for result in strong:

        finding = result["finding"]

        info = FINDING_INFO.get(
            finding
        )

        if info:

            sections.append(
                f"{display_name(finding)}\\n\\n"
                f"{info['relief']}"
            )

        else:

            sections.append(
                f"{display_name(finding)}\\n\\n"
                "No general medicine can be selected safely "
                "from this radiographic finding alone."
            )

    text = (
        "\\n\\n"
        "----------------------------------------"
        "\\n\\n"
    ).join(sections)

    text += (
        "\\n\\nIMPORTANT:\\n"
        "This is general educational medicine/management "
        "information, not a prescription. The X-ray AI output "
        "does not establish a diagnosis. Appropriate medication "
        "depends on professional confirmation and the underlying cause."
    )

    return text


'''

s = s[:start] + new_treatment + s[end:]

p.write_text(s, encoding="utf-8")

print("MEDICINE LOGIC UPDATED")

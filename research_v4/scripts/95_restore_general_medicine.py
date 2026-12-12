from pathlib import Path

p = Path("app.py")
s = p.read_text(encoding="utf-8-sig")

start = s.find("def create_treatment(results):")
end = s.find(
    "# ============================================================\n# SPECIALIST",
    start
)

if start < 0 or end < 0:
    raise RuntimeError("Treatment function not found")

new = '''def create_treatment(results):

    strong, borderline = split_display_findings(results)

    general = (
        "GENERAL MEDICINE / SYMPTOM GUIDANCE\\n\\n"
        "The AI output alone cannot determine which medicine "
        "is appropriate. Treatment depends on symptoms and a "
        "confirmed clinical diagnosis.\\n\\n"
        "For mild symptoms, general supportive measures such as "
        "rest, adequate fluids, and monitoring symptoms may be "
        "appropriate. Fever, pain, cough, or breathing symptoms "
        "should be discussed with a qualified clinician or pharmacist "
        "before using medicines, especially when other medical "
        "conditions or medicines are present.\\n\\n"
    )

    if not strong:

        if borderline:

            names = ", ".join(
                display_name(r["finding"])
                for r in borderline
            )

            return (
                general
                + "BORDERLINE AI FLAG(S): "
                + names
                + "\\n\\nNo disease-specific medicine is recommended "
                "from these borderline scores. The finding must first "
                "be confirmed clinically/radiologically.\\n\\n"
                "Seek urgent medical care for severe breathing "
                "difficulty, severe chest pain, fainting, blue lips "
                "or skin, or another medical emergency."
            )

        return (
            general
            + "No selected finding was strongly flagged. "
            "This does not prove that the X-ray is normal.\\n\\n"
            "Seek professional assessment if symptoms are present."
        )

    sections = []

    for result in strong:

        finding = result["finding"]
        info = FINDING_INFO.get(finding)

        if info:

            sections.append(
                f"{display_name(finding)} "
                "[AI MODEL FLAG - NOT A CONFIRMED DIAGNOSIS]\\n\\n"
                f"{info['relief']}"
            )

    text = general

    if sections:
        text += (
            "\\n\\n----------------------------------------\\n\\n"
        ).join(sections)

    text += (
        "\\n\\nIMPORTANT:\\n"
        "This information is educational only. It is not a "
        "prescription. Do not start, stop, or change prescription "
        "medicine because of this AI output. A clinician must "
        "confirm the diagnosis and determine appropriate treatment."
    )

    return text


'''

s = s[:start] + new + s[end:]

p.write_text(s, encoding="utf-8")

print("GENERAL MEDICINE GUIDANCE RESTORED")
print("No frozen model or threshold was changed.")

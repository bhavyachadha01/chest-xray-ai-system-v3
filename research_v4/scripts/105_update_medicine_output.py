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

new_function = r'''def create_treatment(results):

    # Uses the same presentation-only strong-finding gate
    # as the Disease / Finding Detection box.
    strong, borderline = split_display_findings(results)

    # --------------------------------------------------------
    # NO STRONG FINDING
    # --------------------------------------------------------

    if not strong:

        return (
            "NO DISEASE-SPECIFIC MEDICINE SUGGESTED\n\n"
            "No selected X-ray finding was confidently detected, "
            "so disease-specific medicine information is not shown "
            "from this image.\n\n"
            "Borderline and abstention outputs are not used to "
            "select medicine."
        )

    # --------------------------------------------------------
    # STRONG FINDING(S)
    # --------------------------------------------------------

    sections = []

    for result in strong:

        finding = result["finding"]

        sections.append(
            format_medicine_information(
                finding
            )
        )

    text = (
        "\n\n"
        "----------------------------------------"
        "\n\n"
    ).join(sections)

    text += (
        "\n\nIMPORTANT:\n"
        "The items above are general educational medication/"
        "management information associated with clinically confirmed "
        "conditions. They are NOT prescriptions and do not mean that "
        "the patient should take these medicines. The AI finding must "
        "be professionally confirmed, and treatment depends on the "
        "underlying diagnosis, symptoms, medical history, allergies, "
        "other medicines, and clinician assessment. No dosage is "
        "provided by this research prototype."
    )

    return text


'''

s = s[:start] + new_function + s[end:]

p.write_text(s, encoding="utf-8")

print("CREATE_TREATMENT UPDATED")
print("No model, threshold or research result changed.")

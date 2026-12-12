from pathlib import Path

p = Path("app.py")
s = p.read_text(encoding="utf-8-sig")

# ============================================================
# REPLACE CREATE_TREATMENT
# ============================================================

start = s.find("def create_treatment(results):")

end = s.find(
    "# ============================================================\n# SPECIALIST",
    start
)

if start < 0 or end < 0:
    raise RuntimeError(
        "Could not locate create_treatment block."
    )

new_treatment = '''def create_treatment(results):

    strong, borderline = split_display_findings(results)

    # --------------------------------------------------------
    # NO STRONG MODEL FLAG
    # --------------------------------------------------------

    if not strong:

        if borderline:

            names = ", ".join(
                display_name(result["finding"])
                for result in borderline
            )

            return (
                "No condition-specific treatment is suggested "
                "from the borderline AI flag(s): "
                f"{names}.\\n\\n"
                "A classifier score slightly above a "
                "validation-derived threshold does not establish "
                "that the finding is present. Clinical and "
                "radiological confirmation is required before "
                "considering finding-specific management.\\n\\n"
                "Do not start medication or treatment solely "
                "because of this AI output."
            )

        return (
            "No finding-specific treatment information is shown "
            "because there is no strong model-flagged finding.\\n\\n"
            "Medication or treatment cannot be selected safely "
            "from an X-ray AI output alone."
        )

    # --------------------------------------------------------
    # STRONG MODEL FLAGS
    # --------------------------------------------------------

    sections = []

    for result in strong:

        finding = result["finding"]

        info = FINDING_INFO.get(
            finding
        )

        if info:

            sections.append(
                f"{display_name(finding)} "
                "[MODEL FLAG - NOT A CONFIRMED DIAGNOSIS]\\n\\n"
                f"{info['relief']}"
            )

    if sections:

        text = (
            "\\n\\n"
            "----------------------------------------"
            "\\n\\n"
        ).join(sections)

    else:

        text = (
            "No finding-specific educational information "
            "is available."
        )

    text += (
        "\\n\\nIMPORTANT:\\n"
        "The classifier output is not a confirmed diagnosis. "
        "This information is educational only and is not a "
        "prescription or treatment plan. Finding-specific "
        "management requires professional clinical and "
        "radiological confirmation. Do not start prescription "
        "medicines solely because of this AI output."
    )

    return text


'''

s = s[:start] + new_treatment + s[end:]


# ============================================================
# REPLACE CREATE_SPECIALIST
# ============================================================

start = s.find("def create_specialist(results):")

end = s.find(
    "# ============================================================\n# ANALYZE X-RAY",
    start
)

if start < 0 or end < 0:
    raise RuntimeError(
        "Could not locate create_specialist block."
    )

new_specialist = '''def create_specialist(results):

    strong, borderline = split_display_findings(results)
    uncertain = get_uncertain_findings(results)

    # --------------------------------------------------------
    # NO STRONG MODEL FLAG
    # --------------------------------------------------------

    if not strong:

        if borderline or uncertain:

            return (
                "Radiologist / General Physician\\n\\n"
                "The AI output is borderline, uncertain, or "
                "uses an abstention class. Professional review "
                "is recommended before interpreting it as a "
                "specific condition."
            )

        return (
            "Radiologist / General Physician\\n\\n"
            "No selected finding was strongly flagged, but "
            "professional interpretation is still required "
            "when clinically indicated."
        )

    # --------------------------------------------------------
    # STRONG MODEL FLAGS
    # --------------------------------------------------------

    doctors = []

    for result in strong:

        finding = result["finding"]

        info = FINDING_INFO.get(
            finding
        )

        if info:

            doctor = info["doctor"]

            if doctor not in doctors:
                doctors.append(doctor)

    # Always include radiology review.
    if "Radiologist" not in doctors:
        doctors.insert(
            0,
            "Radiologist"
        )

    text = "\\n".join(
        f"- {doctor}"
        for doctor in doctors
    )

    text += (
        "\\n\\nThese recommendations are based on AI model "
        "flags, not confirmed diagnoses."
    )

    return text


'''

s = s[:start] + new_specialist + s[end:]

p.write_text(
    s,
    encoding="utf-8"
)

print("TREATMENT + SPECIALIST SAFETY PATCH COMPLETE")
print("Frozen models, thresholds and research results unchanged.")

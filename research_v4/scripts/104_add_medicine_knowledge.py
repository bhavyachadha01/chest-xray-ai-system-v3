from pathlib import Path

p = Path("app.py")
s = p.read_text(encoding="utf-8-sig")

marker = "# ============================================================\n# TREATMENT"

if marker not in s:
    raise RuntimeError("TREATMENT section marker not found")

knowledge = r'''
# ============================================================
# EDUCATIONAL MEDICINE / MANAGEMENT KNOWLEDGE
# ============================================================
#
# Application-layer information only.
# This does NOT affect model inference, thresholds, training,
# validation, test metrics, or external validation.
#
# Medication classes/examples are shown only for STRONG
# classifier-supported findings. They are not prescriptions.
# ============================================================

MEDICINE_INFO = {

    "cardiomegaly": {
        "summary": (
            "Cardiomegaly is an imaging finding rather than a single "
            "disease. Treatment depends on the confirmed underlying "
            "cardiac cause."
        ),
        "medicines": [
            (
                "Diuretics",
                "may be used when clinically confirmed fluid overload "
                "or heart-failure-related congestion is present."
            ),
            (
                "ACE inhibitors or ARBs",
                "may be used for appropriate cardiovascular conditions "
                "such as hypertension or some forms of heart failure."
            ),
            (
                "Beta-blockers",
                "may be used for selected cardiac conditions when "
                "clinically appropriate."
            ),
        ],
        "note": (
            "An enlarged cardiac silhouette on an X-ray alone cannot "
            "determine which, if any, of these medicines is appropriate."
        ),
    },

    "emphysema": {
        "summary": (
            "If emphysema/COPD is clinically confirmed, management "
            "depends on symptoms, airflow limitation, exacerbation "
            "history, smoking status, and other clinical findings."
        ),
        "medicines": [
            (
                "Bronchodilator inhalers",
                "may be used to reduce airflow obstruction and symptoms "
                "in clinically confirmed COPD."
            ),
            (
                "Antimuscarinic or beta-agonist inhalers",
                "may be selected as short- or long-acting therapy "
                "depending on clinical assessment."
            ),
            (
                "Inhaled corticosteroid-containing therapy",
                "is used only in selected patients based on clinical "
                "indications and exacerbation risk."
            ),
        ],
        "note": (
            "An X-ray classifier cannot determine inhaler selection, "
            "dose, or whether COPD is clinically present."
        ),
    },

    "atelectasis": {
        "summary": (
            "Atelectasis has multiple causes and does not have one "
            "universal medicine."
        ),
        "medicines": [],
        "management": [
            "Breathing exercises or incentive spirometry may be used in appropriate clinical settings.",
            "Airway clearance may be appropriate when mucus obstruction contributes.",
            "The underlying cause must be identified and treated."
        ],
        "note": (
            "Antibiotics or other prescription medicines should not be "
            "selected solely from an AI-detected atelectatic appearance."
        ),
    },

    "pleural_effusion": {
        "summary": (
            "Pleural effusion is fluid around the lung and treatment "
            "depends on its underlying cause."
        ),
        "medicines": [
            (
                "Diuretics",
                "may be used when a clinician confirms a fluid-overload "
                "cause such as appropriate heart-failure-related effusion."
            ),
        ],
        "management": [
            "Some effusions require diagnostic sampling or drainage.",
            "Infectious, malignant, cardiac and other causes require different management."
        ],
        "note": (
            "The X-ray appearance alone cannot determine the cause of "
            "an effusion or the appropriate medicine."
        ),
    },

    "opacity": {
        "summary": (
            "Pulmonary opacity is a nonspecific radiographic finding "
            "with many possible causes."
        ),
        "medicines": [],
        "note": (
            "No medicine should be selected from an opacity alone. "
            "Clinical diagnosis is required before treatment."
        ),
    },

    "scarring": {
        "summary": (
            "Scarring is a radiographic finding and does not identify "
            "a single treatable cause."
        ),
        "medicines": [],
        "note": (
            "There is no general over-the-counter medicine that removes "
            "established lung scarring. Management depends on the cause "
            "and clinical symptoms."
        ),
    },

    "pneumothorax": {
        "summary": (
            "Pneumothorax can require urgent professional assessment "
            "and is not treated by selecting a general medicine from "
            "an X-ray AI output."
        ),
        "medicines": [],
        "management": [
            "Management may involve observation, oxygen in selected clinical settings, or pleural intervention depending on severity."
        ],
        "note": (
            "This class is also an abstention/low-support class in the "
            "final application."
        ),
    },

    "nodule": {
        "summary": (
            "A pulmonary nodule requires characterization and follow-up "
            "rather than automatic medication selection."
        ),
        "medicines": [],
        "management": [
            "Management may include comparison with prior imaging, follow-up imaging, or further clinical investigation."
        ],
        "note": (
            "This class is an abstention/low-support class in the final "
            "application."
        ),
    },
}


def format_medicine_information(finding):

    info = MEDICINE_INFO.get(finding)

    if not info:
        return (
            f"{display_name(finding)}\n\n"
            "No condition-specific educational medicine information "
            "is available."
        )

    lines = [
        display_name(finding),
        "",
        info["summary"],
    ]

    medicines = info.get("medicines", [])

    if medicines:

        lines.extend([
            "",
            "Medication classes that may be used after clinical confirmation:"
        ])

        for medicine_class, explanation in medicines:

            lines.append(
                f"- {medicine_class}: {explanation}"
            )

    management = info.get("management", [])

    if management:

        lines.extend([
            "",
            "General management information:"
        ])

        for item in management:

            lines.append(
                f"- {item}"
            )

    if info.get("note"):

        lines.extend([
            "",
            info["note"]
        ])

    return "\n".join(lines)


'''

s = s.replace(
    marker,
    knowledge + "\n" + marker,
    1
)

p.write_text(s, encoding="utf-8")

print("MEDICINE KNOWLEDGE LAYER ADDED")
print("Frozen model pipeline unchanged.")

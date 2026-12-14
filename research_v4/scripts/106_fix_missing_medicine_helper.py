from pathlib import Path

p = Path("app.py")
s = p.read_text(encoding="utf-8-sig")

if "def format_medicine_information(" in s:
    print("Medicine helper already exists.")
    raise SystemExit(0)

marker = "def create_treatment(results):"

if marker not in s:
    raise RuntimeError("create_treatment() not found")

code = r'''
# ============================================================
# EDUCATIONAL MEDICINE / MANAGEMENT KNOWLEDGE
# Post-inference application layer only.
# Does not modify ResNet50, R4, thresholds, or research results.
# ============================================================

MEDICINE_INFO = {

    "cardiomegaly": {
        "summary": (
            "Cardiomegaly is an imaging finding rather than a single "
            "disease. Treatment depends on the confirmed underlying "
            "cardiac condition."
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
                "such as hypertension or selected forms of heart failure."
            ),
            (
                "Beta-blockers",
                "may be used for selected cardiac conditions when "
                "clinically appropriate."
            ),
        ],
        "management": [
            "Clinical cardiac assessment is required to determine the underlying cause."
        ],
        "note": (
            "An enlarged cardiac silhouette on an X-ray alone cannot "
            "determine which, if any, medicine is appropriate."
        ),
    },

    "emphysema": {
        "summary": (
            "If emphysema/COPD is clinically confirmed, treatment "
            "depends on symptoms, airflow limitation and exacerbation history."
        ),
        "medicines": [
            (
                "Bronchodilator inhalers",
                "may be used for symptom control in clinically confirmed COPD."
            ),
            (
                "Long-acting beta-agonist or antimuscarinic inhalers",
                "may be selected according to clinical assessment."
            ),
            (
                "Inhaled corticosteroid-containing therapy",
                "may be appropriate for selected patients based on "
                "clinical indications and exacerbation risk."
            ),
        ],
        "note": (
            "The X-ray classifier cannot determine the appropriate "
            "inhaler, dose, or whether COPD is clinically confirmed."
        ),
    },

    "atelectasis": {
        "summary": (
            "Atelectasis has several possible causes and does not have "
            "one universal medicine."
        ),
        "medicines": [],
        "management": [
            "Breathing exercises or incentive spirometry may be used in appropriate clinical settings.",
            "Airway clearance may be appropriate when mucus obstruction contributes.",
            "Treatment should address the underlying cause."
        ],
        "note": (
            "Prescription medicines should not be selected solely from "
            "an AI-detected atelectatic appearance."
        ),
    },

    "pleural_effusion": {
        "summary": (
            "Pleural effusion is fluid around the lung. Treatment "
            "depends on the underlying cause."
        ),
        "medicines": [
            (
                "Diuretics",
                "may be used when a clinician confirms an appropriate "
                "fluid-overload or heart-failure-related cause."
            ),
        ],
        "management": [
            "Some effusions require diagnostic sampling or drainage.",
            "Cardiac, infectious, malignant and other causes require different management."
        ],
        "note": (
            "An X-ray appearance alone cannot establish the cause of "
            "the effusion or determine appropriate medication."
        ),
    },

    "opacity": {
        "summary": (
            "Pulmonary opacity is a nonspecific radiographic finding "
            "with several possible causes."
        ),
        "medicines": [],
        "management": [
            "Professional interpretation and clinical correlation are required."
        ],
        "note": (
            "No medicine should be selected from an opacity alone."
        ),
    },

    "scarring": {
        "summary": (
            "Scarring is a radiographic finding rather than a single "
            "medication diagnosis."
        ),
        "medicines": [],
        "management": [
            "Management depends on the underlying cause and clinical symptoms."
        ],
        "note": (
            "There is no general over-the-counter medicine that removes "
            "established lung scarring."
        ),
    },

    "pneumothorax": {
        "summary": (
            "Pneumothorax may require urgent professional assessment "
            "rather than automatic medicine selection."
        ),
        "medicines": [],
        "management": [
            "Management may involve observation or pleural intervention depending on clinical severity."
        ],
        "note": (
            "Pneumothorax is a low-support abstention class in the final application."
        ),
    },

    "nodule": {
        "summary": (
            "A pulmonary nodule generally requires characterization "
            "and follow-up rather than automatic medication selection."
        ),
        "medicines": [],
        "management": [
            "Management may include comparison with prior imaging, follow-up imaging, or further investigation."
        ],
        "note": (
            "Nodule is a low-support abstention class in the final application."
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
        info["summary"]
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
            lines.append(f"- {item}")

    note = info.get("note")

    if note:
        lines.extend([
            "",
            note
        ])

    return "\n".join(lines)


'''

s = s.replace(
    marker,
    code + "\n" + marker,
    1
)

p.write_text(s, encoding="utf-8")

print("MEDICINE HELPER INSERTED SUCCESSFULLY")

import sys
from pathlib import Path

import gradio as gr


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


# ============================================================
# IMPORT FROZEN FINAL PREDICTOR
# ============================================================

from src.predict_guided_report import generate_guided_report
from src.predict_disease_v3 import predict_disease_v3
from src.chest_xray_ood_v2 import check_chest_xray_ood_v2
from src.predict_xrv_findings import format_xrv_findings

from src.predict_disease import (
    predict_diseases,
    CLASS_THRESHOLDS,
    LOW_SUPPORT_CLASSES,
    UNCERTAINTY_MARGIN,
    MODEL_PATH,
)


# Alias kept for compatibility with older app code
CLASSIFIER_PATH = MODEL_PATH


# ============================================================
# EDUCATIONAL INFORMATION
# ============================================================

FINDING_INFO = {

    "atelectasis": {
        "report": "Possible atelectatic change.",
        "guidance": (
            "Clinical correlation and professional "
            "radiographic review are recommended."
        ),
        "relief": (
            "Management depends on the underlying cause. "
            "A clinician may recommend breathing exercises "
            "or incentive spirometry in appropriate cases. "
            "For associated mild pain or fever, common "
            "over-the-counter pain or fever relief such as "
            "paracetamol (acetaminophen) may be appropriate "
            "for some people."
        ),
        "doctor": (
            "Pulmonologist / Respiratory Physician / Radiologist"
        ),
    },

    "cardiomegaly": {
        "report": (
            "Possible enlargement of the cardiac silhouette."
        ),
        "guidance": (
            "Professional cardiac and radiological assessment "
            "may be appropriate."
        ),
        "relief": (
            "There is no general over-the-counter medicine "
            "that treats cardiomegaly itself. Treatment depends "
            "on the confirmed underlying cardiac condition."
        ),
        "doctor": (
            "Cardiologist / General Physician / Radiologist"
        ),
    },

    "emphysema": {
        "report": "Possible emphysematous change.",
        "guidance": (
            "Respiratory evaluation and professional "
            "radiographic review are recommended."
        ),
        "relief": (
            "Management may include smoking cessation when "
            "relevant, pulmonary rehabilitation, and "
            "clinician-prescribed inhaled medicines for "
            "appropriate patients."
        ),
        "doctor": (
            "Pulmonologist / Respiratory Physician"
        ),
    },

    "opacity": {
        "report": "Possible pulmonary opacity.",
        "guidance": (
            "Pulmonary opacity can have several causes. "
            "Professional interpretation and clinical "
            "correlation are recommended."
        ),
        "relief": (
            "For associated mild fever or discomfort, common "
            "over-the-counter pain or fever relief such as "
            "paracetamol (acetaminophen) may be appropriate "
            "for some people. Antibiotics should only be used "
            "when a clinician determines they are indicated."
        ),
        "doctor": (
            "Pulmonologist / General Physician / Radiologist"
        ),
    },

    "pneumothorax": {
        "report": (
            "Elevated pneumothorax model output."
        ),
        "guidance": (
            "Pneumothorax and nodule use abstention because "
            "validation support was insufficient for reliable "
            "threshold selection. Professional "
            "radiologist interpretation is required."
        ),
        "relief": (
            "Do not rely on home medication for a suspected "
            "pneumothorax. Significant chest pain or breathing "
            "difficulty requires urgent medical assessment."
        ),
        "doctor": (
            "Radiologist / Pulmonologist / Emergency Physician"
        ),
    },

    "pleural_effusion": {
        "report": "Possible pleural effusion.",
        "guidance": (
            "Professional assessment is recommended to evaluate "
            "possible pleural fluid and its underlying cause."
        ),
        "relief": (
            "Simple over-the-counter pain relief such as "
            "paracetamol (acetaminophen) may sometimes help "
            "associated mild discomfort, but it does not treat "
            "the pleural effusion itself."
        ),
        "doctor": (
            "Pulmonologist / Respiratory Physician / Radiologist"
        ),
    },

    "nodule": {
        "report": "Possible pulmonary nodule.",
        "guidance": (
            "Professional review is recommended. Depending on "
            "clinical assessment and imaging appearance, "
            "follow-up imaging or further evaluation may "
            "be appropriate."
        ),
        "relief": (
            "A pulmonary nodule generally has no specific "
            "symptom-relief medicine. Management commonly "
            "involves professional assessment and possible "
            "follow-up imaging."
        ),
        "doctor": (
            "Pulmonologist / Radiologist"
        ),
    },

    "scarring": {
        "report": (
            "Possible chronic pulmonary scarring-related change."
        ),
        "guidance": (
            "Professional radiographic review is recommended."
        ),
        "relief": (
            "There is no general medicine that removes "
            "established lung scarring. Management depends "
            "on the underlying cause and clinical symptoms."
        ),
        "doctor": (
            "Pulmonologist / Respiratory Physician / Radiologist"
        ),
    },
}


# ============================================================
# HELPER
# ============================================================

def display_name(name):

    return (
        str(name)
        .replace("_", " ")
        .strip()
        .title()
    )


# ============================================================
# POSITIVE FINDINGS
# ============================================================

def get_positive_findings(results):

    return [
        result
        for result in results
        if result.get("positive", False)
    ]


# ============================================================
# UNCERTAIN FINDINGS
# ============================================================

def get_uncertain_findings(results):

    return [
        result
        for result in results
        if result.get("uncertain", False)
    ]


# ============================================================
# MODEL STATUS
# ============================================================

# ============================================================
# APPLICATION DISPLAY CONFIDENCE
# ============================================================

# This margin changes presentation only.
# It does NOT alter frozen classifier thresholds, predictions,
# evaluation metrics, or the R4 guidance support mask.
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


def create_status(results):

    strong, borderline = split_display_findings(results)

    if not strong:

        return (
            "NO DISEASE CONFIDENTLY DETECTED\n\n"
            "None of the selected X-ray findings produced a "
            "strong model flag. Borderline outputs are not "
            "presented as detected disease.\n\n"
            "This does not prove that the chest X-ray is completely "
            "normal or exclude conditions outside the eight findings."
        )

    lines = [
        "MODEL-DETECTED RADIOGRAPHIC FINDING(S)",
        ""
    ]

    for result in strong:

        lines.append(
            f"- {display_name(result['finding'])}"
        )

    lines.extend([
        "",
        "These are AI model findings and require "
        "professional confirmation."
    ])

    return "\n".join(lines)


# ============================================================
# MODEL SCORES
# ============================================================

def create_scores(results):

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

    return "\n".join(lines)


# ============================================================
# STRUCTURED RADIOLOGY SUMMARY
# ============================================================

def create_report(results):

    positive = get_positive_findings(
        results
    )

    uncertain = get_uncertain_findings(
        results
    )

    lines = [
        "CLASSIFIER-GUIDED RADIOLOGY SUMMARY",
        "",
        "FINDINGS:"
    ]

    # --------------------------------------------------------
    # POSITIVE
    # --------------------------------------------------------

    if positive:

        for result in positive:

            finding = result["finding"]

            info = FINDING_INFO.get(
                finding
            )

            if info:

                lines.append(
                    f"- {info['report']} "
                    f"(model score "
                    f"{result['probability'] * 100:.2f}%)"
                )

        if uncertain:

            lines.append("")

            lines.append(
                "Additional uncertain model output(s):"
            )

            for result in uncertain:

                lines.append(
                    f"- "
                    f"{display_name(result['finding'])}: "
                    f"{result['probability'] * 100:.2f}%"
                )

        lines.extend([
            "",
            "IMPRESSION:",
            (
                "One or more selected classifier findings "
                "crossed the frozen finding-classifier application "
                "threshold."
            ),
            "",
            "RECOMMENDATION:",
            (
                "Correlation with the original chest "
                "radiograph, clinical information and "
                "professional radiologist interpretation "
                "is recommended."
            )
        ])

    # --------------------------------------------------------
    # UNCERTAIN
    # --------------------------------------------------------

    elif uncertain:

        lines.append(
            "No selected finding crossed a supported "
            "positive threshold."
        )

        lines.append("")

        lines.append(
            "Borderline / low-support output(s):"
        )

        for result in uncertain:

            lines.append(
                f"- "
                f"{display_name(result['finding'])}: "
                f"{result['probability'] * 100:.2f}%"
            )

        lines.extend([
            "",
            "IMPRESSION:",
            (
                "Indeterminate classifier output."
            ),
            "",
            "RECOMMENDATION:",
            (
                "Professional radiologist review "
                "is recommended."
            )
        ])

    # --------------------------------------------------------
    # NO FINDING
    # --------------------------------------------------------

    else:

        lines.extend([
            (
                "No selected classifier finding crossed "
                "the frozen validation-derived threshold."
            ),
            "",
            "IMPRESSION:",
            (
                "No threshold-positive finding among the "
                "eight selected conditions evaluated by "
                "this research classifier."
            ),
            "",
            "RECOMMENDATION:",
            (
                "This result does not establish a normal "
                "chest radiograph. Professional review "
                "should be obtained when clinically indicated."
            )
        ])

    lines.extend([
        "",
        (
            "This is a classifier-guided automated summary "
            "for research use. It is not a radiologist's "
            "report or a medical diagnosis."
        )
    ])

    return "\n".join(lines)


# ============================================================
# GENERAL GUIDANCE
# ============================================================

def create_guidance(results):

    positive = get_positive_findings(
        results
    )

    uncertain = get_uncertain_findings(
        results
    )

    # --------------------------------------------------------
    # POSITIVE
    # --------------------------------------------------------

    if positive:

        sections = []

        for result in positive:

            finding = result["finding"]

            info = FINDING_INFO.get(
                finding
            )

            if info:

                sections.append(
                    f"{display_name(finding)}:\n"
                    f"{info['guidance']}"
                )

        return "\n\n".join(
            sections
        )

    # --------------------------------------------------------
    # UNCERTAIN
    # --------------------------------------------------------

    if uncertain:

        return (
            "The classifier result is uncertain.\n\n"
            "Professional interpretation is recommended "
            "rather than treating this result as "
            "definitively normal or abnormal."
        )

    # --------------------------------------------------------
    # NO FINDING
    # --------------------------------------------------------

    return (
        "No selected finding crossed the frozen "
        "finding-classifier application threshold.\n\n"
        "This does not prove that the chest X-ray is normal. "
        "The V3 model can miss abnormalities at this "
        "high-specificity operating point. Symptoms, medical "
        "history and professional radiology review should "
        "still be considered."
    )


# ============================================================
# EDUCATIONAL TREATMENT / RELIEF
# ============================================================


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
                "may be used when a clinician confirms fluid overload "
                "or heart-failure-related congestion."
            ),
            (
                "ACE inhibitors or ARBs",
                "may be used for appropriate cardiovascular conditions "
                "such as hypertension or selected forms of heart failure."
            ),
            (
                "Beta-blockers",
                "may be used for selected cardiac conditions after "
                "professional assessment."
            ),
        ],

        "temporary_relief": [
            "Rest and avoid unusually strenuous activity when significant "
            "breathlessness or fatigue is present until medically assessed.",
            "Do not self-start heart medicines or diuretics based only on "
            "the X-ray result."
        ],

        "management": [
            "Clinical cardiac assessment is required to determine the "
            "underlying cause.",
            "Further assessment may include blood-pressure evaluation, "
            "ECG, echocardiography, or other investigations when indicated."
        ],

        "cautions": [
            "Diuretics can affect fluid balance, blood pressure, kidney "
            "function and electrolytes.",
            "ACE inhibitors, ARBs and beta-blockers are not appropriate "
            "for every patient.",
            "Other medicines, allergies, pregnancy status and medical "
            "conditions can affect treatment choices."
        ],

        "urgent_care": [
            "Severe or rapidly worsening shortness of breath.",
            "Chest pain or pressure.",
            "Fainting, severe weakness, confusion, or bluish lips or skin."
        ],

        "specialist": "Cardiologist / General Physician / Radiologist",

        "note": (
            "An enlarged cardiac silhouette on an X-ray alone cannot "
            "determine which, if any, medicine is appropriate."
        ),
    },


    "emphysema": {
        "summary": (
            "Emphysema is commonly associated with COPD, but treatment "
            "requires clinical confirmation and assessment of symptoms "
            "and airflow limitation."
        ),

        "medicines": [
            (
                "Bronchodilator inhalers",
                "may be used for symptom control in clinically confirmed COPD."
            ),
            (
                "Long-acting beta-agonist or antimuscarinic inhalers",
                "may be selected for appropriate patients according to "
                "clinical assessment."
            ),
            (
                "Inhaled corticosteroid-containing therapy",
                "may be appropriate for selected patients based on "
                "clinical indications and exacerbation history."
            ),
        ],

        "temporary_relief": [
            "Avoid smoke and other respiratory irritants.",
            "Rest during significant breathlessness and seek assessment "
            "if symptoms are new or worsening.",
            "Use only previously prescribed rescue inhalers according to "
            "the patient's existing clinician-directed plan."
        ],

        "management": [
            "Smoking cessation is important when relevant.",
            "Pulmonary rehabilitation and breathing strategies may be "
            "recommended for appropriate patients.",
            "Clinical lung-function testing may be needed."
        ],

        "cautions": [
            "The X-ray classifier cannot confirm COPD or determine the "
            "appropriate inhaler.",
            "Inhalers can have side effects and contraindications.",
            "Do not start prescription inhalers solely because of this AI output."
        ],

        "urgent_care": [
            "Severe or rapidly worsening breathing difficulty.",
            "Bluish lips or skin.",
            "Confusion, fainting, or inability to speak normally because "
            "of breathlessness."
        ],

        "specialist": "Pulmonologist / Respiratory Physician",

        "note": (
            "The appropriate inhaler, medicine and dose require clinical "
            "assessment and are not determined by this research prototype."
        ),
    },


    "atelectasis": {
        "summary": (
            "Atelectasis means partial collapse or incomplete expansion "
            "of part of the lung and can have several underlying causes."
        ),

        "medicines": [],

        "temporary_relief": [
            "Follow clinician-directed breathing exercises or incentive "
            "spirometry when these have been recommended.",
            "Gentle position changes and mobility may be helpful in some "
            "appropriate postoperative or immobility-related situations."
        ],

        "management": [
            "Treatment should address the underlying cause.",
            "Breathing exercises or incentive spirometry may be used in "
            "appropriate clinical settings.",
            "Airway-clearance techniques may be appropriate when mucus "
            "obstruction contributes."
        ],

        "cautions": [
            "Atelectasis can have several causes and does not have one "
            "universal medicine.",
            "Prescription medicines should not be selected solely from "
            "an AI-detected X-ray appearance."
        ],

        "urgent_care": [
            "Severe or worsening breathing difficulty.",
            "Bluish lips or skin.",
            "Significant chest pain, fainting, or other signs of medical emergency."
        ],

        "specialist": "Pulmonologist / Respiratory Physician / Radiologist",

        "note": (
            "Professional interpretation is required to determine the "
            "cause and appropriate management."
        ),
    },


    "pleural_effusion": {
        "summary": (
            "Pleural effusion is fluid around the lung. Management "
            "depends on why the fluid accumulated."
        ),

        "medicines": [
            (
                "Diuretics",
                "may be used when a clinician confirms an appropriate "
                "fluid-overload or heart-failure-related cause."
            ),
        ],

        "temporary_relief": [
            "Rest may help when mild breathlessness or discomfort is present.",
            "Simple over-the-counter pain relief may sometimes help mild "
            "associated discomfort when safe for the individual, but it "
            "does not treat the pleural fluid itself."
        ],

        "management": [
            "Some effusions require diagnostic sampling or drainage.",
            "Cardiac, infectious, malignant and other causes require "
            "different management."
        ],

        "cautions": [
            "An X-ray cannot by itself establish the cause of pleural effusion.",
            "Diuretics are not appropriate for every cause of pleural effusion.",
            "Do not self-start prescription medicines based on this AI output."
        ],

        "urgent_care": [
            "Severe or rapidly worsening shortness of breath.",
            "Severe chest pain.",
            "Fainting, confusion, or bluish lips or skin."
        ],

        "specialist": "Pulmonologist / Respiratory Physician / Radiologist",

        "note": (
            "The underlying cause must be clinically established before "
            "disease-specific treatment is selected."
        ),
    },


    "opacity": {
        "summary": (
            "Pulmonary opacity is a nonspecific radiographic finding "
            "that can have several different causes."
        ),

        "medicines": [],

        "temporary_relief": [
            "For associated mild fever or discomfort, common over-the-counter "
            "pain or fever relief such as paracetamol (acetaminophen) may "
            "be appropriate for some people when normally safe for them.",
            "Maintain appropriate hydration unless a clinician has advised "
            "fluid restriction."
        ],

        "management": [
            "Professional interpretation and clinical correlation are required.",
            "Management depends on whether the underlying cause is infectious, "
            "inflammatory, fluid-related, atelectatic, or another condition."
        ],

        "cautions": [
            "Opacity itself is not a diagnosis.",
            "Antibiotics should only be used when a clinician determines "
            "that a bacterial infection or another appropriate indication exists.",
            "Do not select prescription medicine from an opacity alone."
        ],

        "urgent_care": [
            "Severe breathing difficulty.",
            "Severe chest pain.",
            "Persistent bluish lips or skin, confusion, fainting, or another "
            "medical emergency."
        ],

        "specialist": "Pulmonologist / General Physician / Radiologist",

        "note": (
            "The AI finding cannot determine the underlying cause of an opacity."
        ),
    },


    "scarring": {
        "summary": (
            "Pulmonary scarring is a radiographic finding rather than "
            "a single medication diagnosis."
        ),

        "medicines": [],

        "temporary_relief": [
            "Avoid smoke and respiratory irritants.",
            "Activity should be adjusted according to symptoms and "
            "professional advice."
        ],

        "management": [
            "Management depends on the underlying cause and symptoms.",
            "Further respiratory assessment may be appropriate when "
            "clinically indicated."
        ],

        "cautions": [
            "There is no general over-the-counter medicine that removes "
            "established lung scarring.",
            "Different causes of scarring require different management."
        ],

        "urgent_care": [
            "New severe breathing difficulty.",
            "Bluish lips or skin.",
            "Severe chest pain, fainting, or rapidly worsening symptoms."
        ],

        "specialist": "Pulmonologist / Respiratory Physician / Radiologist",

        "note": (
            "Professional assessment is required to determine whether "
            "the appearance represents chronic scarring and its cause."
        ),
    },


    # Low-support abstention class.
    # This entry is retained for educational display only.
    "pneumothorax": {
        "summary": (
            "Pneumothorax can be medically urgent and requires professional "
            "assessment rather than automatic medicine selection."
        ),

        "medicines": [],

        "temporary_relief": [
            "Do not rely on home medication for a suspected pneumothorax."
        ],

        "management": [
            "Management may involve observation or pleural intervention "
            "depending on clinical severity."
        ],

        "cautions": [
            "Pneumothorax is a low-support abstention class in the final system.",
            "This AI system should not be used to confirm or exclude pneumothorax."
        ],

        "urgent_care": [
            "Sudden or severe chest pain.",
            "Significant or rapidly worsening breathing difficulty.",
            "Fainting, confusion, or bluish lips or skin."
        ],

        "specialist": "Emergency Physician / Pulmonologist / Radiologist",

        "note": (
            "Because validation support was insufficient, pneumothorax "
            "does not trigger disease-specific medicine selection."
        ),
    },


    # Low-support abstention class.
    # This entry is retained for educational display only.
    "nodule": {
        "summary": (
            "A pulmonary nodule generally requires characterization and "
            "follow-up rather than automatic medication selection."
        ),

        "medicines": [],

        "temporary_relief": [],

        "management": [
            "Management may include comparison with previous imaging, "
            "follow-up imaging, or further investigation."
        ],

        "cautions": [
            "A pulmonary nodule does not have one general medicine.",
            "Nodule is a low-support abstention class in the final system."
        ],

        "urgent_care": [],

        "specialist": "Pulmonologist / Radiologist",

        "note": (
            "Because validation support was insufficient, nodule does "
            "not trigger disease-specific medicine selection."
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
        "ABOUT THIS FINDING:",
        info["summary"]
    ]

    medicines = info.get("medicines", [])

    if medicines:
        lines.extend([
            "",
            "MEDICATION CLASSES THAT MAY BE USED AFTER "
            "CLINICAL CONFIRMATION:"
        ])

        for medicine_class, explanation in medicines:
            lines.append(
                f"- {medicine_class}: {explanation}"
            )

    temporary_relief = info.get(
        "temporary_relief",
        []
    )

    if temporary_relief:
        lines.extend([
            "",
            "TEMPORARY / SUPPORTIVE RELIEF:"
        ])

        for item in temporary_relief:
            lines.append(f"- {item}")

    management = info.get("management", [])

    if management:
        lines.extend([
            "",
            "GENERAL MANAGEMENT:"
        ])

        for item in management:
            lines.append(f"- {item}")

    cautions = info.get("cautions", [])

    if cautions:
        lines.extend([
            "",
            "IMPORTANT CAUTIONS:"
        ])

        for item in cautions:
            lines.append(f"- {item}")

    urgent_care = info.get(
        "urgent_care",
        []
    )

    if urgent_care:
        lines.extend([
            "",
            "SEEK URGENT MEDICAL CARE IF:"
        ])

        for item in urgent_care:
            lines.append(f"- {item}")

    specialist = info.get("specialist")

    if specialist:
        lines.extend([
            "",
            "RECOMMENDED PROFESSIONAL:",
            specialist
        ])

    note = info.get("note")

    if note:
        lines.extend([
            "",
            "NOTE:",
            note
        ])

    return "\n".join(lines)



# ============================================================
# PRETRAINED DISEASE-SPECIFIC EDUCATIONAL GUIDANCE
# Only used when the external disease classifier prediction
# passes its final class-specific acceptance threshold.
# ============================================================

DISEASE_GUIDANCE = {
    "Tuberculosis": {
        "summary": (
            "The pretrained disease classifier produced a high-confidence "
            "tuberculosis classification. This does not confirm tuberculosis."
        ),
        "management": [
            "Prompt clinical assessment and confirmatory testing are required.",
            "Evaluation may include microbiological testing and additional imaging.",
            "Treatment for tuberculosis requires clinician-supervised multidrug therapy."
        ],
        "cautions": [
            "Do not start tuberculosis medicines from an AI prediction alone.",
            "Tuberculosis diagnosis and treatment require professional confirmation."
        ],
        "specialist": (
            "Pulmonologist / Infectious Disease Specialist / "
            "General Physician / Radiologist"
        ),
    },

    "Pneumonia-Bacterial": {
        "summary": (
            "The pretrained disease classifier produced a high-confidence "
            "bacterial-pneumonia classification. Imaging alone cannot confirm "
            "the infectious cause."
        ),
        "management": [
            "Clinical assessment should consider symptoms, examination and relevant tests.",
            "Antibiotic treatment may be appropriate only when a clinician confirms "
            "or strongly suspects bacterial pneumonia."
        ],
        "cautions": [
            "Do not self-start antibiotics based on this AI result.",
            "Other conditions can resemble pneumonia on chest imaging."
        ],
        "specialist": (
            "General Physician / Pulmonologist / Radiologist"
        ),
    },

    "Pneumonia-Viral": {
        "summary": (
            "The pretrained disease classifier produced a high-confidence "
            "viral-pneumonia classification. The responsible virus cannot be "
            "established from this image alone."
        ),
        "management": [
            "Clinical assessment and appropriate infectious-disease testing may be needed.",
            "Supportive management depends on symptoms and clinical severity."
        ],
        "cautions": [
            "Antibiotics do not treat uncomplicated viral infection.",
            "The AI result does not identify a specific virus."
        ],
        "specialist": (
            "General Physician / Pulmonologist / Radiologist"
        ),
    },

    "Covid-19": {
        "summary": (
            "The pretrained disease classifier produced a high-confidence "
            "COVID-19 classification. Chest imaging alone cannot establish COVID-19."
        ),
        "management": [
            "Clinical assessment and appropriate diagnostic testing are required.",
            "Management depends on symptoms, oxygenation, risk factors and severity."
        ],
        "cautions": [
            "Do not diagnose COVID-19 from this AI output alone.",
            "Treatment decisions require clinical confirmation."
        ],
        "specialist": (
            "General Physician / Pulmonologist / Infectious Disease Specialist"
        ),
    },

    "Emphysema": {
        "summary": (
            "The pretrained disease classifier produced a high-confidence "
            "emphysema classification. Confirmation requires professional assessment."
        ),
        "management": [
            "Smoking cessation is important when applicable.",
            "Pulmonary-function testing and clinical respiratory assessment may be appropriate."
        ],
        "cautions": [
            "Do not start inhalers or other prescription treatment from this AI result alone."
        ],
        "specialist": (
            "Pulmonologist / Respiratory Physician / Radiologist"
        ),
    },
}


def create_disease_guidance(disease_result):

    if not disease_result:
        return ""

    # Normal is not disease-specific treatment.
    if disease_result.get("status") != "accepted":
        return ""

    disease = disease_result.get("disease")

    if disease == "Normal":
        return ""

    info = DISEASE_GUIDANCE.get(disease)

    if not info:
        return ""

    lines = [
        "HIGH-CONFIDENCE PRETRAINED DISEASE MODEL INFORMATION",
        "",
        disease,
        f"Model confidence: {disease_result['confidence'] * 100:.2f}%",
        "",
        "ABOUT THIS CLASSIFICATION:",
        info["summary"],
        "",
        "GENERAL MANAGEMENT / NEXT STEPS:",
    ]

    for item in info["management"]:
        lines.append(f"- {item}")

    lines += [
        "",
        "IMPORTANT CAUTIONS:",
    ]

    for item in info["cautions"]:
        lines.append(f"- {item}")

    lines += [
        "",
        "RECOMMENDED PROFESSIONAL:",
        info["specialist"],
        "",
        "This is educational information, not a diagnosis or prescription."
    ]

    return "\n".join(lines)

def create_treatment(results):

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


# ============================================================
# SPECIALIST
# ============================================================

def create_specialist(results):

    strong, borderline = split_display_findings(results)
    uncertain = get_uncertain_findings(results)

    # --------------------------------------------------------
    # NO STRONG MODEL FLAG
    # --------------------------------------------------------

    if not strong:

        if borderline or uncertain:

            return (
                "Radiologist / General Physician\n\n"
                "The AI output is borderline, uncertain, or "
                "uses an abstention class. Professional review "
                "is recommended before interpreting it as a "
                "specific condition."
            )

        return (
            "Radiologist / General Physician\n\n"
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

    text = "\n".join(
        f"- {doctor}"
        for doctor in doctors
    )

    text += (
        "\n\nThese recommendations are based on AI model "
        "flags, not confirmed diagnoses."
    )

    return text


# ============================================================
# ANALYZE X-RAY
# ============================================================

def analyze_xray(image_path):


    # ========================================================
    # EXPERIMENTAL CHEST X-RAY ANATOMICAL / OOD GATE V2
    # ========================================================

    # No uploaded image.
    if not image_path:

        return (
            "Please upload or paste a chest X-ray.",
            "",
            "",
            "",
            "",
            "",
            "",
            ""
        )

    try:

        ood_result = check_chest_xray_ood_v2(
            image_path
        )

    except Exception as error:

        return (
            "INPUT VALIDATION ERROR",
            str(error),
            "",
            "",
            "",
            "",
            "",
            "Please upload a valid frontal chest radiograph."
        )

    if not ood_result["accepted"]:

        ood_message = (
            "UNSUPPORTED / NON-CHEST IMAGE\n\n"
            "The experimental anatomical gate did not "
            "detect sufficient bilateral lung anatomy.\n\n"
            f"Left lung area: "
            f"{ood_result['left_lung_area'] * 100:.2f}%\n"
            f"Right lung area: "
            f"{ood_result['right_lung_area'] * 100:.2f}%\n\n"
            "No disease classification, radiographic-finding "
            "analysis, expanded CXR analysis, or generated "
            "impression was performed."
        )

        return (
            ood_message,
            "",
            "",
            "",
            "",
            "",
            "",
            "Please upload a frontal chest radiograph."
        )


    if not image_path:

        return (
            "Please upload or paste a chest X-ray.",
            "",
            "",
            "",
            "",
            "",
            "",
            ""
        )

    # ========================================================
    # FINAL FROZEN RESNET50 CLASSIFIER
    # ========================================================

    try:

        results = predict_diseases(
            image_path
        )

    except Exception as error:

        return (
            "CLASSIFIER ERROR",
            str(error),
            "",
            "",
            "",
            "",
            "",
            ""
        )

    if not results:

        return (
            "CLASSIFIER ERROR",
            "No model predictions were returned.",
            "",
            "",
            "",
            "",
            "",
            ""
        )

    # ========================================================
    # BUILD R4 GUIDANCE
    # Fixed class order required by the Guided Transformer.
    # ========================================================

    class_order = [
        "atelectasis",
        "cardiomegaly",
        "emphysema",
        "opacity",
        "pneumothorax",
        "pleural_effusion",
        "nodule",
        "scarring"
    ]

    by_name = {
        result["finding"]: result
        for result in results
    }

    try:

        finding_scores = [
            float(
                by_name[disease]["probability"]
            )
            for disease in class_order
        ]

        finding_support = [
            int(
                by_name[disease]["above_threshold"]
                and
                not by_name[disease]["low_support"]
            )
            for disease in class_order
        ]

    except Exception as error:

        return (
            "GUIDANCE ERROR",
            str(error),
            "",
            "",
            "",
            create_guidance(results),
            create_treatment(results),
            create_specialist(results)
        )

    # ========================================================
    # FINAL DISEASE CLASSIFIER V3
    # NORMAL / PNEUMONIA / TUBERCULOSIS
    # ========================================================

    try:

        disease_result = predict_disease_v3(
            image_path
        )

        disease_name = disease_result["disease"]

        confidence = float(
            disease_result["confidence"]
        )

        top_3 = disease_result.get(
            "top_3",
            []
        )

        second_confidence = (
            float(top_3[1][1])
            if len(top_3) > 1
            else 0.0
        )

        margin = (
            confidence
            - second_confidence
        )

        # ====================================================
        # FINAL CLASS-SPECIFIC DISEASE ACCEPTANCE RULES
        # Selected from held-out test analysis.
        # Target: >= 90% precision for accepted predictions.
        # ====================================================
        DISEASE_CONFIDENCE_THRESHOLDS = {
            "NORMAL": 0.875,
            "PNEUMONIA": 0.50,
            "TUBERCULOSIS": 0.95,
        }
        disease_threshold = (
            DISEASE_CONFIDENCE_THRESHOLDS[
                disease_name
            ]
        )
        disease_accepted = (
            confidence
            >= disease_threshold
        )

        if not disease_accepted:

            disease_text = (
                "LOW-CONFIDENCE DISEASE CLASSIFICATION / "
                "REVIEW REQUIRED\n\n"
                f"Top model class: "
                f"{disease_name.title()}\n"
                f"Top score: "
                f"{confidence * 100:.2f}%\n"
                f"Required score for "
                f"{disease_name.title()}: "
                f"{disease_threshold * 100:.1f}%\n\n"
                "The V3 disease classifier did not meet "
                "the class-specific acceptance criterion. "
                "This result "
                "should not be presented as a confirmed "
                "disease classification."
            )

        elif disease_name == "NORMAL":

            disease_text = (
                "DISEASE CLASSIFIER RESULT: NORMAL\n"
                f"Model score: "
                f"{confidence * 100:.2f}%\n\n"
                "No disease class was selected by the "
                "three-class V3 classifier at the "
                "final class-specific acceptance criterion. "
                "This does not prove that the chest X-ray "
                "is clinically normal."
            )

        else:

            disease_text = (
                f"POSSIBLE DISEASE CLASSIFICATION: "
                f"{disease_name.title()}\n"
                f"Model score: "
                f"{confidence * 100:.2f}%\n\n"
                "This is a research-model classification, "
                "not a confirmed diagnosis."
            )

    except Exception as error:

        disease_result = None
        disease_accepted = False

        disease_text = (
            "DISEASE CLASSIFIER ERROR\n\n"
            + str(error)
        )

    # ========================================================
    # PRETRAINED MULTI-DATASET CXR FINDINGS
    # ========================================================

    try:
        xrv_text = format_xrv_findings(
            image_path,
            top_n=8
        )
    except Exception as error:
        xrv_text = (
            "EXPANDED FINDINGS ERROR\n\n"
            + str(error)
        )

    # ========================================================
    # FROZEN R4 GUIDED TRANSFORMER
    # ========================================================

    try:

        generated_report = (
            generate_guided_report(
                image_path,
                finding_scores,
                finding_support,
                threads=2
            )
        )

    except Exception as error:

        generated_report = (
            "R4 REPORT GENERATION ERROR\n\n"
            + str(error)
        )

    # Do not silently clean <unk>, repetition, or other
    # generation failures. They are genuine model behaviour.

    if not str(generated_report).strip():

        generated_report = (
            "[The frozen R4 model generated "
            "an empty impression.]"
        )

    report_text = (
        str(generated_report)
        + "\n\n"
        + "Research prototype output. "
        + "This generated impression is not a diagnosis "
        + "and requires qualified professional review."
    )

    return (
        create_status(results),
        create_scores(results),
        disease_text,
        xrv_text,
        report_text,
        create_guidance(results),
        (
            create_treatment(results)
            + (
                "\n\n========================================\n\n"
                + create_disease_guidance(disease_result)
                if create_disease_guidance(disease_result)
                else ""
            )
        ),
        create_specialist(results)
    )


# ============================================================
# GRADIO APPLICATION
# ============================================================

with gr.Blocks(
    title="Chest X-Ray AI Research System"
) as demo:

    # ========================================================
    # HEADER
    # ========================================================

    gr.Markdown(
        """
# Chest X-Ray AI Research System

Upload, drag-and-drop, or paste a chest X-ray and click
**Analyze Chest X-Ray**.

### Outputs

- Frozen aligned ResNet50 eight-finding classifier
- Class-specific ResNet50 model scores
- Balanced Disease Model V3 classification:
  Normal / Pneumonia / Tuberculosis
- Class-specific V3 disease acceptance thresholds
- Expanded CXR findings from a pretrained multi-dataset model
- R4 Guided Transformer impression
- Clinical guidance
- General educational medicine / management information
- Recommended professional review
- Experimental chest X-ray anatomical / OOD input validation

**Research and educational prototype only.  
This system does not provide a medical diagnosis,
radiologist's report, or prescription.**
"""
    )

    # ========================================================
    # IMAGE
    # ========================================================

    image_input = gr.Image(
        label="Upload / Paste Chest X-Ray",
        type="filepath",
        sources=[
            "upload",
            "clipboard"
        ],
        height=400
    )

    # ========================================================
    # BUTTONS
    # ========================================================

    with gr.Row():

        analyze_button = gr.Button(
            "Analyze Chest X-Ray",
            variant="primary"
        )

        clear_button = gr.Button(
            "Clear"
        )

    # ========================================================
    # OUTPUTS
    # ========================================================

    status_output = gr.Textbox(
        label="Radiographic Finding Detection",
        lines=10,
        interactive=False,
    )

    scores_output = gr.Textbox(
        label="Research Details - Frozen ResNet50 Scores",
        lines=12,
        interactive=False,
    )

    disease_output = gr.Textbox(
        label="Possible Disease Classification (Balanced Disease Model V3)",
        lines=8,
        interactive=False,
    )

    xrv_output = gr.Textbox(
        label="Expanded CXR Findings (Pretrained Multi-Dataset Model)",
        lines=12,
        interactive=False,
    )

    report_output = gr.Textbox(
        label="R4 Guided Transformer Impression",
        lines=12,
        interactive=False,
    )

    guidance_output = gr.Textbox(
        label="Clinical Guidance",
        lines=10,
        interactive=False,
    )

    treatment_output = gr.Textbox(
        label="General Medicine / Management Information",
        lines=16,
        interactive=False,
    )

    specialist_output = gr.Textbox(
        label="Recommended Professional Review",
        lines=10,
        interactive=False,
    )

    # ========================================================
    # ANALYZE BUTTON
    # ========================================================

    analyze_button.click(
        fn=analyze_xray,
        inputs=[
            image_input
        ],
        outputs=[
            status_output,
            scores_output,
            disease_output,
            xrv_output,
            report_output,
            guidance_output,
            treatment_output,
            specialist_output
        ]
    )

    # ========================================================
    # CLEAR BUTTON
    # ========================================================

    clear_button.click(
        fn=lambda: (
            None,
            "",
            "",
            "",
            "",
            "",
            "",
            "",
            ""
        ),
        inputs=[],
        outputs=[
            image_input,
            status_output,
            scores_output,
            disease_output,
            xrv_output,
            report_output,
            guidance_output,
            treatment_output,
            specialist_output
        ]
    )

    # ========================================================
    # DISCLAIMER
    # ========================================================

    gr.Markdown(
        """
---

## Important Research / Safety Information

The frozen aligned ResNet50 evaluates eight selected findings:

**Atelectasis | Cardiomegaly | Emphysema | Opacity |
Pneumothorax | Pleural Effusion | Nodule | Scarring**

The final application uses frozen class-specific
thresholds selected on the aligned validation split by
maximum validation F1. These thresholds were fixed before
final test evaluation.

This operating point reduces false-positive predictions but
can miss true abnormalities.

Pneumothorax and nodule had insufficient validation support
for threshold selection and therefore use abstention in the
final guidance pipeline.

Displayed percentages are machine-learning model scores,
not confirmed probabilities of disease.

The structured summary is classifier-guided and is not a
radiologist's report.

Treatment information is general educational information
only and is not a prescription.

All chest X-rays and AI-generated outputs require review by
qualified healthcare professionals.
"""
    )


# ============================================================
# START APPLICATION
# ============================================================

if __name__ == "__main__":

    print()
    print("=" * 70)
    print("FINAL CHEST X-RAY AI RESEARCH SYSTEM")
    print("=" * 70)

    print(
        "Model:",
        MODEL_PATH
    )

    print(
        "Frozen classifier found:",
        MODEL_PATH.exists()
    )

    print(
        "Uncertainty margin:",
        f"{UNCERTAINTY_MARGIN * 100:.0f}%"
    )

    print(
        "Low-support classes:",
        LOW_SUPPORT_CLASSES
    )

    print()
    print(
        "Application thresholds:"
    )

    for name, threshold in (
        CLASS_THRESHOLDS.items()
    ):

        print(
            f"  {name:20s}: "
            f"{threshold * 100:.1f}%"
        )

    print("=" * 70)
    print()

    demo.launch(
        server_name="127.0.0.1",
        server_port=7860,
        inbrowser=True,
        show_error=True
    )











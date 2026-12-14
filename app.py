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
        "MODEL-DETECTED FINDING(S)",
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
                "crossed the conservative V3 application "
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
        "No selected finding crossed the conservative "
        "V3 application threshold.\n\n"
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

    if not image_path:

        return (
            "Please upload or paste a chest X-ray.",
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
            ""
        )

    if not results:

        return (
            "CLASSIFIER ERROR",
            "No model predictions were returned.",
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
            create_guidance(results),
            create_treatment(results),
            create_specialist(results)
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
        report_text,
        create_guidance(results),
        create_treatment(results),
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
# Chest X-Ray AI Research System ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬ÃƒÂ¢Ã¢â€šÂ¬Ã‚Â Final Frozen Configuration

Upload, drag-and-drop, or paste a chest X-ray and click
**Analyze Chest X-Ray**.

### Outputs

- Frozen aligned ResNet50 finding classifier
- Eight model scores
- Possible Finding / Model Not Confident /
  No Selected Finding Detected
- Classifier-guided structured radiology summary
- General guidance
- Educational symptom-relief information
- Recommended medical specialist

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
        label="Disease / Finding Detection",
        lines=10,
        interactive=False,
    )

    scores_output = gr.Textbox(
        label="Research Details - Frozen ResNet50 Scores",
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
            ""
        ),
        inputs=[],
        outputs=[
            image_input,
            status_output,
            scores_output,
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











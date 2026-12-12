from pathlib import Path

# ============================================================
# APP.PY CLEANUP
# ============================================================

p = Path("app.py")
s = p.read_text(encoding="utf-8-sig")

replacements = {
    "IMPORT FINAL V3 PREDICTOR":
        "IMPORT FROZEN FINAL PREDICTOR",

    "conservative V3 application threshold":
        "frozen validation-derived threshold",

    "conservative V3 application thresholds":
        "frozen validation-derived thresholds",

    "The V3 model can miss abnormalities at this high-specificity operating point.":
        "The frozen classifier can miss abnormalities at its validation-derived operating point.",

    "# Chest X-Ray AI Analysis System â€” V3":
        "# Chest X-Ray AI Research System — Final Frozen Configuration",

    "The V3 classifier evaluates eight selected findings:":
        "The frozen aligned ResNet50 evaluates eight selected findings:",

    """The final application uses conservative class-specific
thresholds derived from the **V3 validation split**, targeting
approximately **95% per-class specificity**.""":
        """The final application uses frozen class-specific
thresholds selected on the aligned validation split by
maximum validation F1. These thresholds were fixed before
final test evaluation.""",

    """Pneumothorax remains a low-support experimental class and is
not presented as a confident standalone positive finding.""":
        """Pneumothorax and nodule had insufficient validation support
for threshold selection and therefore use abstention in the
final guidance pipeline.""",

    '"V3 model found:"':
        '"Frozen classifier found:"'
}

for old, new in replacements.items():
    s = s.replace(old, new)

# Earlier disease-specific pneumothorax wording.
s = s.replace(
    '''"Pneumothorax remains a low-support experimental "
            "class in this prototype because relatively few "
            "positive examples were available. Professional "''',
    '''"Pneumothorax and nodule use abstention because "
            "validation support was insufficient for reliable "
            "threshold selection. Professional "'''
)

p.write_text(s, encoding="utf-8")


# ============================================================
# PREDICT_DISEASE.PY CLEANUP
# ============================================================

p = Path("src/predict_disease.py")
s = p.read_text(encoding="utf-8-sig")

s = s.replace(
    "FINAL V3 APPLICATION THRESHOLDS",
    "FINAL FROZEN APPLICATION THRESHOLDS"
)

s = s.replace(
    "# Derived from V3 VALIDATION data only.\n"
    "# Target: approximately 95% per-class specificity.\n"
    "#\n"
    "# These are conservative application thresholds.",
    "# Derived from aligned validation data only.\n"
    "# Selection method: maximum validation F1.\n"
    "# Frozen before final test evaluation."
)

s = s.replace(
    "# Pneumothorax remains unreliable because the dataset\n"
    "# contains very few positive examples.\n"
    "#\n"
    "# Keep its score visible, but do not present it as a\n"
    "# confident standalone positive finding.",
    "# Pneumothorax and nodule had insufficient validation\n"
    "# support for threshold selection. Their scores remain\n"
    "# visible, but the application abstains from presenting\n"
    "# them as confident standalone positive findings."
)

s = s.replace(
    "Must match V3 validation/test preprocessing.",
    "Must match frozen aligned ResNet50 preprocessing."
)

s = s.replace(
    "Possible Findings / V3 Model Probabilities",
    "Possible Findings / Frozen ResNet50 Scores"
)

s = s.replace(
    '''lines.append(
        "V3 application thresholds target approximately "
        "95% per-class specificity on the validation split."
    )''',
    '''lines.append(
        "Application thresholds were selected on the aligned "
        "validation split by maximum F1 and frozen before "
        "final test evaluation."
    )'''
)

s = s.replace(
    "CHEST X-RAY DISEASE CLASSIFIER V3",
    "FROZEN RESNET50 CHEST X-RAY CLASSIFIER"
)

s = s.replace(
    "Loading V3 classifier...",
    "Loading frozen ResNet50 classifier..."
)

s = s.replace(
    "# Pneumothorax is excluded from confident positives.",
    "# Abstention classes are excluded from confident positives."
)

s = s.replace(
    "# If low-support pneumothorax crosses threshold,\n"
    "        # keep it uncertain instead of positive.",
    "# If an abstention class crosses its display threshold,\n"
    "        # keep it uncertain instead of positive."
)

p.write_text(s, encoding="utf-8")

print("Stale V3/high-specificity wording cleaned.")

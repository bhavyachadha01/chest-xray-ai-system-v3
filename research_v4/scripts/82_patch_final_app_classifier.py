from pathlib import Path
import json
import re

p = Path("src/predict_disease.py")
s = p.read_text(encoding="utf-8-sig")

# ============================================================
# FINAL FROZEN MODEL PATH
# ============================================================

s = re.sub(
    r'MODEL_PATH = \(\s*PROJECT_ROOT\s*/ "models"\s*/ "best_classifier_v3\.pth"\s*\)',
    '''MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "research_v4"
    / "aligned_resnet50_weighted_bce_standard_seed42_ep5.pth"
)''',
    s,
    count=1
)

# ============================================================
# LOAD FROZEN THRESHOLDS DIRECTLY FROM FREEZE ARTIFACT
# ============================================================

threshold_path = Path(
    "research_v4/results/aligned_guidance_thresholds.json"
)

config = json.loads(
    threshold_path.read_text(encoding="utf-8-sig")
)

thresholds = config["thresholds"]

required = [
    "atelectasis",
    "cardiomegaly",
    "emphysema",
    "opacity",
    "pneumothorax",
    "pleural_effusion",
    "nodule",
    "scarring"
]

for disease in required:
    if disease not in thresholds:
        raise RuntimeError(
            f"Missing frozen threshold: {disease}"
        )

# Abstained classes need a numeric display threshold in the
# existing UI, but can NEVER become confident positives.
numeric_thresholds = {
    disease: (
        1.0
        if thresholds[disease] is None
        else float(thresholds[disease])
    )
    for disease in required
}

threshold_block = "CLASS_THRESHOLDS = {\n"

for disease in required:
    threshold_block += (
        f'    "{disease}": '
        f'{numeric_thresholds[disease]:.12f},\n'
    )

threshold_block += "}"

s = re.sub(
    r'CLASS_THRESHOLDS = \{.*?\n\}',
    threshold_block,
    s,
    count=1,
    flags=re.DOTALL
)

# ============================================================
# LOW-SUPPORT / ABSTENTION CLASSES
# ============================================================

s = re.sub(
    r'LOW_SUPPORT_CLASSES = \{.*?\n\}',
    '''LOW_SUPPORT_CLASSES = {
    "pneumothorax",
    "nodule"
}''',
    s,
    count=1,
    flags=re.DOTALL
)

# ============================================================
# RESNET50 ARCHITECTURE
# ============================================================

old_arch = '''    model = models.densenet121(
        weights=None
    )


    model.classifier = nn.Linear(
        model.classifier.in_features,
        num_classes
    )'''

new_arch = '''    architecture = str(
        checkpoint.get(
            "architecture",
            ""
        )
    ).lower()

    if architecture != "resnet50":
        raise ValueError(
            f"Expected frozen ResNet50 checkpoint, "
            f"got: {architecture}"
        )

    model = models.resnet50(
        weights=None
    )

    model.fc = nn.Linear(
        model.fc.in_features,
        num_classes
    )'''

if old_arch not in s:
    raise RuntimeError(
        "Old DenseNet architecture block not found."
    )

s = s.replace(
    old_arch,
    new_arch,
    1
)

# ============================================================
# SAFER CHECKPOINT LOADING
# ============================================================

s = s.replace(
    '''        weights_only=False''',
    '''        weights_only=True''',
    1
)

# Update major stale labels/comments.
s = s.replace(
    "LOAD V3 CLASSIFIER",
    "LOAD FROZEN FINAL RESNET50 CLASSIFIER"
)

s = s.replace(
    "V3 classifier checkpoint not found:",
    "Frozen final classifier checkpoint not found:"
)

s = s.replace(
    "# DenseNet121 architecture",
    "# Frozen ResNet50 architecture"
)

s = s.replace(
    "# Load V3 weights",
    "# Load frozen final weights"
)

p.write_text(
    s,
    encoding="utf-8"
)

print("Final classifier patch complete.")
print("Model:", numeric_thresholds)

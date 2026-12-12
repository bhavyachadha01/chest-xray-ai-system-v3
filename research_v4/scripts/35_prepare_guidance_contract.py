from pathlib import Path
import pandas as pd
import json

ROOT = Path("research_v4/caption/oof_guidance")
OUT = ROOT / "prepared"
OUT.mkdir(parents=True, exist_ok=True)

CLASSES = [
    "atelectasis",
    "cardiomegaly",
    "emphysema",
    "opacity",
    "pneumothorax",
    "pleural_effusion",
    "nodule",
    "scarring"
]

master = pd.read_csv(
    ROOT / "oof_fold_assignments.csv"
)

master["image_id"] = (
    master["image_id"].astype(str).str.strip()
)

master["report_file"] = (
    master["report_file"].astype(str).str.strip()
)

print("=" * 80)
print("TASK 21.5C-PREP — GUIDANCE OUTPUT CONTRACT")
print("=" * 80)

# ============================================================
# CREATE EMPTY OOF PREDICTION TEMPLATES
# ============================================================

all_templates = []

for fold in range(1, 6):

    holdout = master[
        master["oof_fold"].astype(int) == fold
    ].copy()

    template = holdout[
        [
            "image_id",
            "report_file",
            "oof_fold"
        ]
    ].copy()

    # Prediction columns only.
    # These will later be populated by the fold classifier.
    for disease in CLASSES:

        template[
            f"{disease}_score"
        ] = float("nan")

        template[
            f"{disease}_support"
        ] = 0

    template["checkpoint"] = ""
    template["prediction_source"] = (
        f"oof_fold_{fold}"
    )

    path = (
        OUT /
        f"fold_{fold}_prediction_template.csv"
    )

    template.to_csv(
        path,
        index=False
    )

    all_templates.append(template)

    print(
        f"Fold {fold}:",
        len(template),
        "prediction rows"
    )

# ============================================================
# MASTER TEMPLATE
# ============================================================

combined = pd.concat(
    all_templates,
    ignore_index=True
)

if len(combined) != len(master):
    raise ValueError(
        "Combined prediction template has incorrect size."
    )

if combined["image_id"].duplicated().any():
    raise ValueError(
        "Duplicate image IDs in combined prediction template."
    )

if set(combined["image_id"]) != set(master["image_id"]):
    raise ValueError(
        "Prediction template does not cover all training images."
    )

combined = combined.sort_values(
    ["oof_fold", "image_id"]
).reset_index(drop=True)

combined.to_csv(
    OUT / "oof_prediction_master_template.csv",
    index=False
)

# ============================================================
# CONTRACT
# ============================================================

contract = {
    "task": "OOF classifier guidance",

    "number_of_folds": 5,

    "expected_images": int(len(master)),

    "expected_studies": int(
        master["report_file"].nunique()
    ),

    "join_key": "image_id",

    "study_key": "report_file",

    "class_order": CLASSES,

    "score_columns": [
        f"{c}_score"
        for c in CLASSES
    ],

    "support_columns": [
        f"{c}_support"
        for c in CLASSES
    ],

    "required_prediction_range": [
        0.0,
        1.0
    ],

    "ground_truth_columns_allowed_as_guidance":
        False,

    "row_order_alignment_allowed":
        False,

    "required_alignment_method":
        "merge by image_id",

    "training_guidance_source":
        (
            "prediction from fold classifier "
            "that excluded the corresponding "
            "study during training"
        ),

    "validation_guidance_source":
        (
            "aligned classifier trained using "
            "permitted training studies only"
        ),

    "test_guidance_source":
        (
            "frozen aligned classifier trained "
            "without validation/test studies"
        ),

    "patient_level_independence_verified":
        False
}

with open(
    OUT / "guidance_output_contract.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        contract,
        f,
        indent=2
    )

# ============================================================
# VERIFY OLD GUIDED DATA IS NOT USED
# ============================================================

legacy = Path(
    "research_v4/caption/data"
)

legacy_files = [
    legacy / "guided_train_matched.csv",
    legacy / "guided_val_matched.csv",
    legacy / "guided_test_matched.csv"
]

legacy_status = []

for path in legacy_files:

    if path.exists():

        df = pd.read_csv(path)

        legacy_status.append({
            "file": str(path),
            "rows": len(df),
            "status":
                "LEGACY_DO_NOT_USE_FOR_NEW_GUIDED_EXPERIMENT"
        })

pd.DataFrame(
    legacy_status
).to_csv(
    OUT / "legacy_guided_data_status.csv",
    index=False
)

print("\nMASTER CONTRACT")
print("-" * 80)

print("Images:", len(combined))
print(
    "Studies:",
    master["report_file"].nunique()
)
print(
    "Duplicate image IDs:",
    combined["image_id"].duplicated().sum()
)

print("\nExpected future guidance shape:")
print(
    f"{len(combined)} x {len(CLASSES)} scores"
)

print("\nFILES CREATED:")

for path in sorted(
    OUT.glob("*")
):
    print(path)

print("\nTASK 21.5C-PREP COMPLETE")

print("\nIMPORTANT:")
print(
    "No classifier was trained."
)
print(
    "No predictions were fabricated."
)
print(
    "Score columns intentionally contain NaN until real OOF inference."
)
print(
    "Ground-truth class labels are NOT guidance inputs."
)
print(
    "Future prediction files must be merged using image_id."
)
print(
    "Legacy guided_*_matched.csv files must not be used "
    "for the new controlled experiment."
)

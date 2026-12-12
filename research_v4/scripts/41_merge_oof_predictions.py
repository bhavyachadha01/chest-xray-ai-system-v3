from pathlib import Path
import pandas as pd
import numpy as np
import json
import argparse

ROOT = Path("research_v4/caption/oof_guidance")
PRED_DIR = ROOT / "predictions"
OUT = ROOT / "final"

PRED_DIR.mkdir(parents=True, exist_ok=True)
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

SCORE_COLUMNS = [
    f"{c}_score"
    for c in CLASSES
]

SUPPORT_COLUMNS = [
    f"{c}_support"
    for c in CLASSES
]

parser = argparse.ArgumentParser()

parser.add_argument(
    "--validate",
    action="store_true",
    help="Validate and combine real OOF prediction files."
)

args = parser.parse_args()

print("=" * 80)
print("TASK 21.5D — OOF PREDICTION MERGER / VALIDATOR")
print("=" * 80)

master_path = (
    ROOT /
    "oof_fold_assignments.csv"
)

if not master_path.exists():
    raise FileNotFoundError(master_path)

master = pd.read_csv(master_path)

master["image_id"] = (
    master["image_id"]
    .astype(str)
    .str.strip()
)

master["report_file"] = (
    master["report_file"]
    .astype(str)
    .str.strip()
)

if master["image_id"].duplicated().any():
    raise ValueError(
        "Duplicate image IDs in OOF master assignment."
    )

print("Expected images:", len(master))
print(
    "Expected studies:",
    master["report_file"].nunique()
)

# ============================================================
# EXPECTED PREDICTION FILES
# ============================================================

expected_files = [
    PRED_DIR / f"fold_{fold}_predictions.csv"
    for fold in range(1, 6)
]

print("\nEXPECTED FUTURE FILES")

for path in expected_files:

    print(
        path,
        "FOUND" if path.exists() else "PENDING"
    )

# ============================================================
# PREPARATION MODE
# ============================================================

if not args.validate:

    instructions = {
        "expected_prediction_files": [
            str(p)
            for p in expected_files
        ],

        "required_columns": [
            "image_id",
            "report_file",
            "oof_fold"
        ] + SCORE_COLUMNS + SUPPORT_COLUMNS + [
            "checkpoint",
            "prediction_source"
        ],

        "score_range": [0.0, 1.0],

        "support_values": [0, 1],

        "expected_total_images":
            int(len(master)),

        "merge_key":
            "image_id",

        "row_order_matching_allowed":
            False,

        "duplicate_predictions_allowed":
            False,

        "missing_predictions_allowed":
            False,

        "ground_truth_labels_allowed_as_guidance":
            False
    }

    with open(
        OUT / "oof_merge_requirements.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            instructions,
            f,
            indent=2
        )

    print("\nPREPARATION MODE")
    print(
        "Real OOF predictions do not need to exist yet."
    )

    print(
        "Merge/validation requirements have been saved."
    )

    print(
        "\nRun later after all five fold prediction "
        "files exist:"
    )

    print(
        "python -u "
        "research_v4/scripts/"
        "41_merge_oof_predictions.py "
        "--validate"
    )

    print("\nTASK 21.5D PREPARATION COMPLETE")
    print("No model training was started.")

    raise SystemExit(0)

# ============================================================
# VALIDATION MODE
# ============================================================

missing_files = [
    path
    for path in expected_files
    if not path.exists()
]

if missing_files:

    print("\nBLOCKED")

    for path in missing_files:
        print("Missing:", path)

    raise SystemExit(
        "Cannot combine OOF predictions until all "
        "five fold prediction files exist."
    )

frames = []

for fold, path in enumerate(
    expected_files,
    start=1
):

    df = pd.read_csv(path)

    required = [
        "image_id",
        "report_file",
        "oof_fold"
    ] + SCORE_COLUMNS + SUPPORT_COLUMNS + [
        "checkpoint",
        "prediction_source"
    ]

    missing = [
        c for c in required
        if c not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Fold {fold}: missing columns {missing}"
        )

    df["image_id"] = (
        df["image_id"]
        .astype(str)
        .str.strip()
    )

    df["report_file"] = (
        df["report_file"]
        .astype(str)
        .str.strip()
    )

    if df["image_id"].duplicated().any():
        raise ValueError(
            f"Fold {fold}: duplicate predictions."
        )

    if not (
        df["oof_fold"].astype(int) == fold
    ).all():

        raise ValueError(
            f"Fold {fold}: incorrect fold identifiers."
        )

    expected = master[
        master["oof_fold"].astype(int) == fold
    ]

    if set(df["image_id"]) != set(
        expected["image_id"]
    ):

        raise ValueError(
            f"Fold {fold}: prediction population "
            "does not match held-out population."
        )

    # --------------------------------------------------------
    # Study identity check
    # --------------------------------------------------------

    check = expected[
        ["image_id", "report_file"]
    ].merge(
        df[
            ["image_id", "report_file"]
        ],
        on="image_id",
        suffixes=(
            "_expected",
            "_prediction"
        ),
        validate="one_to_one"
    )

    mismatch = (
        check["report_file_expected"]
        != check["report_file_prediction"]
    )

    if mismatch.any():
        raise ValueError(
            f"Fold {fold}: study mismatch."
        )

    # --------------------------------------------------------
    # Score validation
    # --------------------------------------------------------

    if df[SCORE_COLUMNS].isna().any().any():
        raise ValueError(
            f"Fold {fold}: missing classifier scores."
        )

    scores = df[
        SCORE_COLUMNS
    ].to_numpy(dtype=float)

    if not np.isfinite(scores).all():
        raise ValueError(
            f"Fold {fold}: non-finite scores."
        )

    if not (
        (scores >= 0.0)
        & (scores <= 1.0)
    ).all():

        raise ValueError(
            f"Fold {fold}: scores outside [0,1]."
        )

    # --------------------------------------------------------
    # Support-mask validation
    # --------------------------------------------------------

    support = df[
        SUPPORT_COLUMNS
    ].to_numpy()

    if not np.isin(
        support,
        [0, 1]
    ).all():

        raise ValueError(
            f"Fold {fold}: invalid support-mask values."
        )

    if (
        df["checkpoint"]
        .fillna("")
        .astype(str)
        .str.strip()
        .eq("")
        .any()
    ):

        raise ValueError(
            f"Fold {fold}: missing checkpoint provenance."
        )

    print(
        f"Fold {fold}: PASS | "
        f"{len(df)} predictions"
    )

    frames.append(df)

# ============================================================
# COMBINE
# ============================================================

combined = pd.concat(
    frames,
    ignore_index=True
)

if len(combined) != len(master):
    raise ValueError(
        "Combined OOF size mismatch."
    )

if combined["image_id"].duplicated().any():
    raise ValueError(
        "An image received predictions from "
        "more than one OOF model."
    )

if set(combined["image_id"]) != set(
    master["image_id"]
):

    raise ValueError(
        "Combined OOF coverage is incomplete."
    )

combined = master[
    [
        "image_id",
        "report_file",
        "oof_fold"
    ]
].merge(
    combined,
    on=[
        "image_id",
        "report_file",
        "oof_fold"
    ],
    how="left",
    validate="one_to_one"
)

# ============================================================
# FINAL SAFETY CHECK
# ============================================================

if combined[
    SCORE_COLUMNS
].isna().any().any():

    raise ValueError(
        "Missing scores after final merge."
    )

# Do not allow raw ground-truth disease columns
# in the final guidance artifact.

for disease in CLASSES:

    if disease in combined.columns:

        raise ValueError(
            f"Ground-truth disease column leaked "
            f"into guidance artifact: {disease}"
        )

final_path = (
    OUT /
    "oof_classifier_guidance.csv"
)

combined.to_csv(
    final_path,
    index=False
)

summary = {
    "images":
        int(len(combined)),

    "studies":
        int(
            combined["report_file"].nunique()
        ),

    "folds":
        5,

    "guidance_dimensions":
        8,

    "complete_coverage":
        True,

    "duplicate_predictions":
        False,

    "score_range_valid":
        True,

    "ground_truth_labels_in_guidance":
        False,

    "alignment_key":
        "image_id"
}

with open(
    OUT / "oof_guidance_summary.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        summary,
        f,
        indent=2
    )

print("\n" + "=" * 80)
print("FINAL OOF GUIDANCE")
print("=" * 80)

print("Images:", len(combined))
print(
    "Studies:",
    combined["report_file"].nunique()
)
print("Guidance dimensions:", 8)
print("Duplicate predictions: 0")
print("Missing predictions: 0")

print("\nSaved:")
print(final_path)

print("\nTASK 21.5D COMPLETE")

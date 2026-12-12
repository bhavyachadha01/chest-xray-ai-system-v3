from pathlib import Path
import pandas as pd
import numpy as np
import json

ROOT = Path("research_v4/caption/oof_guidance")
OUTPUT = ROOT / "audit"
OUTPUT.mkdir(parents=True, exist_ok=True)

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

N_FOLDS = 5

print("=" * 80)
print("TASK 21.5B — OOF PROTOCOL AUDIT")
print("=" * 80)

master_path = ROOT / "oof_fold_assignments.csv"

if not master_path.exists():
    raise FileNotFoundError(master_path)

master = pd.read_csv(master_path)

master["image_id"] = (
    master["image_id"].astype(str).str.strip()
)

master["report_file"] = (
    master["report_file"].astype(str).str.strip()
)

# ============================================================
# MASTER CHECKS
# ============================================================

if master["image_id"].duplicated().any():
    raise ValueError(
        "Duplicate image IDs in master OOF assignment."
    )

if len(master) != 3257:
    raise ValueError(
        f"Expected 3257 images, found {len(master)}."
    )

if master["report_file"].nunique() != 1678:
    raise ValueError(
        "Unexpected number of studies."
    )

expected_folds = set(range(1, N_FOLDS + 1))

actual_folds = set(
    master["oof_fold"].astype(int).unique()
)

if actual_folds != expected_folds:
    raise ValueError(
        f"Unexpected fold assignments: {actual_folds}"
    )

# Every study must belong to one holdout fold only
study_fold_count = (
    master.groupby("report_file")["oof_fold"]
    .nunique()
)

if (study_fold_count != 1).any():
    raise ValueError(
        "At least one study occurs in multiple holdout folds."
    )

print("Master images:", len(master))
print(
    "Master studies:",
    master["report_file"].nunique()
)
print(
    "Each study assigned to one holdout fold: YES"
)

# ============================================================
# AUDIT EACH FOLD
# ============================================================

audit_rows = []
weight_rows = []

all_holdout_ids = []

for fold in range(1, N_FOLDS + 1):

    train_path = ROOT / f"fold_{fold}_train.csv"
    holdout_path = ROOT / f"fold_{fold}_holdout.csv"

    if not train_path.exists():
        raise FileNotFoundError(train_path)

    if not holdout_path.exists():
        raise FileNotFoundError(holdout_path)

    train = pd.read_csv(train_path)
    holdout = pd.read_csv(holdout_path)

    for df in [train, holdout]:

        df["image_id"] = (
            df["image_id"].astype(str).str.strip()
        )

        df["report_file"] = (
            df["report_file"].astype(str).str.strip()
        )

    if train["image_id"].duplicated().any():
        raise ValueError(
            f"Fold {fold}: duplicate training image."
        )

    if holdout["image_id"].duplicated().any():
        raise ValueError(
            f"Fold {fold}: duplicate holdout image."
        )

    image_overlap = (
        set(train["image_id"])
        & set(holdout["image_id"])
    )

    study_overlap = (
        set(train["report_file"])
        & set(holdout["report_file"])
    )

    if image_overlap:
        raise ValueError(
            f"Fold {fold}: image leakage."
        )

    if study_overlap:
        raise ValueError(
            f"Fold {fold}: study leakage."
        )

    expected_holdout = set(
        master.loc[
            master["oof_fold"].astype(int) == fold,
            "image_id"
        ]
    )

    actual_holdout = set(
        holdout["image_id"]
    )

    if expected_holdout != actual_holdout:
        raise ValueError(
            f"Fold {fold}: holdout does not match master assignment."
        )

    all_holdout_ids.extend(
        holdout["image_id"].tolist()
    )

    print("\nFOLD", fold)
    print("Train images:", len(train))
    print(
        "Train studies:",
        train["report_file"].nunique()
    )
    print(
        "Holdout images:",
        len(holdout)
    )
    print(
        "Holdout studies:",
        holdout["report_file"].nunique()
    )
    print(
        "Image overlap:",
        len(image_overlap)
    )
    print(
        "Study overlap:",
        len(study_overlap)
    )

    audit_rows.append({
        "fold": fold,
        "train_images": len(train),
        "train_studies":
            train["report_file"].nunique(),
        "holdout_images": len(holdout),
        "holdout_studies":
            holdout["report_file"].nunique(),
        "image_overlap":
            len(image_overlap),
        "study_overlap":
            len(study_overlap)
    })

    # ========================================================
    # TRAINING-ONLY CLASS WEIGHTS
    # ========================================================

    for disease in CLASSES:

        positives = int(
            train[disease].sum()
        )

        negatives = (
            len(train) - positives
        )

        if positives == 0:

            pos_weight = 30.0

        else:

            pos_weight = min(
                negatives / positives,
                30.0
            )

        holdout_positives = int(
            holdout[disease].sum()
        )

        weight_rows.append({
            "fold": fold,
            "finding": disease,
            "train_positive": positives,
            "train_negative": negatives,
            "pos_weight": pos_weight,
            "holdout_positive":
                holdout_positives
        })

# ============================================================
# GLOBAL OOF COVERAGE
# ============================================================

if len(all_holdout_ids) != len(master):
    raise ValueError(
        "Incorrect total number of holdout predictions."
    )

if len(set(all_holdout_ids)) != len(master):
    raise ValueError(
        "An image occurs in more than one holdout fold."
    )

if set(all_holdout_ids) != set(master["image_id"]):
    raise ValueError(
        "OOF holdout coverage does not match master dataset."
    )

print("\n" + "=" * 80)
print("GLOBAL OOF COVERAGE")
print("=" * 80)

print(
    "Total holdout assignments:",
    len(all_holdout_ids)
)

print(
    "Unique holdout images:",
    len(set(all_holdout_ids))
)

print(
    "Expected images:",
    len(master)
)

print("Complete OOF coverage: YES")

# ============================================================
# SAVE AUDIT
# ============================================================

audit_df = pd.DataFrame(
    audit_rows
)

weights_df = pd.DataFrame(
    weight_rows
)

audit_df.to_csv(
    OUTPUT / "oof_protocol_audit.csv",
    index=False
)

weights_df.to_csv(
    OUTPUT / "oof_fold_class_weights.csv",
    index=False
)

protocol = {
    "status": "frozen_pretraining_protocol",
    "n_folds": N_FOLDS,
    "grouping_variable": "report_file",
    "total_images": int(len(master)),
    "total_studies": int(
        master["report_file"].nunique()
    ),
    "complete_oof_coverage": True,
    "image_leakage_detected": False,
    "study_leakage_detected": False,
    "class_weight_source":
        "training portion of each fold only",
    "pos_weight_cap": 30.0,
    "ground_truth_used_as_guidance": False,
    "rare_class_note":
        (
            "Fold 3 contains zero held-out "
            "pneumothorax positives."
        ),
    "patient_level_independence_verified":
        False
}

with open(
    OUTPUT / "oof_protocol.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        protocol,
        f,
        indent=2
    )

print("\nOOF CLASS SUPPORT")
print("=" * 80)

print(
    weights_df.to_string(
        index=False
    )
)

print("\nFILES CREATED:")

for path in sorted(
    OUTPUT.glob("*")
):
    print(path)

print("\nTASK 21.5B COMPLETE")

print("\nPROTOCOL STATUS: FROZEN FOR FUTURE OOF TRAINING")
print(
    "No model training was performed."
)
print(
    "Fold-specific weights were calculated "
    "from fold training data only."
)
print(
    "Do not use holdout labels to tune individual fold models."
)
print(
    "Fold 3 has zero pneumothorax positives in its holdout set."
)
print(
    "Patient-level independence remains unverified."
)

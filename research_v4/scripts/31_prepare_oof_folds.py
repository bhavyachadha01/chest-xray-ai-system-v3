from pathlib import Path
import pandas as pd
import numpy as np
import json

from sklearn.model_selection import GroupKFold

# ============================================================
# TASK 21.5A
# PREPARE STUDY-GROUPED OUT-OF-FOLD PARTITIONS
# ============================================================

INPUT = Path(
    "research_v4/caption/aligned_classifier/aligned_classifier_train.csv"
)

OUTPUT = Path(
    "research_v4/caption/oof_guidance"
)

OUTPUT.mkdir(
    parents=True,
    exist_ok=True
)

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

# ============================================================
# LOAD DATA
# ============================================================

if not INPUT.exists():
    raise FileNotFoundError(
        f"Missing aligned training dataset: {INPUT}"
    )

df = pd.read_csv(INPUT)

required = [
    "image_id",
    "report_file"
] + CLASSES

missing = [
    column
    for column in required
    if column not in df.columns
]

if missing:
    raise ValueError(
        f"Missing required columns: {missing}"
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
        "Duplicate image IDs detected."
    )

if df["report_file"].isna().any():
    raise ValueError(
        "Missing study/report identifiers detected."
    )

if not np.isin(
    df[CLASSES].to_numpy(),
    [0, 1]
).all():
    raise ValueError(
        "Non-binary class labels detected."
    )

print("=" * 80)
print("TASK 21.5A — STUDY-GROUPED OOF PREPARATION")
print("=" * 80)

print("Training images:", len(df))
print(
    "Training studies:",
    df["report_file"].nunique()
)

# ============================================================
# GROUP KFOLD
# ============================================================

gkf = GroupKFold(
    n_splits=N_FOLDS
)

df["oof_fold"] = -1

fold_summary = []

X = np.zeros(
    (len(df), 1),
    dtype=np.float32
)

groups = df["report_file"].to_numpy()

for fold, (train_idx, holdout_idx) in enumerate(
    gkf.split(
        X,
        groups=groups
    )
):

    fold_number = fold + 1

    train_df = df.iloc[
        train_idx
    ].copy()

    holdout_df = df.iloc[
        holdout_idx
    ].copy()

    # --------------------------------------------------------
    # CRITICAL STUDY LEAKAGE CHECK
    # --------------------------------------------------------

    train_studies = set(
        train_df["report_file"]
    )

    holdout_studies = set(
        holdout_df["report_file"]
    )

    overlap = (
        train_studies
        & holdout_studies
    )

    if overlap:
        raise ValueError(
            f"Study leakage detected in fold {fold_number}"
        )

    # --------------------------------------------------------
    # IMAGE LEAKAGE CHECK
    # --------------------------------------------------------

    image_overlap = (
        set(train_df["image_id"])
        & set(holdout_df["image_id"])
    )

    if image_overlap:
        raise ValueError(
            f"Image leakage detected in fold {fold_number}"
        )

    df.loc[
        df.index[holdout_idx],
        "oof_fold"
    ] = fold_number

    # --------------------------------------------------------
    # CLASS COUNTS
    # --------------------------------------------------------

    train_counts = (
        train_df[CLASSES]
        .sum()
        .astype(int)
    )

    holdout_counts = (
        holdout_df[CLASSES]
        .sum()
        .astype(int)
    )

    print("\n" + "-" * 80)
    print("FOLD", fold_number)
    print("-" * 80)

    print(
        "Training images:",
        len(train_df)
    )

    print(
        "Training studies:",
        train_df["report_file"].nunique()
    )

    print(
        "Held-out images:",
        len(holdout_df)
    )

    print(
        "Held-out studies:",
        holdout_df["report_file"].nunique()
    )

    print(
        "Study overlap:",
        len(overlap)
    )

    print(
        "Image overlap:",
        len(image_overlap)
    )

    print("\nHeld-out positive counts:")

    for disease in CLASSES:

        count = int(
            holdout_counts[disease]
        )

        print(
            f"{disease:20s} {count}"
        )

        if count == 0:

            print(
                f"WARNING: fold {fold_number} "
                f"contains zero held-out positives "
                f"for {disease}"
            )

    # --------------------------------------------------------
    # SAVE FOLD FILES
    # --------------------------------------------------------

    train_df.to_csv(
        OUTPUT /
        f"fold_{fold_number}_train.csv",
        index=False
    )

    holdout_df.to_csv(
        OUTPUT /
        f"fold_{fold_number}_holdout.csv",
        index=False
    )

    row = {
        "fold": fold_number,
        "train_images": len(train_df),
        "train_studies":
            train_df["report_file"].nunique(),
        "holdout_images":
            len(holdout_df),
        "holdout_studies":
            holdout_df["report_file"].nunique(),
        "study_overlap":
            len(overlap),
        "image_overlap":
            len(image_overlap)
    }

    for disease in CLASSES:

        row[
            f"holdout_{disease}_positives"
        ] = int(
            holdout_counts[disease]
        )

    fold_summary.append(row)

# ============================================================
# FINAL OOF COVERAGE CHECK
# ============================================================

if (df["oof_fold"] < 1).any():
    raise ValueError(
        "Some training images were not assigned an OOF fold."
    )

if df["image_id"].duplicated().any():
    raise ValueError(
        "Duplicate image IDs after fold assignment."
    )

fold_counts = (
    df["oof_fold"]
    .value_counts()
    .sort_index()
)

print("\n" + "=" * 80)
print("FINAL OOF ASSIGNMENT")
print("=" * 80)

print(fold_counts.to_string())

print(
    "\nAssigned images:",
    int(fold_counts.sum())
)

print(
    "Expected images:",
    len(df)
)

if int(fold_counts.sum()) != len(df):
    raise ValueError(
        "OOF coverage is incomplete."
    )

# ============================================================
# CHECK EACH STUDY OCCURS IN EXACTLY ONE HOLDOUT FOLD
# ============================================================

study_fold_counts = (
    df.groupby("report_file")["oof_fold"]
    .nunique()
)

bad_studies = (
    study_fold_counts[
        study_fold_counts != 1
    ]
)

if len(bad_studies) > 0:
    raise ValueError(
        "At least one study occurs in multiple OOF folds."
    )

print(
    "Studies assigned to exactly one holdout fold:",
    len(study_fold_counts)
)

# ============================================================
# SAVE MASTER ASSIGNMENT
# ============================================================

df.to_csv(
    OUTPUT / "oof_fold_assignments.csv",
    index=False
)

summary_df = pd.DataFrame(
    fold_summary
)

summary_df.to_csv(
    OUTPUT / "oof_fold_summary.csv",
    index=False
)

config = {
    "task":
        "study_grouped_out_of_fold_guidance",

    "n_folds":
        N_FOLDS,

    "group_column":
        "report_file",

    "images":
        int(len(df)),

    "studies":
        int(
            df["report_file"].nunique()
        ),

    "class_order":
        CLASSES,

    "ground_truth_used_as_guidance":
        False,

    "purpose":
        (
            "Generate classifier predictions for "
            "caption-training images using classifiers "
            "that were not trained on the corresponding "
            "held-out studies."
        ),

    "patient_level_independence_verified":
        False
}

with open(
    OUTPUT / "oof_config.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        config,
        f,
        indent=2
    )

print("\nFILES CREATED:")

for path in sorted(
    OUTPUT.glob("*")
):
    print(path)

print("\nTASK 21.5A COMPLETE")

print("\nIMPORTANT:")
print(
    "No neural-network training was started."
)
print(
    "These files define the future OOF training/holdout partitions."
)
print(
    "Each held-out study must receive predictions only from "
    "its corresponding fold model."
)
print(
    "Ground-truth disease labels must not be used as "
    "Transformer guidance."
)
print(
    "Patient-level independence remains unverified."
)

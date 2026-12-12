from pathlib import Path
import pandas as pd
import numpy as np
import json

CAPTION = Path("research_v4/caption/data")
GUIDANCE = Path("research_v4/caption/oof_guidance/prepared")

OUT = Path("research_v4/caption/guided_v2")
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

SCORES = [f"{c}_score" for c in CLASSES]
SUPPORT = [f"{c}_support" for c in CLASSES]

print("=" * 80)
print("TASK 21.6A — GUIDED TRANSFORMER DATA SKELETON")
print("=" * 80)

# ============================================================
# LOAD CAPTION TRAINING DATA
# ============================================================

caption = pd.read_csv(
    CAPTION / "transformer_train.csv"
)

guidance = pd.read_csv(
    GUIDANCE / "oof_prediction_master_template.csv"
)

caption["image_id"] = (
    caption["image_id"].astype(str).str.strip()
)

guidance["image_id"] = (
    guidance["image_id"].astype(str).str.strip()
)

if caption["image_id"].duplicated().any():
    raise ValueError(
        "Duplicate caption-training image IDs."
    )

if guidance["image_id"].duplicated().any():
    raise ValueError(
        "Duplicate guidance image IDs."
    )

print("Caption training images:", len(caption))
print("Future OOF-guidance images:", len(guidance))

# ============================================================
# ALIGN STRICTLY BY IMAGE ID
# ============================================================

matched_ids = (
    set(caption["image_id"])
    & set(guidance["image_id"])
)

print("Matched images:", len(matched_ids))

guided = caption.merge(
    guidance,
    on="image_id",
    how="inner",
    suffixes=("", "_guidance"),
    validate="one_to_one"
)

if len(guided) != len(guidance):
    raise ValueError(
        "Not every OOF-guidance image matched caption data."
    )

print("Merged images:", len(guided))

# ============================================================
# STUDY CONSISTENCY
# ============================================================

if (
    "report_file" in guided.columns
    and "report_file_guidance" in guided.columns
):

    mismatch = (
        guided["report_file"].astype(str).str.strip()
        !=
        guided[
            "report_file_guidance"
        ].astype(str).str.strip()
    )

    print(
        "Study identifier mismatches:",
        int(mismatch.sum())
    )

    if mismatch.any():
        raise ValueError(
            "Study mismatch after image_id merge."
        )

# ============================================================
# CRITICAL GUIDANCE CHECK
# ============================================================

missing_scores = int(
    guided[SCORES]
    .isna()
    .sum()
    .sum()
)

total_scores = (
    len(guided) * len(SCORES)
)

print("\nGUIDANCE READINESS")
print("-" * 80)

print("Expected scores:", total_scores)
print("Missing scores:", missing_scores)

real_scores_available = (
    missing_scores == 0
)

print(
    "Real OOF scores available:",
    real_scores_available
)

# We EXPECT this to be False right now.
if real_scores_available:

    values = guided[SCORES].to_numpy()

    if not (
        (values >= 0)
        & (values <= 1)
    ).all():

        raise ValueError(
            "Classifier scores outside [0,1]."
        )

# ============================================================
# SAFETY CHECK:
# LABELS MUST NOT BE RENAMED AS GUIDANCE SCORES
# ============================================================

for disease in CLASSES:

    if disease in guided.columns:

        score = f"{disease}_score"

        if real_scores_available:

            identical = np.array_equal(
                guided[disease].to_numpy(),
                guided[score].to_numpy()
            )

            if identical:
                raise ValueError(
                    f"Possible ground-truth leakage: {disease}"
                )

print(
    "Ground-truth-to-guidance leakage check prepared: YES"
)

# ============================================================
# SAVE SKELETON ONLY
# ============================================================

skeleton_path = (
    OUT / "guided_train_skeleton.csv"
)

guided.to_csv(
    skeleton_path,
    index=False
)

status = {
    "task":
        "guided_transformer_training_alignment",

    "caption_train_images":
        int(len(caption)),

    "aligned_guidance_images":
        int(len(guided)),

    "guidance_dimension":
        8,

    "alignment_key":
        "image_id",

    "row_order_alignment_used":
        False,

    "real_oof_scores_available":
        bool(real_scores_available),

    "training_ready":
        bool(real_scores_available),

    "ground_truth_labels_permitted_as_guidance":
        False,

    "legacy_guided_files_permitted":
        False,

    "patient_level_independence_verified":
        False
}

with open(
    OUT / "guided_training_status.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        status,
        f,
        indent=2
    )

print("\n" + "=" * 80)
print("GUIDED DATA STATUS")
print("=" * 80)

print("Skeleton rows:", len(guided))
print(
    "Training ready:",
    status["training_ready"]
)

if not status["training_ready"]:

    print(
        "\nEXPECTED BLOCKER:"
    )

    print(
        "Real OOF classifier predictions "
        "have not been generated yet."
    )

    print(
        "Do NOT train the guided Transformer "
        "using this skeleton."
    )

print("\nCreated:")
print(skeleton_path)
print(
    OUT / "guided_training_status.json"
)

print("\nTASK 21.6A COMPLETE")
print("No neural-network training was started.")
print("No prediction scores were fabricated.")
print("No existing dataset was modified.")

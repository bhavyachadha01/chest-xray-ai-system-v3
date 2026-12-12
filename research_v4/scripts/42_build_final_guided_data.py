from pathlib import Path
import pandas as pd
import numpy as np
import json
import argparse

ROOT = Path("research_v4/caption")

CAPTION_DATA = ROOT / "data"
GUIDANCE_ROOT = ROOT / "oof_guidance"
GUIDANCE_FINAL = GUIDANCE_ROOT / "final"
OUT = ROOT / "guided_v2"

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
    "--build",
    action="store_true",
    help="Build final guided training data after real OOF predictions exist."
)

args = parser.parse_args()

print("=" * 80)
print("TASK 21.6C — FINAL GUIDED TRAINING DATA BUILDER")
print("=" * 80)

caption_path = (
    CAPTION_DATA /
    "transformer_train.csv"
)

token_path = (
    CAPTION_DATA /
    "transformer_train_tokens.npy"
)

guidance_path = (
    GUIDANCE_FINAL /
    "oof_classifier_guidance.csv"
)

if not caption_path.exists():
    raise FileNotFoundError(caption_path)

if not token_path.exists():
    raise FileNotFoundError(token_path)

caption = pd.read_csv(
    caption_path
)

caption["image_id"] = (
    caption["image_id"]
    .astype(str)
    .str.strip()
)

if caption["image_id"].duplicated().any():
    raise ValueError(
        "Duplicate image IDs in caption dataset."
    )

tokens = np.load(
    token_path,
    mmap_mode="r"
)

if len(tokens) != len(caption):
    raise ValueError(
        "Caption/token row count mismatch."
    )

print(
    "Full caption training population:",
    len(caption)
)

print(
    "Token array:",
    tokens.shape
)

# ============================================================
# PREPARATION MODE
# ============================================================

if not args.build:

    print("\nPREPARATION STATUS")
    print("-" * 80)

    print(
        "Real OOF guidance:",
        "FOUND"
        if guidance_path.exists()
        else "PENDING"
    )

    requirements = {
        "caption_source":
            str(caption_path),

        "token_source":
            str(token_path),

        "guidance_source":
            str(guidance_path),

        "alignment_key":
            "image_id",

        "row_order_alignment":
            False,

        "expected_guidance_images":
            3257,

        "guidance_dimensions":
            8,

        "ground_truth_labels_as_guidance":
            False,

        "legacy_guided_files_allowed":
            False,

        "build_command":
            (
                "python -u research_v4/scripts/"
                "42_build_final_guided_data.py --build"
            )
    }

    with open(
        OUT /
        "final_guided_builder_requirements.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            requirements,
            f,
            indent=2
        )

    print(
        "\nBuilder requirements saved."
    )

    print(
        "Do not use --build until genuine "
        "OOF predictions have passed Task 21.5D."
    )

    print(
        "\nTASK 21.6C PREPARATION COMPLETE"
    )

    print(
        "No training was started."
    )

    raise SystemExit(0)

# ============================================================
# BUILD MODE
# ============================================================

if not guidance_path.exists():

    raise FileNotFoundError(
        "Real OOF guidance does not exist. "
        "Complete Task 21.5D first."
    )

guidance = pd.read_csv(
    guidance_path
)

guidance["image_id"] = (
    guidance["image_id"]
    .astype(str)
    .str.strip()
)

if guidance["image_id"].duplicated().any():
    raise ValueError(
        "Duplicate guidance predictions."
    )

if len(guidance) != 3257:
    raise ValueError(
        f"Expected 3257 guidance rows, "
        f"found {len(guidance)}."
    )

required = (
    ["image_id"]
    + SCORE_COLUMNS
    + SUPPORT_COLUMNS
)

missing = [
    c for c in required
    if c not in guidance.columns
]

if missing:
    raise ValueError(
        f"Missing guidance columns: {missing}"
    )

# ============================================================
# VERIFY SCORES
# ============================================================

scores = guidance[
    SCORE_COLUMNS
].to_numpy(dtype=float)

if not np.isfinite(scores).all():
    raise ValueError(
        "Non-finite classifier scores."
    )

if not (
    (scores >= 0)
    & (scores <= 1)
).all():

    raise ValueError(
        "Classifier scores outside [0,1]."
    )

support = guidance[
    SUPPORT_COLUMNS
].to_numpy()

if not np.isin(
    support,
    [0, 1]
).all():

    raise ValueError(
        "Invalid support-mask values."
    )

# ============================================================
# MAP CAPTION ROW INDEX
# ============================================================

caption = caption.reset_index(
    drop=True
)

caption[
    "original_caption_row"
] = np.arange(
    len(caption)
)

# ============================================================
# MERGE BY IMAGE ID
# ============================================================

guided = caption.merge(
    guidance,
    on="image_id",
    how="inner",
    validate="one_to_one"
)

if len(guided) != 3257:

    raise ValueError(
        f"Expected 3257 matched images, "
        f"found {len(guided)}."
    )

# ============================================================
# EXTRACT MATCHING TOKEN ROWS
# ============================================================

indices = guided[
    "original_caption_row"
].to_numpy(dtype=int)

guided_tokens = np.asarray(
    tokens[indices]
)

if guided_tokens.shape != (
    3257,
    40
):

    raise ValueError(
        f"Unexpected guided token shape: "
        f"{guided_tokens.shape}"
    )

# ============================================================
# STUDY CONSISTENCY
# ============================================================

if (
    "report_file" in guided.columns
    and
    "report_file_y" in guided.columns
):

    raise ValueError(
        "Unexpected duplicate study columns."
    )

# ============================================================
# SAVE
# ============================================================

csv_path = (
    OUT /
    "guided_transformer_train.csv"
)

token_output = (
    OUT /
    "guided_transformer_train_tokens.npy"
)

guided.to_csv(
    csv_path,
    index=False
)

np.save(
    token_output,
    guided_tokens
)

status = {
    "training_images":
        int(len(guided)),

    "token_shape":
        list(guided_tokens.shape),

    "guidance_dimensions":
        8,

    "alignment_key":
        "image_id",

    "real_oof_guidance":
        True,

    "ground_truth_labels_used_as_guidance":
        False,

    "training_ready":
        True,

    "patient_level_independence_verified":
        False
}

with open(
    OUT /
    "final_guided_training_status.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        status,
        f,
        indent=2
    )

print("\n" + "=" * 80)
print("FINAL GUIDED TRAINING DATA")
print("=" * 80)

print(
    "Images:",
    len(guided)
)

print(
    "Tokens:",
    guided_tokens.shape
)

print(
    "Guidance scores:",
    scores.shape
)

print("\nSaved:")
print(csv_path)
print(token_output)

print(
    "\nTASK 21.6C COMPLETE"
)

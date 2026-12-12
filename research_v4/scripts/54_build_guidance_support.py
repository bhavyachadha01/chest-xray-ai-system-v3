from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

OOF = ROOT / "research_v4/caption/oof_guidance"
INPUT = OOF / "final/oof_classifier_guidance.csv"
OUTPUT = OOF / "final/oof_classifier_guidance_supported.csv"

CONFIG = (
    ROOT /
    "research_v4/results/aligned_guidance_thresholds.json"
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

parser = argparse.ArgumentParser()

parser.add_argument(
    "--apply",
    action="store_true"
)

args = parser.parse_args()

print("=" * 80)
print("OOF GUIDANCE SUPPORT-MASK BUILDER")
print("=" * 80)

print(
    "OOF probabilities:",
    "FOUND" if INPUT.exists() else "PENDING"
)

print(
    "Validated threshold config:",
    "FOUND" if CONFIG.exists() else "PENDING"
)

if not args.apply:

    print("\nPREPARATION MODE")
    print(
        "No support masks will be created until "
        "real OOF probabilities and validation-derived "
        "thresholds exist."
    )

    print("\nRequired future input:")
    print(INPUT)
    print(CONFIG)

    print(
        "\nNo thresholds were invented."
    )
    print(
        "No guidance values were modified."
    )
    print(
        "No training was started."
    )

    raise SystemExit(0)

if not INPUT.exists():

    raise FileNotFoundError(
        "Real OOF guidance is missing."
    )

if not CONFIG.exists():

    raise FileNotFoundError(
        "Validation-derived threshold configuration is missing."
    )

with open(
    CONFIG,
    encoding="utf-8"
) as f:

    config = json.load(f)

thresholds = config.get(
    "thresholds"
)

if not isinstance(
    thresholds,
    dict
):

    raise ValueError(
        "Threshold configuration must contain "
        "a 'thresholds' dictionary."
    )

df = pd.read_csv(
    INPUT
)

for disease in CLASSES:

    score_column = (
        f"{disease}_score"
    )

    support_column = (
        f"{disease}_support"
    )

    if score_column not in df.columns:

        raise ValueError(
            f"Missing {score_column}"
        )

    if disease not in thresholds:

        raise ValueError(
            f"Missing threshold for {disease}"
        )

    threshold = thresholds[
        disease
    ]

    if threshold is None:

        # Unsupported class:
        # never create positive support.
        df[
            support_column
        ] = 0

        continue

    threshold = float(
        threshold
    )

    if not (
        0 <= threshold <= 1
    ):

        raise ValueError(
            f"Invalid threshold for {disease}"
        )

    scores = df[
        score_column
    ].to_numpy(
        dtype=float
    )

    if not np.isfinite(
        scores
    ).all():

        raise ValueError(
            f"Invalid scores for {disease}"
        )

    df[
        support_column
    ] = (
        scores >= threshold
    ).astype(int)

df.to_csv(
    OUTPUT,
    index=False
)

print("\nSUPPORT MASKS CREATED")
print("Images:", len(df))
print("Output:", OUTPUT)

print(
    "\nThresholds came from the supplied "
    "validation configuration."
)

print(
    "Ground-truth labels were not used "
    "to create support masks."
)

print("\nSUPPORT-MASK BUILD COMPLETE")

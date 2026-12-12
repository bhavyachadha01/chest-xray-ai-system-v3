from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path("research_v4/results")

print("=" * 80)
print("PAIRED CLASSIFIER COMPARISON READINESS")
print("=" * 80)

evaluation_dir = ROOT / "evaluation"

if not evaluation_dir.exists():
    print("Evaluation directory missing.")
    raise SystemExit(0)

files = sorted(
    evaluation_dir.glob("*")
)

print("\nAVAILABLE EVALUATION FILES")
print("-" * 80)

for path in files:
    print(path.name)

# ------------------------------------------------------------
# Current experiment status
# ------------------------------------------------------------

experiments = [
    "densenet121_focal_standard_seed42_ep5",
    "densenet121_weighted_bce_standard_seed42_ep5",
    "densenet121_asymmetric_standard_seed42_ep5",
    "densenet121_bce_standard_seed42_ep5",
    "densenet121_bce_balanced_seed42_ep5",
    "resnet50_weighted_bce_standard_seed42_ep5",
    "efficientnet_b0_weighted_bce_standard_seed42_ep5"
]

rows = []

for experiment in experiments:

    matching = [
        p.name
        for p in files
        if experiment in p.name
    ]

    rows.append({
        "experiment": experiment,
        "evaluation_files": len(matching),
        "ready_for_comparison":
            len(matching) > 0
    })

status = pd.DataFrame(rows)

status.to_csv(
    ROOT /
    "classifier_statistical_comparison_readiness.csv",
    index=False
)

print("\nEXPERIMENT READINESS")
print("-" * 80)

print(
    status.to_string(
        index=False
    )
)

ready = status[
    status["ready_for_comparison"]
]

print("\nModels currently evaluated:", len(ready))

if len(ready) < 2:

    print(
        "\nEXPECTED BLOCKER:"
    )

    print(
        "At least two matched classifier evaluations "
        "are required before paired statistical comparison."
    )

else:

    print(
        "\nMultiple evaluated models are available."
    )

    print(
        "Next stage can perform paired bootstrap "
        "comparison using matched images/studies."
    )

print("\nIMPORTANT")
print(
    "Do not compare models evaluated on different populations."
)
print(
    "Do not use test data for model selection."
)
print(
    "Study-grouped resampling should be used where identifiers permit."
)

print("\nSTATISTICAL COMPARISON PREPARATION COMPLETE")
print("No training was started.")

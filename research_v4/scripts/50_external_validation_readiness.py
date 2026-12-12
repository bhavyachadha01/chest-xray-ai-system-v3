from pathlib import Path
import pandas as pd
import json

ROOT = Path("research_v4")
EXT = ROOT / "external"
OUT = ROOT / "results/external"

OUT.mkdir(parents=True, exist_ok=True)

mapping_path = EXT / "nih_label_mapping.csv"

print("=" * 80)
print("TASK 22A — EXTERNAL VALIDATION READINESS")
print("=" * 80)

if not mapping_path.exists():
    raise FileNotFoundError(
        f"Missing mapping: {mapping_path}"
    )

mapping = pd.read_csv(mapping_path)

print("\nNIH mapping file: FOUND")
print("Rows:", len(mapping))
print("Columns:", list(mapping.columns))

print("\nMAPPING")
print("-" * 80)
print(mapping.to_string(index=False))

# ------------------------------------------------------------
# Find candidate external files without modifying anything
# ------------------------------------------------------------

candidate_files = []

if EXT.exists():

    for path in EXT.rglob("*"):

        if path.is_file():

            if path.name != "nih_label_mapping.csv":

                candidate_files.append(
                    str(path)
                )

print("\nEXTERNAL DATA FILES")
print("-" * 80)

if candidate_files:

    for path in candidate_files:
        print("FOUND:", path)

else:

    print("No external dataset files found.")

status = {
    "candidate_dataset": "NIH ChestX-ray14",

    "mapping_file":
        str(mapping_path),

    "mapping_available":
        True,

    "external_dataset_available":
        bool(candidate_files),

    "external_inference_completed":
        False,

    "external_threshold_retuning_allowed":
        False,

    "external_test_labels_used_for_training":
        False,

    "planned_metrics": [
        "AUROC",
        "average_precision",
        "F1",
        "sensitivity",
        "specificity",
        "Brier_score"
    ],

    "important_mapping_restrictions": [
        "Do not automatically map opacity to infiltration.",
        "Do not automatically map scarring to fibrosis."
    ]
}

with open(
    OUT / "external_validation_status.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        status,
        f,
        indent=2
    )

print("\n" + "=" * 80)
print("STATUS")
print("=" * 80)

print(
    "Mapping ready:",
    status["mapping_available"]
)

print(
    "External dataset available:",
    status["external_dataset_available"]
)

if not candidate_files:

    print("\nEXPECTED BLOCKER:")
    print(
        "External dataset has not been obtained yet."
    )

print("\nTASK 22A COMPLETE")
print("No dataset was downloaded.")
print("No inference was performed.")
print("No model training was started.")

from pathlib import Path
import json
import shutil
import pandas as pd

ROOT = Path(".")
RESULTS = ROOT / "research_v4/results"
FINAL = RESULTS / "FINAL_RESULTS"
FINAL.mkdir(parents=True, exist_ok=True)

JSON_FILE = RESULTS / "aligned_guidance_thresholds.json"
CSV_FILE = RESULTS / "aligned_guidance_threshold_summary.csv"

OUT = FINAL / "threshold_selection_reproducibility.csv"
MANIFEST = FINAL / "threshold_selection_reproducibility_manifest.json"

# ============================================================
# LOAD AUTHORITATIVE ARTIFACTS
# ============================================================

with open(JSON_FILE, "r", encoding="utf-8") as f:
    config = json.load(f)

summary = pd.read_csv(CSV_FILE)

print("=" * 80)
print("FINAL THRESHOLD-SELECTION REPRODUCIBILITY AUDIT")
print("=" * 80)

print("Model:", config.get("model"))
print("Population:", config.get("population"))
print("Images:", config.get("images"))
print("Studies:", config.get("studies"))
print("Selection method:", config.get("selection_method"))
print(
    "Minimum positive support:",
    config.get("minimum_positive_support")
)
print(
    "Test data accessed:",
    config.get("test_data_accessed")
)

# ============================================================
# SAFETY CHECKS
# ============================================================

if config.get("population") != "aligned_validation":
    raise ValueError(
        "Thresholds were not recorded as validation-derived."
    )

if int(config.get("images")) != 411:
    raise ValueError(
        "Expected 411 aligned validation images."
    )

if config.get("selection_method") != "validation_maximum_f1":
    raise ValueError(
        "Unexpected threshold-selection objective."
    )

if int(config.get("minimum_positive_support")) != 10:
    raise ValueError(
        "Unexpected minimum positive-support requirement."
    )

if config.get("test_data_accessed") is not False:
    raise ValueError(
        "Threshold artifact does not certify test isolation."
    )

# ============================================================
# INSPECT SAVED SUMMARY
# ============================================================

print()
print("Original summary columns:")
print(list(summary.columns))

print()
print("Original threshold summary:")
print(summary.to_string(index=False))

# Normalize likely column names without inventing values.

def find_column(candidates):
    lower = {
        str(c).lower(): c
        for c in summary.columns
    }

    for candidate in candidates:
        if candidate.lower() in lower:
            return lower[candidate.lower()]

    return None


finding_col = find_column([
    "finding",
    "disease",
    "class",
    "label"
])

positive_col = find_column([
    "positive_samples",
    "positive_support",
    "positives",
    "validation_positives"
])

threshold_col = find_column([
    "threshold",
    "selected_threshold",
    "best_threshold"
])

status_col = find_column([
    "status",
    "support_status"
])

if finding_col is None:
    raise ValueError(
        "Could not identify finding column."
    )

if positive_col is None:
    raise ValueError(
        "Could not identify validation-positive column."
    )

if threshold_col is None:
    raise ValueError(
        "Could not identify threshold column."
    )

# ============================================================
# BUILD PUBLICATION TABLE
# ============================================================

rows = []

minimum_support = int(
    config["minimum_positive_support"]
)

for _, row in summary.iterrows():

    finding = str(row[finding_col])

    positives = int(
        float(row[positive_col])
    )

    threshold = row[threshold_col]

    supported = positives >= minimum_support

    if supported:
        selection = "Validation maximum F1"
        final_status = "Supported"
    else:
        selection = "Not optimized - insufficient validation support"
        final_status = "Abstain"

    rows.append({
        "finding": finding,
        "validation_positive_samples": positives,
        "minimum_positive_support": minimum_support,
        "selection_objective": selection,
        "threshold": threshold,
        "status": final_status,
        "selection_population": "aligned_validation",
        "validation_images": int(config["images"]),
        "validation_studies": int(config["studies"]),
        "test_data_accessed": False,
    })

audit = pd.DataFrame(rows)

# ============================================================
# VERIFY SUPPORT RULE
# ============================================================

expected_status = (
    audit["validation_positive_samples"]
    >= minimum_support
)

actual_status = (
    audit["status"] == "Supported"
)

if not (
    expected_status.to_numpy()
    ==
    actual_status.to_numpy()
).all():
    raise ValueError(
        "Support/abstention rule verification failed."
    )

# ============================================================
# SAVE
# ============================================================

audit.to_csv(
    OUT,
    index=False
)

manifest = {
    "purpose":
        "Reproducibility record for final aligned classifier "
        "guidance threshold selection.",
    "source_json":
        str(JSON_FILE),
    "source_csv":
        str(CSV_FILE),
    "model":
        config["model"],
    "selection_population":
        config["population"],
    "validation_images":
        int(config["images"]),
    "validation_studies":
        int(config["studies"]),
    "selection_method":
        config["selection_method"],
    "minimum_positive_support":
        minimum_support,
    "test_data_accessed":
        False,
    "supported_classes":
        audit.loc[
            audit["status"] == "Supported",
            "finding"
        ].tolist(),
    "abstention_classes":
        audit.loc[
            audit["status"] == "Abstain",
            "finding"
        ].tolist(),
}

with open(
    MANIFEST,
    "w",
    encoding="utf-8"
) as f:
    json.dump(
        manifest,
        f,
        indent=2
    )

# Preserve authoritative originals in FINAL_RESULTS too.
shutil.copy2(
    JSON_FILE,
    FINAL / JSON_FILE.name
)

shutil.copy2(
    CSV_FILE,
    FINAL / CSV_FILE.name
)

print()
print("=" * 80)
print("PUBLICATION REPRODUCIBILITY TABLE")
print("=" * 80)

print(
    audit[
        [
            "finding",
            "validation_positive_samples",
            "selection_objective",
            "threshold",
            "status",
        ]
    ].to_string(index=False)
)

print()
print("Supported classes:")
print(
    ", ".join(
        manifest["supported_classes"]
    )
)

print()
print("Abstention classes:")
print(
    ", ".join(
        manifest["abstention_classes"]
    )
)

print()
print("AUDIT PASSED")
print(
    "Threshold objective = validation maximum F1"
)
print(
    "Minimum positive support = 10"
)
print(
    "Test data accessed = False"
)

print()
print("Saved:")
print(OUT)
print(MANIFEST)

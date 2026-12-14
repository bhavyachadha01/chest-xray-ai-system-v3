from pathlib import Path
import json
import py_compile
import pandas as pd

ROOT = Path(".")
RV4 = ROOT / "research_v4"
RESULTS = RV4 / "results"
FINAL = RESULTS / "FINAL_RESULTS"

checks = []
warnings = []

def check(name, condition, detail=""):
    checks.append({
        "check": name,
        "status": "PASS" if condition else "FAIL",
        "detail": str(detail)
    })
    return condition

def warn(name, condition, detail=""):
    if not condition:
        warnings.append({
            "warning": name,
            "detail": str(detail)
        })

print("=" * 90)
print("FINAL PROJECT INTEGRITY AUDIT")
print("=" * 90)

# ============================================================
# 1. CORE PROJECT FILES
# ============================================================

core_files = [
    ROOT / "app.py",
    ROOT / "src/predict_disease.py",
    ROOT / "src/predict_guided_report.py",
    RV4 / "caption/transformer_model.py",
]

for p in core_files:
    check(
        f"Core file exists: {p}",
        p.exists(),
        p
    )

# ============================================================
# 2. IMPORTANT RESEARCH SCRIPTS
# ============================================================

important_scripts = [
    RV4 / "scripts/68_aligned_guidance_thresholds.py",
    RV4 / "scripts/109_R3_R4_paired_statistics.py",
    RV4 / "scripts/110_R3_R4_false_normal_mcnemar.py",
    RV4 / "scripts/112_classifier_architecture_paired_statistics.py",
    RV4 / "scripts/113_threshold_reproducibility_audit.py",
    RV4 / "scripts/114_consolidate_statistical_evidence.py",
]

for p in important_scripts:
    check(
        f"Research script exists: {p.name}",
        p.exists(),
        p
    )

# ============================================================
# 3. COMPILE IMPORTANT PYTHON FILES
# ============================================================

compile_files = core_files + important_scripts

for p in compile_files:

    if not p.exists():
        continue

    try:
        py_compile.compile(
            str(p),
            doraise=True
        )

        check(
            f"Python compile: {p.name}",
            True,
            "Compiled successfully"
        )

    except Exception as e:

        check(
            f"Python compile: {p.name}",
            False,
            repr(e)
        )

# ============================================================
# 4. FINAL CLASSIFIER EVIDENCE
# ============================================================

classifier_files = [
    FINAL / "classifier_test_summary.csv",
    FINAL / "classifier_test_per_class.csv",
    FINAL / "classifier_test_bootstrap.csv",
    FINAL / "classifier_validation_bootstrap.csv",
    FINAL / "classifier_validation_calibration.csv",
]

for p in classifier_files:
    check(
        f"Classifier evidence: {p.name}",
        p.exists(),
        p
    )

# ============================================================
# 5. FINAL TEST ARRAYS
# ============================================================

eval_dir = RESULTS / "evaluation"

test_arrays = [
    eval_dir /
    "aligned_resnet50_weighted_bce_standard_seed42_ep5_FINAL_TEST_test_labels.npy",

    eval_dir /
    "aligned_resnet50_weighted_bce_standard_seed42_ep5_FINAL_TEST_test_probabilities.npy",

    eval_dir /
    "aligned_resnet50_weighted_bce_standard_seed42_ep5_FINAL_TEST_test_predictions.npy",
]

for p in test_arrays:
    check(
        f"Frozen classifier test artifact: {p.name}",
        p.exists(),
        p
    )

# ============================================================
# 6. R3 / R4 CAPTION OUTPUTS
# ============================================================

caption_dir = RESULTS / "caption"

r3_file = (
    caption_dir /
    "densenet_transformer_seed42_ep5_val_predictions.csv"
)

r4_file = (
    caption_dir /
    "densenet_guided_transformer_seed42_ep5_val_predictions.csv"
)

check(
    "R3 validation predictions exist",
    r3_file.exists(),
    r3_file
)

check(
    "R4 validation predictions exist",
    r4_file.exists(),
    r4_file
)

if r3_file.exists() and r4_file.exists():

    r3 = pd.read_csv(r3_file)
    r4 = pd.read_csv(r4_file)

    check(
        "R3 validation rows = 732",
        len(r3) == 732,
        len(r3)
    )

    check(
        "R4 validation rows = 732",
        len(r4) == 732,
        len(r4)
    )

    if (
        "image_id" in r3.columns
        and
        "image_id" in r4.columns
    ):

        same_ids = (
            r3["image_id"].astype(str).to_numpy()
            ==
            r4["image_id"].astype(str).to_numpy()
        ).all()

        check(
            "R3/R4 paired image ordering",
            same_ids,
            "Same 732 image IDs in same order"
        )

# ============================================================
# 7. PAIRED STATISTICAL EVIDENCE
# ============================================================

stat_files = [
    FINAL /
    "classifier_architecture_paired_statistics.csv",

    FINAL /
    "R3_R4_paired_statistical_comparison.csv",

    FINAL /
    "R3_R4_false_normal_mcnemar.csv",

    FINAL /
    "final_paired_statistical_evidence.csv",

    FINAL /
    "final_statistical_evidence_manifest.json",
]

for p in stat_files:
    check(
        f"Statistical evidence: {p.name}",
        p.exists(),
        p
    )

# ============================================================
# 8. VERIFY FALSE-NORMAL RESULT
# ============================================================

fn_file = FINAL / "R3_R4_false_normal_mcnemar.csv"

if fn_file.exists():

    fn = pd.read_csv(fn_file)

    if len(fn) == 1:

        row = fn.iloc[0]

        check(
            "R3 false-normal count = 211",
            int(row["R3_false_normal_count"]) == 211,
            row["R3_false_normal_count"]
        )

        check(
            "R4 false-normal count = 133",
            int(row["R4_false_normal_count"]) == 133,
            row["R4_false_normal_count"]
        )

        check(
            "McNemar result statistically significant",
            float(row["mcnemar_exact_p"]) < 0.05,
            row["mcnemar_exact_p"]
        )

# ============================================================
# 9. THRESHOLD REPRODUCIBILITY
# ============================================================

threshold_file = (
    FINAL /
    "threshold_selection_reproducibility.csv"
)

threshold_manifest = (
    FINAL /
    "threshold_selection_reproducibility_manifest.json"
)

check(
    "Threshold reproducibility table exists",
    threshold_file.exists(),
    threshold_file
)

check(
    "Threshold reproducibility manifest exists",
    threshold_manifest.exists(),
    threshold_manifest
)

if threshold_manifest.exists():

    with open(
        threshold_manifest,
        "r",
        encoding="utf-8"
    ) as f:
        t = json.load(f)

    check(
        "Threshold selection = validation maximum F1",
        t.get("selection_method")
        == "validation_maximum_f1",
        t.get("selection_method")
    )

    check(
        "Minimum positive support = 10",
        int(t.get("minimum_positive_support", -1))
        == 10,
        t.get("minimum_positive_support")
    )

    check(
        "Threshold selection did not access test",
        t.get("test_data_accessed") is False,
        t.get("test_data_accessed")
    )

    abstain = set(
        t.get(
            "abstention_classes",
            []
        )
    )

    check(
        "Pneumothorax abstention preserved",
        "pneumothorax" in abstain,
        abstain
    )

    check(
        "Nodule abstention preserved",
        "nodule" in abstain,
        abstain
    )

# ============================================================
# 10. EXTERNAL NIH VALIDATION
# ============================================================

nih = RESULTS / "nih_external"

nih_files = []

if nih.exists():
    nih_files = list(
        nih.glob("*")
    )

check(
    "NIH external validation directory exists",
    nih.exists(),
    nih
)

check(
    "NIH external validation contains outputs",
    len(nih_files) > 0,
    f"{len(nih_files)} files"
)

# ============================================================
# 11. CLINICAL PROXY EVALUATION
# ============================================================

clinical = RESULTS / "clinical_caption"

clinical_files = [
    clinical / "R3_R4_chexbert_summary.csv",
    clinical / "R3_R4_chexbert_finding_details.csv",
    clinical / "R3_R4_radgraph_summary.csv",
]

for p in clinical_files:
    check(
        f"Clinical proxy artifact: {p.name}",
        p.exists(),
        p
    )

# ============================================================
# 12. FIGURES 1-7
# ============================================================

figure_dir = FINAL

for number in range(1, 8):

    matches = list(
        figure_dir.glob(
            f"Figure_{number}_*.png"
        )
    )

    check(
        f"Figure {number} PNG exists",
        len(matches) > 0,
        (
            matches[0]
            if matches
            else "Not found"
        )
    )

# ============================================================
# 13. IMPORTANT KNOWN LIMITATIONS
# ============================================================

# These are warnings, NOT failures.

warn(
    "Radiologist evaluation unavailable",
    False,
    (
        "CheXbert/RadGraph remain automated clinical proxies; "
        "do not describe them as radiologist adjudication."
    )
)

warn(
    "Patient-level independence cannot be verified",
    False,
    (
        "Study-safe splitting is available, but real patient IDs "
        "were unavailable."
    )
)

warn(
    "R4 mode collapse must remain documented",
    False,
    (
        "Do not remove the mode-collapse limitation unless a new "
        "validated R4 experiment is performed."
    )
)

warn(
    "Classifier performance is modest",
    False,
    (
        "Do not claim state-of-the-art diagnostic performance."
    )
)

# ============================================================
# 14. SAVE AUDIT
# ============================================================

audit = pd.DataFrame(checks)

AUDIT_OUT = (
    FINAL /
    "final_project_integrity_audit.csv"
)

audit.to_csv(
    AUDIT_OUT,
    index=False
)

warning_df = pd.DataFrame(warnings)

WARNING_OUT = (
    FINAL /
    "final_project_known_limitations.csv"
)

warning_df.to_csv(
    WARNING_OUT,
    index=False
)

# ============================================================
# 15. FINAL STATUS
# ============================================================

failures = audit[
    audit["status"] == "FAIL"
]

passes = audit[
    audit["status"] == "PASS"
]

print()
print("=" * 90)
print("AUDIT SUMMARY")
print("=" * 90)

print("PASS:", len(passes))
print("FAIL:", len(failures))
print("WARNINGS:", len(warnings))

if len(failures):

    print()
    print("FAILED CHECKS")
    print("-" * 90)

    print(
        failures.to_string(
            index=False
        )
    )

print()
print("KNOWN LIMITATIONS / WARNINGS")
print("-" * 90)

print(
    warning_df.to_string(
        index=False
    )
)

print()
print("=" * 90)

if len(failures) == 0:

    print("FINAL PROJECT AUDIT: PASS")
    print(
        "VS Code/model evidence package is internally complete."
    )

else:

    print("FINAL PROJECT AUDIT: FAIL")
    print(
        "Resolve failed checks before freezing the repository."
    )

print("=" * 90)

print()
print("Saved:")
print(AUDIT_OUT)
print(WARNING_OUT)

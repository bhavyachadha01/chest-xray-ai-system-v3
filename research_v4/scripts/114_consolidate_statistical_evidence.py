from pathlib import Path
import json
import shutil
import pandas as pd

ROOT = Path(".")
RESULTS = ROOT / "research_v4/results"
STATS = RESULTS / "final_statistics"
FINAL = RESULTS / "FINAL_RESULTS"
FINAL.mkdir(parents=True, exist_ok=True)

# ============================================================
# INPUTS
# ============================================================

ARCH_FILE = (
    STATS /
    "classifier_architecture_paired_statistics.csv"
)

CAPTION_FILE = (
    STATS /
    "R3_R4_paired_statistical_comparison.csv"
)

CLINICAL_FILE = (
    STATS /
    "R3_R4_false_normal_mcnemar.csv"
)

THRESHOLD_FILE = (
    FINAL /
    "threshold_selection_reproducibility.csv"
)

THRESHOLD_MANIFEST = (
    FINAL /
    "threshold_selection_reproducibility_manifest.json"
)

required = [
    ARCH_FILE,
    CAPTION_FILE,
    CLINICAL_FILE,
    THRESHOLD_FILE,
    THRESHOLD_MANIFEST,
]

for p in required:
    if not p.exists():
        raise FileNotFoundError(
            f"Missing required evidence file: {p}"
        )

# ============================================================
# LOAD
# ============================================================

arch = pd.read_csv(ARCH_FILE)
caption = pd.read_csv(CAPTION_FILE)
clinical = pd.read_csv(CLINICAL_FILE)
thresholds = pd.read_csv(THRESHOLD_FILE)

with open(
    THRESHOLD_MANIFEST,
    "r",
    encoding="utf-8"
) as f:
    threshold_meta = json.load(f)

# ============================================================
# VALIDATION
# ============================================================

if len(arch) != 4:
    raise ValueError(
        f"Expected 4 architecture rows, found {len(arch)}"
    )

if len(caption) != 5:
    raise ValueError(
        f"Expected 5 R3/R4 lexical rows, found {len(caption)}"
    )

if len(clinical) != 1:
    raise ValueError(
        "Expected one false-normal McNemar summary row."
    )

if len(thresholds) != 8:
    raise ValueError(
        f"Expected 8 threshold rows, found {len(thresholds)}"
    )

# ============================================================
# CONSOLIDATED STATISTICAL TABLE
# ============================================================

rows = []

# Classifier architecture comparisons
for _, r in arch.iterrows():

    rows.append({
        "analysis_family":
            "Classifier architecture",
        "comparison":
            r["comparison"],
        "endpoint":
            r["metric"],
        "population":
            "Matched validation population",
        "sample_size":
            364,
        "estimate_A":
            r["A_value"],
        "estimate_B":
            r["B_value"],
        "difference":
            r["delta_A_minus_B"],
        "ci_low":
            r["bootstrap_ci_2.5"],
        "ci_high":
            r["bootstrap_ci_97.5"],
        "statistical_test":
            "Paired model-swap permutation",
        "p_value_raw":
            r["permutation_p_raw"],
        "p_value_adjusted":
            r["permutation_p_holm"],
        "multiplicity":
            "Holm",
        "significant_0.05":
            r["significant_after_holm_0.05"],
        "interpretation":
            (
                "Positive difference favors model A; "
                "negative difference favors model B."
            ),
    })

# R3/R4 lexical comparisons
for _, r in caption.iterrows():

    rows.append({
        "analysis_family":
            "Caption R3 vs R4 lexical",
        "comparison":
            "R4 Guided Transformer vs R3 Independent Transformer",
        "endpoint":
            r["metric"],
        "population":
            "Matched validation population; study-grouped bootstrap",
        "sample_size":
            int(r["paired_images"]),
        "estimate_A":
            r["R4_mean"],
        "estimate_B":
            r["R3_mean"],
        "difference":
            r["delta_R4_minus_R3"],
        "ci_low":
            r["bootstrap_ci_2.5"],
        "ci_high":
            r["bootstrap_ci_97.5"],
        "statistical_test":
            "Paired sign-flip permutation",
        "p_value_raw":
            r["permutation_p_raw"],
        "p_value_adjusted":
            r["permutation_p_holm"],
        "multiplicity":
            "Holm",
        "significant_0.05":
            r["permutation_significant_0.05"],
        "interpretation":
            (
                "Positive difference favors R4; "
                "negative difference favors R3."
            ),
    })

# Clinical false-normal proxy
c = clinical.iloc[0]

rows.append({
    "analysis_family":
        "Caption R3 vs R4 clinical proxy",
    "comparison":
        "R4 Guided Transformer vs R3 Independent Transformer",
    "endpoint":
        "CheXbert-derived false-normal proxy rate",
    "population":
        "Matched validation population",
    "sample_size":
        int(c["images"]),
    "estimate_A":
        c["R4_false_normal_rate"],
    "estimate_B":
        c["R3_false_normal_rate"],
    "difference":
        c["absolute_rate_change_R4_minus_R3"],
    "ci_low":
        None,
    "ci_high":
        None,
    "statistical_test":
        "Exact McNemar",
    "p_value_raw":
        c["mcnemar_exact_p"],
    "p_value_adjusted":
        None,
    "multiplicity":
        "Not applied - prespecified paired clinical-proxy endpoint",
    "significant_0.05":
        bool(c["mcnemar_exact_p"] < 0.05),
    "interpretation":
        (
            "Negative rate difference indicates fewer "
            "false-normal proxy outputs under R4. "
            "Automated CheXbert proxy; not radiologist adjudication."
        ),
})

consolidated = pd.DataFrame(rows)

# ============================================================
# THRESHOLD PROTOCOL SUMMARY
# ============================================================

threshold_protocol = pd.DataFrame([{
    "model":
        threshold_meta["model"],
    "population":
        threshold_meta["selection_population"],
    "validation_images":
        threshold_meta["validation_images"],
    "validation_studies":
        threshold_meta["validation_studies"],
    "selection_method":
        threshold_meta["selection_method"],
    "minimum_positive_support":
        threshold_meta["minimum_positive_support"],
    "supported_classes":
        ", ".join(
            threshold_meta["supported_classes"]
        ),
    "abstention_classes":
        ", ".join(
            threshold_meta["abstention_classes"]
        ),
    "test_data_accessed":
        threshold_meta["test_data_accessed"],
}])

# ============================================================
# SAVE FINAL PACKAGE
# ============================================================

CONSOLIDATED_OUT = (
    FINAL /
    "final_paired_statistical_evidence.csv"
)

PROTOCOL_OUT = (
    FINAL /
    "final_threshold_selection_protocol.csv"
)

consolidated.to_csv(
    CONSOLIDATED_OUT,
    index=False
)

threshold_protocol.to_csv(
    PROTOCOL_OUT,
    index=False
)

# Copy detailed evidence into FINAL_RESULTS.
detail_files = [
    ARCH_FILE,
    CAPTION_FILE,
    CLINICAL_FILE,
]

for source in detail_files:
    shutil.copy2(
        source,
        FINAL / source.name
    )

# ============================================================
# MANIFEST
# ============================================================

manifest = {
    "purpose":
        "Authoritative statistical evidence package for manuscript.",
    "classifier_architecture_comparisons": 4,
    "caption_lexical_comparisons": 5,
    "caption_clinical_proxy_comparisons": 1,
    "threshold_classes": 8,
    "methods": [
        "paired bootstrap confidence intervals",
        "paired model-swap permutation tests",
        "paired sign-flip permutation tests",
        "Holm multiple-comparison correction",
        "exact McNemar test",
        "validation-only maximum-F1 threshold selection",
    ],
    "important_interpretation": [
        (
            "ResNet50 versus DenseNet121 differences were "
            "not statistically significant."
        ),
        (
            "ResNet50 significantly outperformed EfficientNet-B0 "
            "for macro AUROC and macro average precision after "
            "Holm correction."
        ),
        (
            "R4 did not show statistically supported superiority "
            "over R3 on conventional lexical similarity metrics."
        ),
        (
            "R4 substantially reduced the automated CheXbert-derived "
            "false-normal proxy relative to R3."
        ),
        (
            "CheXbert results are automated proxy endpoints and "
            "must not be described as radiologist adjudication."
        ),
        (
            "Thresholds were selected exclusively on aligned "
            "validation data; test data were not accessed."
        ),
    ],
}

MANIFEST_OUT = (
    FINAL /
    "final_statistical_evidence_manifest.json"
)

with open(
    MANIFEST_OUT,
    "w",
    encoding="utf-8"
) as f:
    json.dump(
        manifest,
        f,
        indent=2
    )

# ============================================================
# DISPLAY
# ============================================================

print("=" * 90)
print("FINAL STATISTICAL EVIDENCE PACKAGE")
print("=" * 90)

print()
print("Consolidated statistical evidence:")
print(
    consolidated[
        [
            "analysis_family",
            "comparison",
            "endpoint",
            "difference",
            "ci_low",
            "ci_high",
            "p_value_adjusted",
            "significant_0.05",
        ]
    ].to_string(index=False)
)

print()
print("Threshold protocol:")
print(
    threshold_protocol.to_string(
        index=False
    )
)

print()
print("=" * 90)
print("PACKAGE COMPLETE")
print("=" * 90)

print()
print("Saved:")
print(CONSOLIDATED_OUT)
print(PROTOCOL_OUT)
print(MANIFEST_OUT)

print()
print(
    "Detailed statistical evidence files were also copied "
    "to FINAL_RESULTS."
)

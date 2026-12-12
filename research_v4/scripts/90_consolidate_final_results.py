from pathlib import Path
import json
import shutil
import pandas as pd

ROOT = Path(".")
OUT = ROOT / "research_v4/results/FINAL_RESULTS"
OUT.mkdir(parents=True, exist_ok=True)

print("=" * 80)
print("FINAL RESEARCH RESULTS CONSOLIDATION")
print("=" * 80)

# ============================================================
# COPY DEFINITIVE RESULT FILES
# ============================================================

files = {
    # Freeze
    "model_freeze.json":
        "research_v4/results/FINAL_MODEL_FREEZE.json",

    # Final classifier test
    "classifier_test_summary.csv":
        "research_v4/results/evaluation/"
        "aligned_resnet50_weighted_bce_standard_seed42_ep5_FINAL_TEST_test_summary.csv",

    "classifier_test_per_class.csv":
        "research_v4/results/evaluation/"
        "aligned_resnet50_weighted_bce_standard_seed42_ep5_FINAL_TEST_test_metrics.csv",

    "classifier_test_bootstrap.csv":
        "research_v4/results/final_statistics/"
        "final_classifier_test_bootstrap_summary.csv",

    # Validation uncertainty
    "classifier_validation_bootstrap.csv":
        "research_v4/results/final_statistics/"
        "aligned_resnet50_validation_bootstrap_summary.csv",

    # Calibration
    "classifier_validation_calibration.csv":
        "research_v4/results/final_calibration/"
        "aligned_resnet50_validation_calibration_summary.csv",

    # R1/R2/R3/R4
    "caption_R1_R2_R3_R4_validation.csv":
        "research_v4/results/caption_comparison/"
        "final_R1_R2_R3_R4_validation_comparison.csv",

    "caption_R3_vs_R4_ablation.csv":
        "research_v4/results/caption_comparison/"
        "R3_vs_R4_guidance_ablation.csv",

    # Frozen R4 test
    "R4_test_summary.csv":
        "research_v4/results/caption/"
        "densenet_guided_transformer_seed42_ep5_test_summary.csv",

    # Clinical validation
    "chexbert_R3_R4_summary.csv":
        "research_v4/results/clinical_caption/"
        "R3_R4_chexbert_summary.csv",

    "radgraph_R3_R4_summary.csv":
        "research_v4/results/clinical_caption/"
        "R3_R4_radgraph_summary.csv",

    # NIH external
    "NIH_external_per_class.csv":
        "research_v4/results/nih_external/"
        "nih_external_per_class_metrics.csv",

    "NIH_external_summary.csv":
        "research_v4/results/nih_external/"
        "nih_external_summary.csv",
}

missing = []

for new_name, source in files.items():

    source = ROOT / source

    if not source.exists():
        missing.append(str(source))
        print("MISSING:", source)
        continue

    shutil.copy2(
        source,
        OUT / new_name
    )

    print("COPIED:", new_name)

# ============================================================
# MASTER RESULTS TABLE
# ============================================================

records = []

# ------------------------------------------------------------
# INTERNAL VALIDATION CLASSIFIER
# ------------------------------------------------------------

validation_bootstrap = pd.read_csv(
    ROOT /
    "research_v4/results/final_statistics/"
    "aligned_resnet50_validation_bootstrap_summary.csv"
)

for _, row in validation_bootstrap.iterrows():

    records.append({
        "experiment":
            "Aligned ResNet50 Internal Validation",
        "metric": row["metric"],
        "value": row["point_estimate"],
        "ci_lower": row["ci_2.5"],
        "ci_upper": row["ci_97.5"],
        "population": "411 images / 216 studies",
        "notes": "Study-level bootstrap CI"
    })

# ------------------------------------------------------------
# FINAL INTERNAL TEST CLASSIFIER
# ------------------------------------------------------------

test_bootstrap = pd.read_csv(
    ROOT /
    "research_v4/results/final_statistics/"
    "final_classifier_test_bootstrap_summary.csv"
)

for _, row in test_bootstrap.iterrows():

    records.append({
        "experiment":
            "Frozen ResNet50 Internal Test",
        "metric": row["metric"],
        "value": row["point_estimate"],
        "ci_lower": row["ci_2.5"],
        "ci_upper": row["ci_97.5"],
        "population": "388 images / 203 studies",
        "notes":
            "Final frozen test; study-level bootstrap CI"
    })

# ------------------------------------------------------------
# CALIBRATION
# ------------------------------------------------------------

cal = pd.read_csv(
    ROOT /
    "research_v4/results/final_calibration/"
    "aligned_resnet50_validation_calibration_summary.csv"
).iloc[0]

for metric, column in [
    ("macro_Brier", "macro_brier"),
    ("macro_ECE", "macro_ECE"),
    ("macro_NLL", "macro_NLL")
]:

    records.append({
        "experiment":
            "Aligned ResNet50 Calibration Validation",
        "metric": metric,
        "value": cal[column],
        "ci_lower": None,
        "ci_upper": None,
        "population": "411 images / 216 studies",
        "notes":
            "Raw-score validation calibration diagnostic"
    })

# ------------------------------------------------------------
# R1-R4 VALIDATION
# ------------------------------------------------------------

caption = pd.read_csv(
    ROOT /
    "research_v4/results/caption_comparison/"
    "final_R1_R2_R3_R4_validation_comparison.csv"
)

for _, row in caption.iterrows():

    for metric in [
        "BLEU1",
        "BLEU2",
        "BLEU3",
        "BLEU4",
        "corpus_BLEU4",
        "ROUGE_L",
        "caption_diversity",
        "dominant_caption_fraction"
    ]:

        records.append({
            "experiment":
                f"Caption Validation — {row['model']}",
            "metric": metric,
            "value": row[metric],
            "ci_lower": None,
            "ci_upper": None,
            "population": "732 images / 382 studies",
            "notes":
                "Matched R1/R2/R3/R4 validation population"
        })

# ------------------------------------------------------------
# R4 FINAL TEST
# ------------------------------------------------------------

r4_test = pd.read_csv(
    ROOT /
    "research_v4/results/caption/"
    "densenet_guided_transformer_seed42_ep5_test_summary.csv"
).iloc[0]

for metric in [
    "mean_sentence_bleu1",
    "mean_sentence_bleu2",
    "mean_sentence_bleu3",
    "mean_sentence_bleu4",
    "corpus_bleu4",
    "mean_rouge_l",
    "caption_diversity",
    "dominant_caption_fraction",
    "potential_false_normal_rate"
]:

    records.append({
        "experiment":
            "Frozen R4 Guided Transformer Test",
        "metric": metric,
        "value": r4_test[metric],
        "ci_lower": None,
        "ci_upper": None,
        "population": "736 images / 382 studies",
        "notes":
            "Final frozen caption test evaluation"
    })

# ------------------------------------------------------------
# CHEXBERT
# ------------------------------------------------------------

chex = pd.read_csv(
    ROOT /
    "research_v4/results/clinical_caption/"
    "R3_R4_chexbert_summary.csv"
)

for _, row in chex.iterrows():

    for metric in [
        "positive_finding_recall",
        "omitted_positive_findings",
        "false_positive_findings",
        "false_normal_no_finding",
        "false_normal_rate_all_images"
    ]:

        records.append({
            "experiment":
                f"CheXbert — {row['model']}",
            "metric": metric,
            "value": row[metric],
            "ci_lower": None,
            "ci_upper": None,
            "population": "732 validation images",
            "notes":
                "Automated clinical-label proxy"
        })

# ------------------------------------------------------------
# RADGRAPH
# ------------------------------------------------------------

rad = pd.read_csv(
    ROOT /
    "research_v4/results/clinical_caption/"
    "R3_R4_radgraph_summary.csv"
)

for _, row in rad.iterrows():

    for metric in [
        "mean_generated_observations",
        "mean_generated_present_observations",
        "mean_generated_absent_observations",
        "mean_generated_anatomy_entities",
        "mean_generated_relations"
    ]:

        records.append({
            "experiment":
                f"RadGraph — {row['model']}",
            "metric": metric,
            "value": row[metric],
            "ci_lower": None,
            "ci_upper": None,
            "population": "732 validation images",
            "notes":
                "Automated entity/relation analysis"
        })

# ------------------------------------------------------------
# NIH EXTERNAL VALIDATION
# ------------------------------------------------------------

nih = pd.read_csv(
    ROOT /
    "research_v4/results/nih_external/"
    "nih_external_summary.csv"
)

for _, row in nih.iterrows():

    records.append({
        "experiment":
            "NIH ChestX-ray14 External Test",
        "metric": row["metric"],
        "value": row["point_estimate"],
        "ci_lower": row["ci_2.5"],
        "ci_upper": row["ci_97.5"],
        "population":
            "25,596 images / 2,797 patients",
        "notes":
            "Six direct label mappings; patient-level bootstrap"
    })

master = pd.DataFrame(records)

master.to_csv(
    OUT / "MASTER_FINAL_RESULTS.csv",
    index=False
)

# ============================================================
# KEY RESULTS SUMMARY
# ============================================================

key = pd.DataFrame([
    {
        "result":
            "Internal validation macro AUROC",
        "value": 0.703021,
        "ci": "0.649323–0.779578"
    },
    {
        "result":
            "Internal validation macro AP",
        "value": 0.265706,
        "ci": "0.219267–0.373553"
    },
    {
        "result":
            "Frozen internal test macro AUROC",
        "value": 0.708146,
        "ci": "0.654684–0.765882"
    },
    {
        "result":
            "Frozen internal test macro AP",
        "value": 0.255281,
        "ci": "0.218446–0.329666"
    },
    {
        "result":
            "NIH external macro AUROC",
        "value": 0.616835,
        "ci": "0.605907–0.627858"
    },
    {
        "result":
            "NIH external macro AP",
        "value": 0.139527,
        "ci": "0.132710–0.147715"
    },
    {
        "result":
            "R4 validation corpus BLEU-4",
        "value": 0.061885,
        "ci": ""
    },
    {
        "result":
            "R4 validation ROUGE-L",
        "value": 0.360580,
        "ci": ""
    },
    {
        "result":
            "R4 test corpus BLEU-4",
        "value": 0.070578,
        "ci": ""
    },
    {
        "result":
            "R4 test ROUGE-L",
        "value": 0.386421,
        "ci": ""
    },
    {
        "result":
            "R4 CheXbert false-normal rate",
        "value": 0.181694,
        "ci": ""
    },
])

key.to_csv(
    OUT / "KEY_FINAL_RESULTS.csv",
    index=False
)

# ============================================================
# FINAL STATUS
# ============================================================

status = {
    "classifier_training": "complete",
    "caption_training": "complete",
    "R1_R2_R3_R4_validation": "complete",
    "chexbert": "complete",
    "radgraph": "complete",
    "final_model_freeze": "complete",
    "internal_test": "complete",
    "nih_external_validation": "complete",
    "gradio_integration": "complete",
    "end_to_end_test": "complete",

    "internal_patient_independence":
        "unverified_patient_ids_unavailable",

    "nih_external_population":
        "25596_images_2797_patients",

    "remaining_experimental_tasks":
        []
}

with open(
    OUT / "FINAL_PROJECT_STATUS.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        status,
        f,
        indent=2
    )

print("\n" + "=" * 80)
print("FINAL CONSOLIDATION COMPLETE")
print("=" * 80)

print("Master result rows:", len(master))
print("Output:", OUT)

if missing:
    print("\nWARNING — missing source files:")
    for item in missing:
        print(item)
else:
    print("\nAll definitive result files found.")

print("\nEXPERIMENTAL PIPELINE: COMPLETE")

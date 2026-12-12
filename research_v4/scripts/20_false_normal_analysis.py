from pathlib import Path
import pandas as pd

OUTPUT = Path("research_v4/results")
OUTPUT.mkdir(parents=True, exist_ok=True)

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

captions = pd.read_csv(
    "results/generated_reports/test_predictions.csv"
)

labels = pd.read_csv(
    "processed/classifier_test.csv"
)

reports = pd.read_csv(
    "processed/test.csv"
)

for df in [captions, labels, reports]:

    df["image_id"] = (
        df["image_id"].astype(str).str.strip()
    )

merged = captions.merge(
    labels[["image_id"] + CLASSES],
    on="image_id",
    how="inner",
    validate="one_to_one"
)

merged = merged.merge(
    reports[["image_id", "report_file", "report", "labels"]],
    on="image_id",
    how="left",
    validate="one_to_one"
)

assert len(merged) == len(captions)

merged["reference_abnormal_label"] = (
    merged[CLASSES].sum(axis=1) > 0
)

patterns = (
    r"\bno acute cardiopulmonary\b"
    r"|\bno active disease\b"
    r"|\bnormal chest\b"
    r"|\bno acute findings\b"
    r"|\bno acute abnormalit"
)

merged["normality_phrase_generated"] = (
    merged["generated_impression"].str.contains(
        patterns,
        case=False,
        regex=True,
        na=False
    )
)

merged["potential_false_normal"] = (
    merged["reference_abnormal_label"]
    &
    merged["normality_phrase_generated"]
)

abnormal = int(
    merged["reference_abnormal_label"].sum()
)

false_normal = int(
    merged["potential_false_normal"].sum()
)

unique = merged["generated_impression"].nunique()

summary = {
    "evaluated_images": len(merged),
    "evaluated_studies": merged["report_file"].nunique(),
    "unique_captions": unique,
    "caption_diversity": unique / len(merged),
    "dominant_caption_fraction": (
        merged["generated_impression"]
        .value_counts(normalize=True).iloc[0]
    ),
    "abnormal_labelled_images": abnormal,
    "all_zero_label_images": len(merged) - abnormal,
    "missing_original_annotations": int(
        merged["labels"].isna().sum()
    ),
    "potential_false_normal_captions": false_normal,
    "potential_false_normal_rate": (
        false_normal / abnormal
        if abnormal else float("nan")
    )
}

for metric in [
    "bleu1",
    "bleu2",
    "bleu3",
    "bleu4",
    "rouge_l"
]:

    summary[metric] = captions[metric].mean()

merged.to_csv(
    OUTPUT / "caption_false_normal_analysis.csv",
    index=False
)

merged[
    merged["potential_false_normal"]
].to_csv(
    OUTPUT / "caption_false_normal_review.csv",
    index=False
)

pd.DataFrame([summary]).to_csv(
    OUTPUT / "caption_false_normal_summary.csv",
    index=False
)

print("=" * 65)
print("CAPTION COLLAPSE AND FALSE-NORMAL ANALYSIS")
print("=" * 65)

for key, value in summary.items():
    print(f"{key:40s}: {value}")

print("\nPER-CLASS POTENTIAL FALSE-NORMAL COUNTS")

for disease in CLASSES:

    positive = merged[disease] == 1

    errors = (
        positive
        & merged["normality_phrase_generated"]
    )

    print(
        f"{disease:22s}: "
        f"{errors.sum()}/{positive.sum()}"
    )

print("\nCAPTION FREQUENCY")

print(
    merged["generated_impression"].value_counts()
)

print("\nPARALLEL TASK 9 COMPLETE")

print("\nLIMITATIONS:")
print("Historical evaluation covers 100 images only.")
print("Missing annotations are not confirmed negatives.")
print("No acute disease can coexist with chronic findings.")
print("Potential false-normal cases require review.")
print("Caption model identity requires source verification.")
print("This is not a clinical correctness metric.")

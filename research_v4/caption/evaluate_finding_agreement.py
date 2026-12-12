from pathlib import Path
import argparse
import re

import pandas as pd
import numpy as np

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score
)

OUTPUT = Path("research_v4/results/caption")
OUTPUT.mkdir(parents=True, exist_ok=True)

parser = argparse.ArgumentParser()

parser.add_argument(
    "--file",
    default="results/generated_reports/test_predictions.csv"
)

parser.add_argument(
    "--split",
    choices=["val", "test"],
    default="test"
)

args = parser.parse_args()

PATTERNS = {
    "atelectasis": r"\batelecta(?:sis|ses|tic)\b",
    "cardiomegaly": r"\bcardiomegaly\b|\benlarged heart\b",
    "emphysema": r"\bemphysema(?:tous)?\b",
    "opacity": r"\bopacit(?:y|ies)\b",
    "pneumothorax": r"\bpneumothorax\b",
    "pleural_effusion": r"\bpleural effusions?\b",
    "nodule": r"\bnodules?\b",
    "scarring": r"\bscarring\b|\bscars?\b"
}

CLASSES = list(PATTERNS)

NEGATION = (
    r"\b(no|without|negative for|absence of|"
    r"no evidence of|free of)\b"
)

UNCERTAINTY = (
    r"\b(possible|possibly|suspected|"
    r"questionable|may represent|"
    r"cannot exclude|could represent)\b"
)

HISTORICAL = (
    r"\b(resolved|resolution of|"
    r"previously described|history of)\b"
)

def extract_status(text, pattern):

    text = str(text).lower()

    clauses = re.split(
        r"[.;\n]|\bbut\b|\bhowever\b",
        text
    )

    statuses = []

    for clause in clauses:

        for match in re.finditer(pattern, clause):

            prefix = clause[:match.start()]
            prefix = " ".join(prefix.split()[-10:])

            if re.search(UNCERTAINTY, prefix):
                statuses.append("uncertain")

            elif re.search(HISTORICAL, prefix):
                statuses.append("historical")

            elif re.search(NEGATION, prefix):
                statuses.append("negated")

            else:
                statuses.append("positive")

    if not statuses:
        return "unmentioned"

    unique = set(statuses)

    if len(unique) > 1:
        return "uncertain"

    return statuses[0]


captions = pd.read_csv(args.file)

required = [
    "image_id",
    "actual_impression",
    "generated_impression"
]

for column in required:

    if column not in captions.columns:
        raise ValueError(
            f"Missing caption column: {column}"
        )

labels = pd.read_csv(
    f"processed/classifier_{args.split}.csv"
)

reports = pd.read_csv(
    f"processed/{args.split}.csv"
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
    reports[["image_id", "labels"]],
    on="image_id",
    how="left",
    validate="one_to_one"
)

if merged.empty:
    raise ValueError("No matching image IDs.")

# Missing annotations cannot establish negative findings.
annotated = merged["labels"].notna()

details = []
metrics = []

for disease, pattern in PATTERNS.items():

    reference_status = merged[
        "actual_impression"
    ].map(
        lambda text: extract_status(text, pattern)
    )

    generated_status = merged[
        "generated_impression"
    ].map(
        lambda text: extract_status(text, pattern)
    )

    actual = merged[disease].astype(int)

    predicted = (
        generated_status == "positive"
    ).astype(int)

    # Evaluate annotation agreement only on rows
    # containing original structured annotations.
    y = actual[annotated]
    p = predicted[annotated]

    tp = int(((y == 1) & (p == 1)).sum())
    fp = int(((y == 0) & (p == 1)).sum())
    fn = int(((y == 1) & (p == 0)).sum())

    metrics.append({
        "finding": disease,
        "annotated_images": len(y),
        "reference_positives": int(y.sum()),
        "generated_positive_mentions": int(p.sum()),
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "precision": (
            precision_score(y, p, zero_division=0)
            if p.sum() else np.nan
        ),
        "recall": (
            recall_score(y, p, zero_division=0)
            if y.sum() else np.nan
        ),
        "F1": (
            f1_score(y, p, zero_division=0)
            if y.sum() else np.nan
        ),
        "generated_uncertain": int(
            (generated_status == "uncertain").sum()
        ),
        "generated_negated": int(
            (generated_status == "negated").sum()
        ),
        "generated_unmentioned": int(
            (generated_status == "unmentioned").sum()
        )
    })

    for i in range(len(merged)):

        details.append({
            "image_id": merged.iloc[i]["image_id"],
            "finding": disease,
            "original_annotation_available": bool(
                annotated.iloc[i]
            ),
            "structured_label": int(actual.iloc[i]),
            "reference_text_status": reference_status.iloc[i],
            "generated_text_status": generated_status.iloc[i],
            "actual_impression": merged.iloc[i]["actual_impression"],
            "generated_impression": merged.iloc[i]["generated_impression"],
            "potential_omission": bool(
                actual.iloc[i] == 1
                and predicted.iloc[i] == 0
            )
        })

metrics_df = pd.DataFrame(metrics)
details_df = pd.DataFrame(details)

name = Path(args.file).stem

metrics_df.to_csv(
    OUTPUT / f"{name}_finding_agreement.csv",
    index=False
)

details_df.to_csv(
    OUTPUT / f"{name}_finding_details.csv",
    index=False
)

details_df[
    details_df["potential_omission"]
].to_csv(
    OUTPUT / f"{name}_potential_omissions.csv",
    index=False
)

print("=" * 70)
print("RADIOLOGY FINDING AGREEMENT SCREENING")
print("=" * 70)

print("Matched images:", len(merged))
print("Annotated images:", annotated.sum())
print("Missing annotations:", (~annotated).sum())

print("\nPER-CLASS RESULTS")
print(metrics_df.round(4).to_string(index=False))

print("\nMacro finding F1:",
      metrics_df["F1"].mean())

print("Macro finding recall:",
      metrics_df["recall"].mean())

print("\nPARALLEL TASK 20 COMPLETE")

print("\nLIMITATIONS:")
print("This is rule-based lexical finding screening.")
print("It is not CheXbert or RadGraph evaluation.")
print("Negation and uncertainty rules can make errors.")
print("Unmentioned findings are not confirmed absent.")
print("Structured annotations may be incomplete.")
print("Potential omissions require professional review.")
print("Clinical correctness is not established.")

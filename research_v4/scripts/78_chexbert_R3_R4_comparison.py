from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path("research_v4/results/clinical_caption")

R3 = pd.read_csv(ROOT / "chexbert_R3/labeled_reports.csv")
R4 = pd.read_csv(ROOT / "chexbert_R4/labeled_reports.csv")
REF = pd.read_csv(ROOT / "chexbert_reference/labeled_reports.csv")

if not (len(R3) == len(R4) == len(REF) == 732):
    raise ValueError(
        f"Population mismatch: R3={len(R3)}, R4={len(R4)}, REF={len(REF)}"
    )

FINDINGS = [
    c for c in REF.columns
    if c != "Report Impression"
]

print("=" * 90)
print("CHEXBERT R3 vs R4 CLINICAL COMPARISON")
print("=" * 90)
print("Images:", len(REF))
print("Findings:", len(FINDINGS))

def normalize(df):
    # CheXbert:
    # blank/NaN = not mentioned
    # 0 = negative
    # 1 = positive
    # 2 = uncertain
    # 3 = blank/not mentioned in some implementations
    out = df[FINDINGS].copy()

    for c in FINDINGS:
        out[c] = pd.to_numeric(
            out[c],
            errors="coerce"
        )

    return out

ref = normalize(REF)
r3 = normalize(R3)
r4 = normalize(R4)

def evaluate(pred, name):

    rows = []

    total_reference_positive = 0
    total_detected_positive = 0
    total_omissions = 0
    total_false_positive = 0

    for finding in FINDINGS:

        y = ref[finding]
        p = pred[finding]

        # Strict positive agreement:
        # reference positive = CheXbert label 1
        ref_positive = y.eq(1)
        pred_positive = p.eq(1)

        tp = int(
            (ref_positive & pred_positive).sum()
        )

        omission = int(
            (ref_positive & ~pred_positive).sum()
        )

        false_positive = int(
            (~ref_positive & pred_positive).sum()
        )

        n_ref_positive = int(
            ref_positive.sum()
        )

        recall = (
            tp / n_ref_positive
            if n_ref_positive
            else np.nan
        )

        precision_denominator = (
            tp + false_positive
        )

        precision = (
            tp / precision_denominator
            if precision_denominator
            else np.nan
        )

        rows.append({
            "model": name,
            "finding": finding,
            "reference_positive": n_ref_positive,
            "true_positive": tp,
            "omission": omission,
            "false_positive": false_positive,
            "positive_recall": recall,
            "positive_precision": precision
        })

        total_reference_positive += n_ref_positive
        total_detected_positive += tp
        total_omissions += omission
        total_false_positive += false_positive

    # No Finding analysis
    no_finding = "No Finding"

    ref_no_finding = ref[no_finding].eq(1)
    pred_no_finding = pred[no_finding].eq(1)

    # Dangerous false-normal proxy:
    # generated "No Finding" while reference does NOT say No Finding.
    false_normal = int(
        (pred_no_finding & ~ref_no_finding).sum()
    )

    generated_no_finding = int(
        pred_no_finding.sum()
    )

    reference_no_finding = int(
        ref_no_finding.sum()
    )

    summary = {
        "model": name,
        "images": len(pred),
        "reference_positive_findings":
            total_reference_positive,
        "correct_positive_findings":
            total_detected_positive,
        "positive_finding_recall":
            (
                total_detected_positive /
                total_reference_positive
                if total_reference_positive
                else np.nan
            ),
        "omitted_positive_findings":
            total_omissions,
        "false_positive_findings":
            total_false_positive,
        "generated_no_finding":
            generated_no_finding,
        "reference_no_finding":
            reference_no_finding,
        "false_normal_no_finding":
            false_normal,
        "false_normal_rate_all_images":
            false_normal / len(pred)
    }

    return pd.DataFrame(rows), summary


r3_detail, r3_summary = evaluate(
    r3,
    "R3_Independent_Transformer"
)

r4_detail, r4_summary = evaluate(
    r4,
    "R4_Guided_Transformer"
)

details = pd.concat(
    [r3_detail, r4_detail],
    ignore_index=True
)

summary = pd.DataFrame([
    r3_summary,
    r4_summary
])

details.to_csv(
    ROOT / "R3_R4_chexbert_finding_details.csv",
    index=False
)

summary.to_csv(
    ROOT / "R3_R4_chexbert_summary.csv",
    index=False
)

print("\nSUMMARY")
print("-" * 90)
print(summary.to_string(index=False))

print("\nPER-FINDING R4")
print("-" * 90)

print(
    r4_detail[
        [
            "finding",
            "reference_positive",
            "true_positive",
            "omission",
            "false_positive",
            "positive_recall"
        ]
    ].to_string(index=False)
)

print("\nSaved:")
print(ROOT / "R3_R4_chexbert_summary.csv")
print(ROOT / "R3_R4_chexbert_finding_details.csv")

print("\nValidation population only.")
print("Test set was NOT accessed.")
print("CheXbert labels are automated clinical-label proxies, not radiologist adjudication.")

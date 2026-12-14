from pathlib import Path
import numpy as np
import pandas as pd
from statsmodels.stats.contingency_tables import mcnemar

ROOT = Path(".")

BASE = ROOT / "research_v4/results/clinical_caption"

REF_FILE = BASE / "chexbert_reference/labeled_reports.csv"
R3_FILE = BASE / "chexbert_R3/labeled_reports.csv"
R4_FILE = BASE / "chexbert_R4/labeled_reports.csv"

OUT = ROOT / "research_v4/results/final_statistics"
OUT.mkdir(parents=True, exist_ok=True)

CASE_OUT = OUT / "R3_R4_false_normal_paired_cases.csv"
SUMMARY_OUT = OUT / "R3_R4_false_normal_mcnemar.csv"

ref = pd.read_csv(REF_FILE)
r3 = pd.read_csv(R3_FILE)
r4 = pd.read_csv(R4_FILE)

print("=" * 80)
print("R3 vs R4 PAIRED CHEXBERT FALSE-NORMAL ANALYSIS")
print("=" * 80)

print("Reference rows:", len(ref))
print("R3 rows:", len(r3))
print("R4 rows:", len(r4))

if not (len(ref) == len(r3) == len(r4) == 732):
    raise ValueError(
        f"Expected 732 aligned rows, got "
        f"REF={len(ref)}, R3={len(r3)}, R4={len(r4)}"
    )

# ------------------------------------------------------------
# CHEXBERT LABEL COLUMNS
# ------------------------------------------------------------

LABELS = [
    "Enlarged Cardiomediastinum",
    "Cardiomegaly",
    "Lung Opacity",
    "Lung Lesion",
    "Edema",
    "Consolidation",
    "Pneumonia",
    "Atelectasis",
    "Pneumothorax",
    "Pleural Effusion",
    "Pleural Other",
    "Fracture",
    "Support Devices",
]

NO_FINDING = "No Finding"

for df_name, df in [
    ("reference", ref),
    ("R3", r3),
    ("R4", r4),
]:
    missing = [
        c for c in LABELS + [NO_FINDING]
        if c not in df.columns
    ]

    if missing:
        raise ValueError(
            f"{df_name} missing columns: {missing}"
        )

# ------------------------------------------------------------
# ORIGINAL CHEXBERT FALSE-NORMAL DEFINITION
# ------------------------------------------------------------
#
# Reproduces the definition used in:
# research_v4/scripts/78_chexbert_R3_R4_comparison.py
#
# False-normal proxy:
# generated No Finding = positive
# AND
# reference No Finding != positive
#
# This is an automated CheXbert proxy, not radiologist
# adjudication.
# ------------------------------------------------------------

ref_no_finding = (
    pd.to_numeric(
        ref[NO_FINDING],
        errors="coerce"
    ).to_numpy(dtype=float)
    == 1
)

r3_no_finding = (
    pd.to_numeric(
        r3[NO_FINDING],
        errors="coerce"
    ).to_numpy(dtype=float)
    == 1
)

r4_no_finding = (
    pd.to_numeric(
        r4[NO_FINDING],
        errors="coerce"
    ).to_numpy(dtype=float)
    == 1
)

r3_false_normal = (
    r3_no_finding
    &
    (~ref_no_finding)
)

r4_false_normal = (
    r4_no_finding
    &
    (~ref_no_finding)
)

print()
print("Reconstructed using ORIGINAL project definition:")

print(
    "Reference No Finding:",
    int(ref_no_finding.sum())
)

print(
    "R3 generated No Finding:",
    int(r3_no_finding.sum())
)

print(
    "R4 generated No Finding:",
    int(r4_no_finding.sum())
)

print(
    "R3 false-normal:",
    int(r3_false_normal.sum())
)

print(
    "R4 false-normal:",
    int(r4_false_normal.sum())
)

# ------------------------------------------------------------
# AUTHORITATIVE SAFETY CHECKS
# ------------------------------------------------------------

if int(ref_no_finding.sum()) != 492:
    raise ValueError(
        "Reference No Finding count does not reproduce 492."
    )

if int(r3_no_finding.sum()) != 689:
    raise ValueError(
        "R3 generated No Finding count does not reproduce 689."
    )

if int(r4_no_finding.sum()) != 566:
    raise ValueError(
        "R4 generated No Finding count does not reproduce 566."
    )

if int(r3_false_normal.sum()) != 211:
    raise ValueError(
        "R3 false-normal count does not reproduce 211."
    )

if int(r4_false_normal.sum()) != 133:
    raise ValueError(
        "R4 false-normal count does not reproduce 133."
    )

# ------------------------------------------------------------
# PAIRED 2x2 TABLE
#
# rows = R3 false-normal status
# cols = R4 false-normal status
#
#             R4 no    R4 yes
# R3 no         a        b
# R3 yes        c        d
#
# c = improved by R4
# b = worsened by R4
# ------------------------------------------------------------

a = int(
    np.sum(
        (~r3_false_normal)
        &
        (~r4_false_normal)
    )
)

b = int(
    np.sum(
        (~r3_false_normal)
        &
        r4_false_normal
    )
)

c = int(
    np.sum(
        r3_false_normal
        &
        (~r4_false_normal)
    )
)

d = int(
    np.sum(
        r3_false_normal
        &
        r4_false_normal
    )
)

table = [
    [a, b],
    [c, d],
]

print()
print("Paired false-normal table:")
print()
print("                  R4 NOT FN    R4 FN")
print(f"R3 NOT FN         {a:9d} {b:8d}")
print(f"R3 FN             {c:9d} {d:8d}")

print()
print("Discordant pairs:")
print("R4 worsened cases (R3 no FN -> R4 FN):", b)
print("R4 improved cases (R3 FN -> R4 no FN):", c)

# ------------------------------------------------------------
# EXACT McNEMAR
# ------------------------------------------------------------

test = mcnemar(
    table,
    exact=True
)

p_value = float(test.pvalue)

# ------------------------------------------------------------
# EFFECT ESTIMATES
# ------------------------------------------------------------

n = len(ref)

r3_rate = float(
    r3_false_normal.mean()
)

r4_rate = float(
    r4_false_normal.mean()
)

absolute_change = (
    r4_rate - r3_rate
)

absolute_reduction = (
    r3_rate - r4_rate
)

relative_reduction = (
    absolute_reduction / r3_rate
    if r3_rate > 0
    else np.nan
)

# Matched-pair odds ratio based on discordant pairs.
if b > 0:
    matched_odds_ratio = c / b
else:
    matched_odds_ratio = np.inf

# ------------------------------------------------------------
# SAVE CASE-LEVEL AUDIT
# ------------------------------------------------------------

case_table = pd.DataFrame({
    "row_index": np.arange(n),
    "reference_impression": ref["Report Impression"],
    "R3_impression": r3["Report Impression"],
    "R4_impression": r4["Report Impression"],
    "reference_no_finding": ref_no_finding,
    "R3_generated_no_finding": r3_no_finding,
    "R4_generated_no_finding": r4_no_finding,
    "R3_false_normal": r3_false_normal,
    "R4_false_normal": r4_false_normal,
})

case_table.to_csv(
    CASE_OUT,
    index=False
)

summary = pd.DataFrame([{
    "images": n,
    "R3_false_normal_count": int(r3_false_normal.sum()),
    "R3_false_normal_rate": r3_rate,
    "R4_false_normal_count": int(r4_false_normal.sum()),
    "R4_false_normal_rate": r4_rate,
    "absolute_rate_change_R4_minus_R3": absolute_change,
    "absolute_reduction_R3_minus_R4": absolute_reduction,
    "relative_reduction": relative_reduction,
    "R3_no_R4_yes_discordant": b,
    "R3_yes_R4_no_discordant": c,
    "both_false_normal": d,
    "neither_false_normal": a,
    "matched_odds_ratio_improvement_vs_worsening": matched_odds_ratio,
    "mcnemar_exact_p": p_value,
}])

summary.to_csv(
    SUMMARY_OUT,
    index=False
)

print()
print("=" * 80)
print("RESULT")
print("=" * 80)

print(
    f"R3 false-normal: "
    f"{int(r3_false_normal.sum())}/{n} "
    f"({100*r3_rate:.2f}%)"
)

print(
    f"R4 false-normal: "
    f"{int(r4_false_normal.sum())}/{n} "
    f"({100*r4_rate:.2f}%)"
)

print(
    f"Absolute reduction: "
    f"{100*absolute_reduction:.2f} percentage points"
)

print(
    f"Relative reduction: "
    f"{100*relative_reduction:.2f}%"
)

print(
    "Exact McNemar p-value:",
    p_value
)

print(
    "Improved discordant cases:",
    c
)

print(
    "Worsened discordant cases:",
    b
)

print()
print("Saved:")
print(CASE_OUT)
print(SUMMARY_OUT)

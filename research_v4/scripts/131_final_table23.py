from pathlib import Path
import pandas as pd

ROOT = Path.cwd()

RESULT_DIR = ROOT / "research_v4" / "results" / "evaluation"

PREFIX = "aligned_resnet50_weighted_bce_standard_seed42_ep5_FINAL_TEST_test"

metrics_file = RESULT_DIR / f"{PREFIX}_metrics.csv"

if not metrics_file.exists():
    matches = list(ROOT.rglob(f"{PREFIX}*metrics.csv"))
    metrics_file = matches[0] if matches else None

if metrics_file is None:
    print("ERROR: Final per-class metrics file not found.")
    raise SystemExit(1)

df = pd.read_csv(metrics_file)


def find_col(*names):
    lookup = {c.lower(): c for c in df.columns}

    for name in names:
        if name.lower() in lookup:
            return lookup[name.lower()]

    return None


def borderless_table(headers, rows):

    rows = [[str(x) for x in row] for row in rows]

    widths = []

    for i, header in enumerate(headers):

        width = len(str(header))

        for row in rows:
            width = max(width, len(row[i]))

        widths.append(width + 4)

    print(
        "".join(
            str(headers[i]).center(widths[i])
            for i in range(len(headers))
        )
    )

    for row in rows:
        print(
            "".join(
                row[i].center(widths[i])
                for i in range(len(headers))
            )
        )


finding_col = find_col("finding")
positive_col = find_col("positive_samples")
recall_col = find_col("recall")
specificity_col = find_col("specificity")
f1_col = find_col("F1", "f1")
tp_col = find_col("TP", "tp")
fp_col = find_col("FP", "fp")
fn_col = find_col("FN", "fn")

required = [
    finding_col,
    positive_col,
    recall_col,
    specificity_col,
    f1_col,
    tp_col,
    fp_col,
    fn_col
]

if any(x is None for x in required):
    print("ERROR: Required columns missing.")
    print("Available columns:", list(df.columns))
    raise SystemExit(1)


ABSTENTION = {
    "pneumothorax",
    "nodule"
}

rows = []

for _, r in df.iterrows():

    raw = str(r[finding_col]).lower()

    finding = (
        raw
        .replace("_", " ")
        .title()
    )

    status = (
        "Abstain"
        if raw in ABSTENTION
        else "Supported"
    )

    rows.append([
        finding,
        int(r[positive_col]),
        int(r[tp_col]),
        int(r[fp_col]),
        int(r[fn_col]),
        f"{float(r[recall_col]):.4f}",
        f"{float(r[specificity_col]):.4f}",
        f"{float(r[f1_col]):.4f}",
        status
    ])


print()
print("Table 23. Per-Class Error and Rare-Class Analysis")
print()

borderless_table(
    [
        "Finding",
        "Positive N",
        "TP",
        "FP",
        "FN",
        "Recall",
        "Specificity",
        "F1",
        "Status"
    ],
    rows
)

print()
print("Model: Frozen aligned ResNet50")
print("Evaluation: Final internal test set")
print("Operating thresholds: Validation-derived")
print("Pneumothorax and Nodule: abstention / low-support classes")
print("Post-test threshold tuning: No")

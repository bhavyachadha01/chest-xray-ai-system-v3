from pathlib import Path
import pandas as pd

ROOT = Path("research_v4/results")
EVAL = ROOT / "evaluation"
OUT = ROOT / "paper_tables"

OUT.mkdir(parents=True, exist_ok=True)

print("=" * 80)
print("AUTOMATIC CLASSIFIER PUBLICATION TABLE")
print("=" * 80)

summary_files = sorted(
    EVAL.glob("*_val_summary.csv")
)

print(
    "Validation summaries found:",
    len(summary_files)
)

rows = []

for path in summary_files:

    try:
        df = pd.read_csv(path)

        if len(df) != 1:
            print(
                "SKIP unexpected row count:",
                path.name
            )
            continue

        row = df.iloc[0].to_dict()

        row["source_file"] = path.name

        rows.append(row)

        print(
            "FOUND:",
            path.name
        )

    except Exception as e:

        print(
            "FAILED:",
            path.name,
            type(e).__name__,
            str(e)
        )

if not rows:

    print(
        "\nNo validation summaries available."
    )

    raise SystemExit(0)

combined = pd.DataFrame(rows)

# ------------------------------------------------------------
# Normalize useful column names if present
# ------------------------------------------------------------

wanted = [
    "model",
    "architecture",
    "loss",
    "sampling",
    "images",
    "threshold",
    "micro_F1",
    "macro_F1",
    "macro_AUROC",
    "macro_average_precision",
    "macro_brier",
    "source_file"
]

available = [
    c for c in wanted
    if c in combined.columns
]

table = combined[
    available
].copy()

# ------------------------------------------------------------
# Sort using validation AP only.
# This does NOT constitute final test ranking.
# ------------------------------------------------------------

if (
    "macro_average_precision"
    in table.columns
):

    table = table.sort_values(
        "macro_average_precision",
        ascending=False
    )

table.to_csv(
    OUT /
    "classifier_validation_comparison.csv",
    index=False
)

print("\nCURRENT VALIDATION TABLE")
print("-" * 80)

print(
    table.to_string(
        index=False
    )
)

print("\nSaved:")
print(
    OUT /
    "classifier_validation_comparison.csv"
)

print("\nIMPORTANT")
print(
    "This table contains validation results only."
)
print(
    "Test performance must not be used for model selection."
)
print(
    "Models are added automatically as their "
    "validation evaluations become available."
)
print(
    "Threshold 0.50 results remain preliminary "
    "unless explicitly stated otherwise."
)

print(
    "\nPUBLICATION TABLE PREPARATION COMPLETE"
)
print(
    "No training or inference was performed."
)

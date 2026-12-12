from pathlib import Path
import pandas as pd

ROOT = Path.cwd()
OUTPUT = ROOT / "research_v4/results"

rows = []

for path in (ROOT / "results").rglob("*.csv"):

    if not any(
        word in str(path).lower()
        for word in [
            "caption",
            "report",
            "bleu",
            "rouge"
        ]
    ):
        continue

    try:

        df = pd.read_csv(path)

        rows.append({
            "file": str(path.relative_to(ROOT)),
            "rows": len(df),
            "columns": " | ".join(df.columns)
        })

        print("\nFILE:", path)
        print("Rows:", len(df))
        print("Columns:", df.columns.tolist())
        print(df.head(2).to_string(index=False))

    except Exception as error:

        print("Error:", path, error)

pd.DataFrame(rows).to_csv(
    OUTPUT / "caption_evidence_inventory.csv",
    index=False
)

print("\nPARALLEL TASK 8 COMPLETE")

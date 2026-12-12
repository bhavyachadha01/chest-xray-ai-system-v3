from pathlib import Path
import pandas as pd

SEARCH_ROOTS = [
    Path("results"),
    Path("research_v4/results"),
    Path("research_v4/caption")
]

KEYWORDS = [
    "caption",
    "prediction",
    "generated",
    "report",
    "bleu",
    "rouge",
    "transformer",
    "attention"
]

print("=" * 90)
print("TASK 24A — CAPTION ARTIFACT AUDIT")
print("=" * 90)

found = []

for root in SEARCH_ROOTS:

    if not root.exists():
        continue

    for path in root.rglob("*"):

        if not path.is_file():
            continue

        name = path.name.lower()

        if any(k in name for k in KEYWORDS):

            found.append(path)

print("Candidate files found:", len(found))

for path in sorted(found):

    print("\n" + "-" * 90)
    print(path)

    try:
        print("Size:", path.stat().st_size, "bytes")
    except Exception:
        pass

    # Inspect CSV structure only
    if path.suffix.lower() == ".csv":

        try:
            df = pd.read_csv(path)

            print("Rows:", len(df))
            print("Columns:", list(df.columns))

            if "image_id" in df.columns:

                print(
                    "Unique image IDs:",
                    df["image_id"]
                    .astype(str)
                    .nunique()
                )

            possible_generated = [
                c for c in df.columns
                if (
                    "generated" in c.lower()
                    or "prediction" in c.lower()
                    or "caption" in c.lower()
                )
            ]

            for column in possible_generated:

                try:
                    unique = (
                        df[column]
                        .fillna("")
                        .astype(str)
                        .nunique()
                    )

                    print(
                        f"Unique values in {column}:",
                        unique
                    )

                except Exception:
                    pass

        except Exception as e:

            print(
                "CSV inspection failed:",
                type(e).__name__,
                str(e)
            )

print("\n" + "=" * 90)
print("SPECIFIC HISTORICAL CHECK")
print("=" * 90)

historical = Path(
    "results/generated_reports/test_predictions.csv"
)

if historical.exists():

    df = pd.read_csv(historical)

    print("Historical prediction file: FOUND")
    print("Rows:", len(df))
    print("Columns:", list(df.columns))

    if "generated_impression" in df.columns:

        counts = (
            df["generated_impression"]
            .fillna("")
            .astype(str)
            .value_counts()
        )

        print(
            "Unique generated impressions:",
            len(counts)
        )

        print("\nMost common generated impressions:")

        print(
            counts.head(10).to_string()
        )

else:

    print(
        "Historical prediction file: NOT FOUND"
    )

print("\n" + "=" * 90)
print("TASK 24A COMPLETE")
print("=" * 90)

print("No model training was started.")
print("No files were modified.")
print("No captions were generated.")

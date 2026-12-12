from pathlib import Path
import pandas as pd

ROOT = Path(
    "research_v4/results/caption_comparison"
)

OUT = ROOT / "unified_caption_comparison.csv"

patterns = [
    "baseline_lstm_val_summary.csv",
    "attention_lstm_val_summary.csv",
    "transformer_val_summary.csv",
    "guided_transformer_val_summary.csv"
]

rows = []

print("=" * 80)
print("UNIFIED CAPTION COMPARISON COLLECTOR")
print("=" * 80)

for filename in patterns:

    path = ROOT / filename

    if not path.exists():

        print(
            "PENDING:",
            filename
        )

        continue

    df = pd.read_csv(path)

    if len(df) != 1:

        print(
            "SKIPPED unexpected rows:",
            filename,
            len(df)
        )

        continue

    row = df.iloc[0].to_dict()

    row["source_file"] = filename

    rows.append(row)

    print(
        "FOUND:",
        filename
    )

if rows:

    combined = pd.DataFrame(rows)

    combined.to_csv(
        OUT,
        index=False
    )

    print("\nCURRENT COMPARISON")
    print("-" * 80)

    columns = [
        c for c in [
            "model",
            "images",
            "unique_captions",
            "caption_diversity",
            "dominant_caption_fraction",
            "sentence_bleu1",
            "sentence_bleu4",
            "rouge_l"
        ]
        if c in combined.columns
    ]

    print(
        combined[
            columns
        ].to_string(
            index=False
        )
    )

    print("\nSaved:")
    print(OUT)

else:

    print(
        "\nNo full validation summary files exist yet."
    )

print("\nIMPORTANT:")
print(
    "Limit-1 smoke-test files are intentionally ignored."
)
print(
    "Only full validation summary filenames are accepted."
)
print(
    "Do not compare models evaluated on different image populations."
)
print(
    "No inference or training was performed."
)

print("\nTASK 24E PREPARATION COMPLETE")

from pathlib import Path
import pandas as pd

ROOT = Path.cwd()

comparison_file = (
    ROOT / "research_v4" / "results" /
    "FINAL_RESULTS" /
    "caption_R1_R2_R3_R4_validation.csv"
)

if not comparison_file.exists():
    print("ERROR: R1-R4 comparison file not found.")
    raise SystemExit(1)

df = pd.read_csv(comparison_file)


def clean(x):
    return str(x).lower().replace("-", "_").replace(" ", "_")


def borderless_table(headers, rows):
    rows = [[str(x) for x in row] for row in rows]

    widths = []

    for i, header in enumerate(headers):
        width = len(str(header))

        for row in rows:
            width = max(width, len(row[i]))

        widths.append(width + 5)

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


cols = {clean(c): c for c in df.columns}


def find_col(*names):
    for name in names:
        key = clean(name)

        if key in cols:
            return cols[key]

    return None


model_col = find_col(
    "model",
    "configuration",
    "system"
)

unique_col = find_col(
    "unique_captions"
)

diversity_col = find_col(
    "caption_diversity",
    "diversity"
)

dominant_col = find_col(
    "dominant_caption_fraction",
    "dominant_fraction"
)

empty_col = find_col(
    "empty_captions"
)

tokens_col = find_col(
    "mean_generated_tokens",
    "mean_tokens"
)


if model_col is None:
    print("ERROR: Model column not found.")
    print(list(df.columns))
    raise SystemExit(1)


names = {
    "r1": "R1 - Baseline LSTM",
    "r2": "R2 - Attention LSTM",
    "r3": "R3 - Independent Transformer",
    "r4": "R4 - Guided Transformer"
}

rows = []

for code in ["r1", "r2", "r3", "r4"]:

    match = df[
        df[model_col]
        .astype(str)
        .str.lower()
        .str.contains(code, regex=False)
    ]

    if match.empty:
        continue

    r = match.iloc[0]


    def integer(col):
        if col is None:
            return "N/A"

        try:
            return str(int(r[col]))
        except:
            return str(r[col])


    def decimal(col):
        if col is None:
            return "N/A"

        try:
            return f"{float(r[col]):.4f}"
        except:
            return str(r[col])


    def decimal2(col):
        if col is None:
            return "N/A"

        try:
            return f"{float(r[col]):.2f}"
        except:
            return str(r[col])


    rows.append([
        names[code],
        integer(unique_col),
        decimal(diversity_col),
        decimal(dominant_col),
        integer(empty_col),
        decimal2(tokens_col)
    ])


print()
print("Table 24. Caption Diversity, Length and Repetition Analysis")
print()

borderless_table(
    [
        "Model",
        "Unique Captions",
        "Diversity",
        "Dominant Fraction",
        "Empty Captions",
        "Mean Tokens"
    ],
    rows
)

print()
print("Evaluation: Matched validation population")
print("Higher diversity indicates greater variation in generated reports.")
print("Lower dominant-caption fraction indicates less repetitive generation.")
print("Empty-caption count measures complete generation failure.")

from pathlib import Path
import pandas as pd

ROOT = Path.cwd()

SEARCH_DIRS = [
    ROOT / "research_v4" / "results" / "FINAL_RESULTS",
    ROOT / "research_v4" / "results" / "caption",
    ROOT / "research_v4" / "results",
]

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


# Find matched R1-R4 comparison file
candidates = []

for folder in SEARCH_DIRS:
    if not folder.exists():
        continue

    for p in folder.rglob("*.csv"):

        name = clean(p.name)

        if (
            "comparison" in name
            or "matched" in name
            or "r1_r2_r3_r4" in name
        ):
            candidates.append(p)


# Inspect candidates and choose one containing all 4 models
selected = None
selected_df = None

for p in candidates:

    try:
        df = pd.read_csv(p)

        text = (
            " ".join(df.columns.astype(str))
            + " "
            + df.astype(str).to_string()
        ).lower()

        if all(x in text for x in ["r1", "r2", "r3", "r4"]):
            selected = p
            selected_df = df
            break

    except:
        pass


if selected_df is None:

    print()
    print("Table 10. Matched Caption-Model Comparison")
    print()
    print("Matched R1-R4 comparison file was not automatically identified.")
    print()
    print("Candidate files found:")

    for p in candidates:
        print(" -", p.relative_to(ROOT))

    raise SystemExit(1)


df = selected_df.copy()

# Detect model column
column_map = {
    clean(c): c
    for c in df.columns
}

model_col = None

for name in [
    "model",
    "configuration",
    "system",
    "experiment"
]:
    if name in column_map:
        model_col = column_map[name]
        break

if model_col is None:
    print("ERROR: Model column could not be identified.")
    print("Columns:", list(df.columns))
    raise SystemExit(1)


def find_col(names):
    for name in names:
        key = clean(name)
        if key in column_map:
            return column_map[key]
    return None


bleu1_col = find_col([
    "mean_sentence_bleu1",
    "bleu1",
    "bleu_1"
])

bleu4_col = find_col([
    "mean_sentence_bleu4",
    "bleu4",
    "bleu_4"
])

rouge_col = find_col([
    "mean_rouge_l",
    "rouge_l",
    "rougel"
])

diversity_col = find_col([
    "caption_diversity",
    "diversity"
])

dominant_col = find_col([
    "dominant_caption_fraction",
    "dominant_fraction"
])


required = {
    "BLEU-1": bleu1_col,
    "BLEU-4": bleu4_col,
    "ROUGE-L": rouge_col,
    "Diversity": diversity_col,
    "Dominant Fraction": dominant_col,
}

missing = [
    name for name, col in required.items()
    if col is None
]

if missing:
    print("ERROR: Missing columns:", missing)
    print()
    print("Available columns:")
    print(list(df.columns))
    raise SystemExit(1)


# Identify R1-R4 rows
rows = []

model_names = {
    "r1": "R1 - Baseline LSTM",
    "r2": "R2 - Attention LSTM",
    "r3": "R3 - Independent Transformer",
    "r4": "R4 - Guided Transformer",
}

for code in ["r1", "r2", "r3", "r4"]:

    match = df[
        df[model_col]
        .astype(str)
        .str.lower()
        .str.contains(code, regex=False)
    ]

    if match.empty:
        rows.append([
            model_names[code],
            "N/A", "N/A", "N/A", "N/A", "N/A"
        ])
        continue

    r = match.iloc[0]

    rows.append([
        model_names[code],
        f'{float(r[bleu1_col]):.4f}',
        f'{float(r[bleu4_col]):.4f}',
        f'{float(r[rouge_col]):.4f}',
        f'{float(r[diversity_col]):.4f}',
        f'{float(r[dominant_col]):.4f}',
    ])


print()
print("Table 10. Matched Caption-Model Comparison")
print()

borderless_table(
    [
        "Model",
        "BLEU-1",
        "BLEU-4",
        "ROUGE-L",
        "Diversity",
        "Dominant Fraction"
    ],
    rows
)

print()
print("R1: Baseline LSTM")
print("R2: Attention LSTM")
print("R3: Independent Transformer")
print("R4: Classifier-Guided Transformer")
print("All models should be interpreted on the matched evaluation population.")

print()
print("Source:", selected.relative_to(ROOT))

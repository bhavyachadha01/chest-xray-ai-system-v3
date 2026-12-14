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


# Find explicit R3-R4 ablation/comparison file
candidates = []

for folder in SEARCH_DIRS:
    if not folder.exists():
        continue

    for p in folder.rglob("*.csv"):

        name = clean(p.name)

        if (
            ("r3" in name and "r4" in name)
            or "ablation" in name
            or "guidance_comparison" in name
        ):
            candidates.append(p)


selected = None
df = None

for p in candidates:

    try:
        temp = pd.read_csv(p)

        text = (
            " ".join(map(str, temp.columns))
            + " "
            + temp.astype(str).to_string()
        ).lower()

        if "r3" in text and "r4" in text:
            selected = p
            df = temp
            break

    except:
        pass


if df is None:

    print()
    print("Table 11. Classifier-Guidance Ablation: R3 vs R4")
    print()
    print("R3-R4 ablation file was not automatically identified.")
    print()
    print("Candidate files:")

    for p in candidates:
        print(" -", p.relative_to(ROOT))

    raise SystemExit(1)


columns = {
    clean(c): c
    for c in df.columns
}


def find_col(names):
    for name in names:
        key = clean(name)
        if key in columns:
            return columns[key]
    return None


model_col = find_col([
    "model",
    "configuration",
    "system",
    "experiment"
])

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
    "rouge_l"
])

diversity_col = find_col([
    "caption_diversity",
    "diversity"
])

dominant_col = find_col([
    "dominant_caption_fraction",
    "dominant_fraction"
])

false_normal_col = find_col([
    "potential_false_normal_rate",
    "false_normal_rate"
])


if model_col is None:
    print("ERROR: Model column not found.")
    print("Available columns:", list(df.columns))
    raise SystemExit(1)


rows = []

names = {
    "r3": "R3 - Independent Transformer",
    "r4": "R4 - Guided Transformer"
}

for code in ["r3", "r4"]:

    match = df[
        df[model_col]
        .astype(str)
        .str.lower()
        .str.contains(code, regex=False)
    ]

    if match.empty:
        continue

    r = match.iloc[0]

    row = [names[code]]

    for col in [
        bleu1_col,
        bleu4_col,
        rouge_col,
        diversity_col,
        dominant_col,
        false_normal_col
    ]:

        if col is None:
            row.append("N/A")
        else:
            try:
                row.append(f"{float(r[col]):.4f}")
            except:
                row.append(str(r[col]))

    rows.append(row)


print()
print("Table 11. Classifier-Guidance Ablation: R3 vs R4")
print()

borderless_table(
    [
        "Model",
        "BLEU-1",
        "BLEU-4",
        "ROUGE-L",
        "Diversity",
        "Dominant Fraction",
        "False-Normal Rate"
    ],
    rows
)

print()
print("R3: Transformer without classifier guidance")
print("R4: Transformer with classifier-derived guidance")
print("Evaluation: Matched validation population")
print()
print("Source:", selected.relative_to(ROOT))

from pathlib import Path
import pandas as pd

ROOT = Path.cwd()

SEARCH = [
    ROOT / "research_v4" / "results" / "FINAL_RESULTS",
    ROOT / "research_v4" / "results" / "caption",
    ROOT / "research_v4" / "results",
]

def borderless_table(headers, rows):
    rows = [[str(x) for x in row] for row in rows]

    widths = []
    for i, header in enumerate(headers):
        width = len(str(header))
        for row in rows:
            width = max(width, len(row[i]))
        widths.append(width + 5)

    print("".join(
        str(headers[i]).center(widths[i])
        for i in range(len(headers))
    ))

    for row in rows:
        print("".join(
            row[i].center(widths[i])
            for i in range(len(headers))
        ))


# Find final R4 test summary
candidates = []

for folder in SEARCH:
    if not folder.exists():
        continue

    for p in folder.rglob("*.csv"):
        name = p.name.lower()

        if (
            "guided_transformer" in name
            and "test" in name
            and "summary" in name
        ):
            candidates.append(p)


summary_file = None

for p in candidates:
    if "final_results" in str(p).lower():
        summary_file = p
        break

if summary_file is None and candidates:
    summary_file = candidates[0]

if summary_file is None:
    print("ERROR: Final R4 test summary not found.")
    raise SystemExit(1)


df = pd.read_csv(summary_file)

if df.empty:
    print("ERROR: Final R4 test summary is empty.")
    raise SystemExit(1)

r = df.iloc[0]


def get(name):
    if name in r.index:
        return r[name]
    return None


# TABLE 20A

print()
print("Table 20A. Final R4 Guided Transformer Test Performance")
print()

rows_a = [
    [
        "BLEU-1",
        f'{float(get("mean_sentence_bleu1")):.4f}',
        f'{float(get("corpus_bleu1")):.4f}'
    ],
    [
        "BLEU-2",
        f'{float(get("mean_sentence_bleu2")):.4f}',
        f'{float(get("corpus_bleu2")):.4f}'
    ],
    [
        "BLEU-3",
        f'{float(get("mean_sentence_bleu3")):.4f}',
        f'{float(get("corpus_bleu3")):.4f}'
    ],
    [
        "BLEU-4",
        f'{float(get("mean_sentence_bleu4")):.4f}',
        f'{float(get("corpus_bleu4")):.4f}'
    ],
    [
        "ROUGE-L",
        f'{float(get("mean_rouge_l")):.4f}',
        "-"
    ],
]

borderless_table(
    ["Metric", "Mean Sentence", "Corpus"],
    rows_a
)


# TABLE 20B

print()
print("Table 20B. Final R4 Caption Diversity and Repetition")
print()

rows_b = [
    ["Evaluated images", int(get("evaluated_images"))],
    ["Evaluated studies", int(get("evaluated_studies"))],
    ["Unique captions", int(get("unique_captions"))],
    ["Caption diversity", f'{float(get("caption_diversity")):.4f}'],
    [
        "Dominant caption fraction",
        f'{float(get("dominant_caption_fraction")):.4f}'
    ],
]

if get("empty_captions") is not None:
    rows_b.append([
        "Empty captions",
        int(get("empty_captions"))
    ])

if get("mean_generated_tokens") is not None:
    rows_b.append([
        "Mean generated tokens",
        f'{float(get("mean_generated_tokens")):.2f}'
    ])

borderless_table(
    ["Measure", "Result"],
    rows_b
)

print()
print("Model: R4 Classifier-Guided Transformer")
print("Evaluation: Frozen final test set")
print("Post-test model tuning: No")

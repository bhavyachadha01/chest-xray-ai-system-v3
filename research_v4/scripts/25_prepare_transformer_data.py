from pathlib import Path
import json
import re
import pandas as pd
import numpy as np

ROOT = Path.cwd()
OUTPUT = ROOT / "research_v4/caption/data"

OUTPUT.mkdir(parents=True, exist_ok=True)

MAX_LENGTH = 40

with open(
    ROOT / "data/vocab.json",
    encoding="utf-8-sig"
) as f:
    vocab = json.load(f)

word2idx = vocab["word2idx"]

PAD = word2idx["<pad>"]
START = word2idx["<start>"]
END = word2idx["<end>"]
UNK = word2idx["<unk>"]

assert len(word2idx) == 1344

def tokenize(text):
    return re.findall(
        r"[a-z0-9]+",
        str(text).lower()
    )

def encode(text):

    words = tokenize(text)

    tokens = [
        word2idx.get(word, UNK)
        for word in words
    ]

    tokens = tokens[:MAX_LENGTH - 2]

    tokens = [START] + tokens + [END]

    tokens += [PAD] * (
        MAX_LENGTH - len(tokens)
    )

    return tokens

datasets = {}
summary = []

for split in ["train", "val", "test"]:

    df = pd.read_csv(
        ROOT / f"processed/{split}.csv"
    )

    original_count = len(df)

    df = df.dropna(
        subset=[
            "image_id",
            "report_file",
            "impression"
        ]
    ).copy()

    df["impression"] = (
        df["impression"].astype(str).str.strip()
    )

    df = df[
        df["impression"].ne("")
    ].copy()

    if df["image_id"].duplicated().any():
        raise ValueError(
            f"Duplicate image IDs in {split}"
        )

    df["image_path"] = df["image_id"].map(
        lambda x: f"data/images/{x}.png"
    )

    available = df["image_path"].map(
        lambda x: (ROOT / x).is_file()
    )

    missing_images = int((~available).sum())

    df = df[available].reset_index(drop=True)

    sequences = np.asarray([
        encode(text)
        for text in df["impression"]
    ], dtype=np.int64)

    assert sequences.shape == (
        len(df), MAX_LENGTH
    )

    assert (sequences[:, 0] == START).all()

    assert (
        (sequences == END).sum(axis=1) == 1
    ).all()

    assert sequences.min() >= 0
    assert sequences.max() < len(word2idx)

    content_mask = (
        (sequences != PAD)
        & (sequences != START)
        & (sequences != END)
    )

    unknown_count = int(
        (sequences == UNK).sum()
    )

    token_count = int(content_mask.sum())

    truncated = int(
        df["impression"].map(
            lambda x: len(tokenize(x)) > MAX_LENGTH - 2
        ).sum()
    )

    df.to_csv(
        OUTPUT / f"transformer_{split}.csv",
        index=False
    )

    np.save(
        OUTPUT / f"transformer_{split}_tokens.npy",
        sequences
    )

    datasets[split] = df

    summary.append({
        "split": split,
        "original_images": original_count,
        "usable_images": len(df),
        "studies": df["report_file"].nunique(),
        "missing_images": missing_images,
        "excluded_rows": original_count - len(df),
        "unique_impressions": df["impression"].nunique(),
        "truncated_impressions": truncated,
        "unknown_tokens": unknown_count,
        "unknown_token_rate": (
            unknown_count / token_count
            if token_count else 0
        )
    })

    print("\nSPLIT:", split)
    print("Usable images:", len(df))
    print("Token array:", sequences.shape)
    print("Missing images:", missing_images)
    print("Truncated impressions:", truncated)
    print("Unknown tokens:", unknown_count)

# ============================================================
# LEAKAGE CHECK
# ============================================================

for a, b in [
    ("train", "val"),
    ("train", "test"),
    ("val", "test")
]:

    for column in ["report_file", "image_id"]:

        overlap = (
            set(datasets[a][column])
            & set(datasets[b][column])
        )

        print(
            f"{a}/{b} {column} overlap:",
            len(overlap)
        )

        if overlap:
            raise ValueError(
                f"Data leakage detected: {a}/{b}"
            )

summary_df = pd.DataFrame(summary)

summary_df.to_csv(
    OUTPUT / "transformer_dataset_summary.csv",
    index=False
)

configuration = {
    "target": "impression",
    "vocabulary_size": len(word2idx),
    "max_length": MAX_LENGTH,
    "pad_id": PAD,
    "start_id": START,
    "end_id": END,
    "unknown_id": UNK,
    "tokenizer": "lowercase_alphanumeric_regex",
    "patient_level_independence_verified": False
}

with open(
    OUTPUT / "transformer_data_config.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        configuration,
        f,
        indent=4
    )

print("\nFINAL DATASET SUMMARY")

print(
    summary_df.round(4).to_string(index=False)
)

print("\nPARALLEL TASK 16 COMPLETE")
print("No model training performed.")
print("Study-level and image-level overlap checked.")
print("Patient-level independence remains unverified.")
print("Historical tokenizer compatibility requires verification.")
print("Historical vocabulary training provenance requires verification.")

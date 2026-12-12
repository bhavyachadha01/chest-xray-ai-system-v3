import json
import re
from collections import Counter

import pandas as pd


# ============================================================
# SETTINGS
# ============================================================

CSV_FILE = "processed/reports.csv"
VOCAB_FILE = "processed/vocab.json"

# A word must occur at least this many times
# to be included in the vocabulary.
MIN_FREQ = 3


# ============================================================
# TOKENIZER
# ============================================================

def tokenize(text):
    """
    Convert report text into lowercase word tokens.

    Example:
        "No pleural effusion."

    becomes:
        ["no", "pleural", "effusion"]
    """

    text = str(text).lower()

    # Keep letters and numbers.
    tokens = re.findall(r"[a-z0-9]+", text)

    return tokens


# ============================================================
# BUILD VOCABULARY
# ============================================================

def main():

    print("=" * 60)
    print("IU X-RAY VOCABULARY BUILDER")
    print("=" * 60)

    # --------------------------------------------------------
    # 1. Read reports.csv
    # --------------------------------------------------------

    print("\nReading:", CSV_FILE)

    df = pd.read_csv(CSV_FILE)

    print("Total rows:", len(df))

    # Make sure the report column exists
    if "report" not in df.columns:
        raise ValueError(
            "Column 'report' was not found in processed/reports.csv"
        )

    # --------------------------------------------------------
    # 2. Count all words
    # --------------------------------------------------------

    counter = Counter()

    valid_reports = 0
    total_tokens = 0

    for report in df["report"].dropna():

        tokens = tokenize(report)

        if len(tokens) == 0:
            continue

        valid_reports += 1
        total_tokens += len(tokens)

        counter.update(tokens)

    print("Valid reports:", valid_reports)
    print("Total tokens:", total_tokens)
    print("Unique raw words:", len(counter))

    # --------------------------------------------------------
    # 3. Special tokens
    # --------------------------------------------------------

    word2idx = {
        "<PAD>": 0,
        "<START>": 1,
        "<END>": 2,
        "<UNK>": 3
    }

    # --------------------------------------------------------
    # 4. Add normal vocabulary
    # --------------------------------------------------------

    for word, frequency in counter.most_common():

        if frequency >= MIN_FREQ:

            word2idx[word] = len(word2idx)

    # --------------------------------------------------------
    # 5. Save vocabulary
    # --------------------------------------------------------

    with open(VOCAB_FILE, "w", encoding="utf-8") as f:

        json.dump(
            word2idx,
            f,
            indent=2,
            ensure_ascii=False
        )

    # --------------------------------------------------------
    # 6. Print results
    # --------------------------------------------------------

    print("\n" + "=" * 60)
    print("VOCABULARY CREATED SUCCESSFULLY")
    print("=" * 60)

    print("\nMinimum frequency:", MIN_FREQ)

    print(
        "Words removed because they were too rare:",
        len(counter) - (len(word2idx) - 4)
    )

    print("Final vocabulary size:", len(word2idx))

    print("Saved to:", VOCAB_FILE)

    # --------------------------------------------------------
    # 7. Show most common words
    # --------------------------------------------------------

    print("\n20 MOST COMMON WORDS")
    print("-" * 40)

    for word, frequency in counter.most_common(20):

        print(f"{word:<20} {frequency}")

    # --------------------------------------------------------
    # 8. Show special tokens
    # --------------------------------------------------------

    print("\nSPECIAL TOKENS")
    print("-" * 40)

    print("<PAD>   =", word2idx["<PAD>"])
    print("<START> =", word2idx["<START>"])
    print("<END>   =", word2idx["<END>"])
    print("<UNK>   =", word2idx["<UNK>"])

    # --------------------------------------------------------
    # 9. Test tokenization
    # --------------------------------------------------------

    example = "No pleural effusion or pneumothorax."

    tokens = tokenize(example)

    token_ids = [
        word2idx.get(word, word2idx["<UNK>"])
        for word in tokens
    ]

    print("\nTOKENIZATION TEST")
    print("-" * 40)

    print("Text:")
    print(example)

    print("\nTokens:")
    print(tokens)

    print("\nToken IDs:")
    print(token_ids)

    print("\nDone.")


# ============================================================
# RUN PROGRAM
# ============================================================

if __name__ == "__main__":
    main()
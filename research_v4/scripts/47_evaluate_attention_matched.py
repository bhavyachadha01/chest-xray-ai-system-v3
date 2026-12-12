import argparse
import sys
from pathlib import Path
from collections import Counter

import pandas as pd
import numpy as np

from nltk.translate.bleu_score import (
    sentence_bleu,
    corpus_bleu,
    SmoothingFunction
)

# ============================================================
# PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"

sys.path.insert(
    0,
    str(SRC)
)

from generate_attention_caption import generate_report

DATA = ROOT / "research_v4/caption/data"

OUTPUT = (
    ROOT /
    "research_v4/results/caption_comparison"
)

OUTPUT.mkdir(
    parents=True,
    exist_ok=True
)

# ============================================================
# ARGUMENTS
# ============================================================

parser = argparse.ArgumentParser()

parser.add_argument(
    "--split",
    choices=["val", "test"],
    default="val"
)

parser.add_argument(
    "--limit",
    type=int,
    default=None
)

args = parser.parse_args()

# ============================================================
# TOKENIZATION
# ============================================================

import re

def tokenize(text):

    return re.findall(
        r"<unk>|[a-z0-9]+",
        str(text).lower()
    )


# ============================================================
# ROUGE-L
# ============================================================

def rouge_l(reference, prediction):

    if not reference or not prediction:
        return 0.0

    dp = [0] * (
        len(prediction) + 1
    )

    for word in reference:

        previous = 0

        for j, other in enumerate(
            prediction,
            1
        ):

            saved = dp[j]

            if word == other:

                dp[j] = (
                    previous + 1
                )

            else:

                dp[j] = max(
                    dp[j],
                    dp[j - 1]
                )

            previous = saved

    lcs = dp[-1]

    precision = (
        lcs / len(prediction)
    )

    recall = (
        lcs / len(reference)
    )

    if precision + recall == 0:
        return 0.0

    return (
        2
        * precision
        * recall
        / (precision + recall)
    )


# ============================================================
# BLEU
# ============================================================

SMOOTH = (
    SmoothingFunction().method1
)

WEIGHTS = {
    "bleu1":
        (1, 0, 0, 0),

    "bleu2":
        (0.5, 0.5, 0, 0),

    "bleu3":
        (1/3, 1/3, 1/3, 0),

    "bleu4":
        (0.25, 0.25, 0.25, 0.25)
}


# ============================================================
# MAIN
# ============================================================

def main():

    path = (
        DATA /
        f"transformer_{args.split}.csv"
    )

    if not path.exists():
        raise FileNotFoundError(path)

    df = pd.read_csv(path)

    if args.limit is not None:

        if args.limit < 1:
            raise ValueError(
                "--limit must be >= 1"
            )

        df = df.head(
            args.limit
        ).copy()

    print("=" * 80)
    print(
        "ATTENTION-LSTM MATCHED EVALUATION"
    )
    print("=" * 80)

    print("Split:", args.split)
    print("Images:", len(df))

    results = []

    corpus_references = []
    corpus_predictions = []

    for number, row in enumerate(
        df.itertuples(index=False),
        1
    ):

        image_id = str(
            row.image_id
        )

        image_path = Path(
            str(row.image_path)
        )

        if not image_path.is_absolute():
            image_path = (
                ROOT / image_path
            )

        if not image_path.exists():

            print(
                "Missing image:",
                image_id
            )

            continue

        reference_text = str(
            row.impression
        )

        # --------------------------------------------
        # ATTENTION-LSTM GENERATION
        # --------------------------------------------

        prediction = generate_report(
            str(image_path)
        )

        if prediction is None:
            prediction = ""

        prediction = str(
            prediction
        ).strip()

        reference_tokens = tokenize(
            reference_text
        )

        prediction_tokens = tokenize(
            prediction
        )

        corpus_references.append(
            [reference_tokens]
        )

        corpus_predictions.append(
            prediction_tokens
        )

        metrics = {}

        for name, weights in (
            WEIGHTS.items()
        ):

            if (
                reference_tokens
                and prediction_tokens
            ):

                metrics[name] = (
                    sentence_bleu(
                        [reference_tokens],
                        prediction_tokens,
                        weights=weights,
                        smoothing_function=SMOOTH
                    )
                )

            else:

                metrics[name] = 0.0

        rouge = rouge_l(
            reference_tokens,
            prediction_tokens
        )

        results.append({
            "image_id":
                image_id,

            "report_file":
                str(row.report_file),

            "actual_impression":
                reference_text,

            "generated_impression":
                prediction,

            **metrics,

            "rouge_l":
                rouge,

            "generated_token_count":
                len(prediction_tokens)
        })

        if (
            number == 1
            or number % 25 == 0
            or number == len(df)
        ):

            print(
                f"[{number}/{len(df)}] "
                f"{image_id}"
            )

    # ========================================================
    # SAVE
    # ========================================================

    if not results:
        raise RuntimeError(
            "No images were evaluated."
        )

    result_df = pd.DataFrame(
        results
    )

    prefix = (
        f"attention_lstm_"
        f"{args.split}"
    )

    if args.limit is not None:

        prefix += (
            f"_limit{args.limit}"
        )

    prediction_path = (
        OUTPUT /
        f"{prefix}_predictions.csv"
    )

    result_df.to_csv(
        prediction_path,
        index=False
    )

    # ========================================================
    # SUMMARY
    # ========================================================

    generated = (
        result_df[
            "generated_impression"
        ]
        .fillna("")
        .astype(str)
    )

    counts = Counter(
        generated
    )

    unique_captions = len(
        counts
    )

    dominant_count = (
        counts.most_common(1)[0][1]
        if counts
        else 0
    )

    n = len(result_df)

    summary = {
        "model":
            "DenseNet121 + Attention-LSTM",

        "split":
            args.split,

        "images":
            n,

        "unique_captions":
            unique_captions,

        "caption_diversity":
            (
                unique_captions / n
                if n else 0
            ),

        "dominant_caption_fraction":
            (
                dominant_count / n
                if n else 0
            ),

        "mean_generated_tokens":
            float(
                result_df[
                    "generated_token_count"
                ].mean()
            ),

        "sentence_bleu1":
            float(
                result_df["bleu1"].mean()
            ),

        "sentence_bleu2":
            float(
                result_df["bleu2"].mean()
            ),

        "sentence_bleu3":
            float(
                result_df["bleu3"].mean()
            ),

        "sentence_bleu4":
            float(
                result_df["bleu4"].mean()
            ),

        "rouge_l":
            float(
                result_df["rouge_l"].mean()
            )
    }

    # Corpus BLEU
    for name, weights in (
        WEIGHTS.items()
    ):

        summary[
            f"corpus_{name}"
        ] = float(
            corpus_bleu(
                corpus_references,
                corpus_predictions,
                weights=weights,
                smoothing_function=SMOOTH
            )
        )

    summary_df = pd.DataFrame(
        [summary]
    )

    summary_path = (
        OUTPUT /
        f"{prefix}_summary.csv"
    )

    summary_df.to_csv(
        summary_path,
        index=False
    )

    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)

    for key, value in (
        summary.items()
    ):
        print(
            f"{key}: {value}"
        )

    print("\nSaved:")
    print(prediction_path)
    print(summary_path)

    print(
        "\nATTENTION-LSTM EVALUATION COMPLETE"
    )


if __name__ == "__main__":
    main()

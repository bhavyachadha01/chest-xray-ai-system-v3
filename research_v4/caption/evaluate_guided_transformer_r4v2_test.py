import argparse
import re
import time
from pathlib import Path

import pandas as pd
import numpy as np

from nltk.translate.bleu_score import (
    sentence_bleu,
    corpus_bleu,
    SmoothingFunction
)

from generate_transformer_r4v2 import TransformerInference

ROOT = Path(__file__).resolve().parents[2]

DATA = ROOT / "research_v4/caption/data"

OUTPUT = ROOT / "research_v4/results/caption"

OUTPUT.mkdir(parents=True, exist_ok=True)

CLASSES = [
    "atelectasis",
    "cardiomegaly",
    "emphysema",
    "opacity",
    "pneumothorax",
    "pleural_effusion",
    "nodule",
    "scarring"
]

parser = argparse.ArgumentParser()

parser.add_argument("--checkpoint", required=True)

parser.add_argument(
    "--split",
    choices=["val", "test"],
    default="val"
)

parser.add_argument("--threads", type=int, default=8)

args = parser.parse_args()

RUN = Path(args.checkpoint).stem

PREFIX = f"{RUN}_{args.split}"

SMOOTH = SmoothingFunction().method1

WEIGHTS = {
    "bleu1": (1, 0, 0, 0),
    "bleu2": (0.5, 0.5, 0, 0),
    "bleu3": (1/3, 1/3, 1/3, 0),
    "bleu4": (0.25, 0.25, 0.25, 0.25)
}

NORMAL_PATTERN = (
    r"\bno acute cardiopulmonary\b"
    r"|\bno active disease\b"
    r"|\bnormal chest\b"
    r"|\bno acute findings\b"
    r"|\bno acute abnormalit"
)


def tokenize(text):

    return re.findall(
        r"<unk>|[a-z0-9]+",
        str(text).lower()
    )


def rouge_l(reference, prediction):

    if not reference or not prediction:
        return 0.0

    dp = [0] * (len(prediction) + 1)

    for word in reference:

        previous = 0

        for j, other in enumerate(prediction, 1):

            saved = dp[j]

            if word == other:
                dp[j] = previous + 1
            else:
                dp[j] = max(dp[j], dp[j-1])

            previous = saved

    lcs = dp[-1]

    precision = lcs / len(prediction)
    recall = lcs / len(reference)

    if precision + recall == 0:
        return 0.0

    return (
        2 * precision * recall
        / (precision + recall)
    )


def main():

    if args.split != "test":
        raise ValueError(
            "This frozen evaluator is test-only."
        )

    df = pd.read_csv(
        ROOT /
        "research_v4/caption/guided_v2/"
        "guided_transformer_test_available735.csv"
    )

    inference = TransformerInference(
        args.checkpoint,
        args.threads
    )

    if not inference.guided:
        raise ValueError(
            "Expected a guided Transformer checkpoint."
        )

    if len(df) != 735:
        raise ValueError(
            f"Expected 735 available test images, got {len(df)}"
        )

    print("=" * 65)
    print("GUIDED TRANSFORMER CAPTION EVALUATION")
    print("=" * 65)

    print("Split:", args.split)
    print("Images:", len(df))
    print("Model:", RUN)

    rows = []
    references = []
    predictions = []

    start = time.time()

    for index, row in enumerate(
        df.itertuples(),
        start=1
    ):

        image_path = ROOT / row.image_path

        actual = str(row.impression)

        finding_scores = np.array([
            getattr(row, f"{disease}_score")
            for disease in CLASSES
        ], dtype=np.float32)

        finding_support = np.array([
            getattr(row, f"{disease}_support")
            for disease in CLASSES
        ], dtype=np.float32)

        if not np.isfinite(finding_scores).all():
            raise ValueError(
                f"Invalid scores for {row.image_id}"
            )

        if not np.isin(
            finding_support,
            [0, 1]
        ).all():
            raise ValueError(
                f"Invalid support mask for {row.image_id}"
            )

        generated = inference.generate_report(
            image_path,
            finding_scores=finding_scores,
            finding_support=finding_support
        )

        reference = tokenize(actual)
        prediction = tokenize(generated)

        references.append([reference])
        predictions.append(prediction)

        result = {
            "image_id": row.image_id,
            "report_file": row.report_file,
            "actual_impression": actual,
            "generated_impression": generated,
            "generated_tokens": len(prediction),
            "empty_caption": not bool(prediction),
            "normality_phrase_generated": bool(
                re.search(
                    NORMAL_PATTERN,
                    generated,
                    flags=re.IGNORECASE
                )
            )
        }

        for metric, weights in WEIGHTS.items():

            result[metric] = sentence_bleu(
                [reference],
                prediction,
                weights=weights,
                smoothing_function=SMOOTH
            ) if prediction else 0.0

        result["rouge_l"] = rouge_l(
            reference,
            prediction
        )

        rows.append(result)

        if index % 25 == 0:

            print(
                f"Processed {index}/{len(df)} "
                f"| {(time.time()-start)/60:.1f} min",
                flush=True
            )

            pd.DataFrame(rows).to_csv(
                OUTPUT / f"{PREFIX}_partial.csv",
                index=False
            )

    results = pd.DataFrame(rows)

    results.to_csv(
        OUTPUT / f"{PREFIX}_predictions.csv",
        index=False
    )

    frequencies = results[
        "generated_impression"
    ].value_counts()

    summary = {
        "model": RUN,
        "split": args.split,
        "evaluated_images": len(results),
        "evaluated_studies": (
            results["report_file"].nunique()
        ),
        "unique_captions": (
            results["generated_impression"].nunique()
        ),
        "caption_diversity": (
            results["generated_impression"].nunique()
            / len(results)
        ),
        "dominant_caption_fraction": (
            frequencies.iloc[0] / len(results)
        ),
        "empty_captions": int(
            results["empty_caption"].sum()
        ),
        "mean_generated_tokens": (
            results["generated_tokens"].mean()
        )
    }

    for metric, weights in WEIGHTS.items():

        summary[f"mean_sentence_{metric}"] = (
            results[metric].mean()
        )

        summary[f"corpus_{metric}"] = corpus_bleu(
            references,
            predictions,
            weights=weights,
            smoothing_function=SMOOTH
        )

    summary["mean_rouge_l"] = (
        results["rouge_l"].mean()
    )

    # ========================================================
    # POTENTIAL FALSE-NORMAL ANALYSIS
    # ========================================================

    label_path = (
        ROOT / f"processed/classifier_{args.split}.csv"
    )

    if label_path.exists():

        labels = pd.read_csv(label_path)

        matched = results.merge(
            labels[["image_id"] + CLASSES],
            on="image_id",
            how="inner",
            validate="one_to_one"
        )

        abnormal = matched[CLASSES].sum(axis=1) > 0

        potential_errors = (
            abnormal
            & matched["normality_phrase_generated"]
        )

        summary["matched_label_images"] = len(matched)

        summary["abnormal_labelled_images"] = int(
            abnormal.sum()
        )

        summary["potential_false_normal_captions"] = int(
            potential_errors.sum()
        )

        summary["potential_false_normal_rate"] = (
            potential_errors.sum() / abnormal.sum()
            if abnormal.sum() else np.nan
        )

        matched[potential_errors].to_csv(
            OUTPUT / f"{PREFIX}_false_normal_review.csv",
            index=False
        )

    pd.DataFrame([summary]).to_csv(
        OUTPUT / f"{PREFIX}_summary.csv",
        index=False
    )

    frequencies.to_csv(
        OUTPUT / f"{PREFIX}_caption_frequencies.csv"
    )

    print("\nFINAL CAPTION EVALUATION")

    for key, value in summary.items():
        print(f"{key:40s}: {value}")

    print("\nMOST FREQUENT CAPTIONS")
    print(frequencies.head(10).to_string())

    print("\nEVALUATION COMPLETE")
    print("Results:", OUTPUT)

    print("\nLIMITATIONS:")
    print("BLEU and ROUGE measure lexical similarity.")
    print("Normality phrases can coexist with chronic findings.")
    print("Potential false-normal cases require review.")
    print("Historical metric implementation must be matched.")
    print("Incomplete annotations remain a limitation.")


if __name__ == "__main__":
    main()



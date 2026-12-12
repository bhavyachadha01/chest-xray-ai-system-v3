from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path("research_v4/results")
COMP = ROOT / "caption_comparison"
CAP = ROOT / "caption"

models = {
    "R1_Baseline_LSTM": (
        COMP / "baseline_lstm_val_predictions.csv",
        COMP / "baseline_lstm_val_summary.csv"
    ),
    "R2_Attention_LSTM": (
        COMP / "attention_lstm_val_predictions.csv",
        COMP / "attention_lstm_val_summary.csv"
    ),
    "R3_Independent_Transformer": (
        CAP / "densenet_transformer_seed42_ep5_val_predictions.csv",
        CAP / "densenet_transformer_seed42_ep5_val_summary.csv"
    ),
    "R4_Guided_Transformer": (
        CAP / "densenet_guided_transformer_seed42_ep5_val_predictions.csv",
        CAP / "densenet_guided_transformer_seed42_ep5_val_summary.csv"
    )
}

preds = {}
rows = []

print("=" * 90)
print("FINAL MATCHED R1/R2/R3/R4 CAPTION COMPARISON")
print("=" * 90)

for name, (pred_path, summary_path) in models.items():

    if not pred_path.exists():
        raise FileNotFoundError(pred_path)

    if not summary_path.exists():
        raise FileNotFoundError(summary_path)

    pred = pd.read_csv(pred_path)
    summary = pd.read_csv(summary_path).iloc[0]

    if len(pred) != 732:
        raise ValueError(
            f"{name}: expected 732 images, got {len(pred)}"
        )

    if pred["image_id"].duplicated().any():
        raise ValueError(
            f"{name}: duplicate image IDs"
        )

    preds[name] = pred

    def value(*names):
        for key in names:
            if key in summary.index:
                return summary[key]
        return np.nan

    rows.append({
        "model": name,
        "images": len(pred),
        "studies": pred["report_file"].nunique(),
        "unique_captions": int(
            value("unique_captions")
        ),
        "caption_diversity": float(
            value("caption_diversity")
        ),
        "dominant_caption_fraction": float(
            value("dominant_caption_fraction")
        ),
        "mean_generated_tokens": float(
            value("mean_generated_tokens")
        ),
        "BLEU1": float(
            value(
                "sentence_bleu1",
                "mean_sentence_bleu1"
            )
        ),
        "BLEU2": float(
            value(
                "sentence_bleu2",
                "mean_sentence_bleu2"
            )
        ),
        "BLEU3": float(
            value(
                "sentence_bleu3",
                "mean_sentence_bleu3"
            )
        ),
        "BLEU4": float(
            value(
                "sentence_bleu4",
                "mean_sentence_bleu4"
            )
        ),
        "corpus_BLEU4": float(
            value("corpus_bleu4")
        ),
        "ROUGE_L": float(
            value(
                "rouge_l",
                "mean_rouge_l"
            )
        ),
        "potential_false_normal_captions": value(
            "potential_false_normal_captions"
        ),
        "potential_false_normal_rate": value(
            "potential_false_normal_rate"
        )
    })

# Exact matched population verification
reference = preds["R1_Baseline_LSTM"]

for name, pred in preds.items():

    for column in [
        "image_id",
        "report_file"
    ]:

        if not np.array_equal(
            reference[column]
            .astype(str)
            .to_numpy(),

            pred[column]
            .astype(str)
            .to_numpy()
        ):
            raise ValueError(
                f"Population/order mismatch: "
                f"{name}, {column}"
            )

    print(
        f"{name}: MATCHED POPULATION PASS"
    )

table = pd.DataFrame(rows)

output = (
    COMP /
    "final_R1_R2_R3_R4_validation_comparison.csv"
)

table.to_csv(
    output,
    index=False
)

print("\n" + "=" * 90)
print("FINAL COMPARISON")
print("=" * 90)

print(
    table.to_string(index=False)
)

# R3 vs R4 focused ablation
r3 = table[
    table["model"]
    == "R3_Independent_Transformer"
].iloc[0]

r4 = table[
    table["model"]
    == "R4_Guided_Transformer"
].iloc[0]

ablation = pd.DataFrame([{
    "comparison":
        "R4_Guided_minus_R3_Independent",

    "delta_unique_captions":
        r4["unique_captions"]
        - r3["unique_captions"],

    "delta_caption_diversity":
        r4["caption_diversity"]
        - r3["caption_diversity"],

    "delta_dominant_caption_fraction":
        r4["dominant_caption_fraction"]
        - r3["dominant_caption_fraction"],

    "delta_BLEU4":
        r4["BLEU4"]
        - r3["BLEU4"],

    "delta_corpus_BLEU4":
        r4["corpus_BLEU4"]
        - r3["corpus_BLEU4"],

    "delta_ROUGE_L":
        r4["ROUGE_L"]
        - r3["ROUGE_L"],

    "delta_false_normal_rate":
        r4["potential_false_normal_rate"]
        - r3["potential_false_normal_rate"]
}])

ablation_path = (
    COMP /
    "R3_vs_R4_guidance_ablation.csv"
)

ablation.to_csv(
    ablation_path,
    index=False
)

print("\n" + "=" * 90)
print("R3 vs R4 GUIDANCE ABLATION")
print("=" * 90)

print(
    ablation.to_string(index=False)
)

print("\nSaved:")
print(output)
print(ablation_path)

print("\nTest set was NOT accessed.")
print("All four models use the same 732 validation images.")
print("Potential false-normal classification remains heuristic.")

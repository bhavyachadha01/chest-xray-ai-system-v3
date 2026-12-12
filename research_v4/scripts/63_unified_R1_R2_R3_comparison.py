from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path("research_v4/results")
COMP = ROOT / "caption_comparison"
TRANS = ROOT / "caption"

models = {
    "R1_Baseline_LSTM": {
        "pred": COMP / "baseline_lstm_val_predictions.csv",
        "summary": COMP / "baseline_lstm_val_summary.csv"
    },
    "R2_Attention_LSTM": {
        "pred": COMP / "attention_lstm_val_predictions.csv",
        "summary": COMP / "attention_lstm_val_summary.csv"
    },
    "R3_Independent_Transformer": {
        "pred": COMP / "transformer_val_predictions.csv",
        "summary": TRANS / "densenet_transformer_seed42_ep5_val_summary.csv"
    }
}

print("=" * 85)
print("TASK 24F — UNIFIED R1/R2/R3 CAPTION COMPARISON")
print("=" * 85)

predictions = {}
summaries = {}

# ------------------------------------------------------------
# Load and validate all prediction populations
# ------------------------------------------------------------

for name, paths in models.items():

    if not paths["pred"].exists():
        raise FileNotFoundError(paths["pred"])

    if not paths["summary"].exists():
        raise FileNotFoundError(paths["summary"])

    pred = pd.read_csv(paths["pred"])
    summary = pd.read_csv(paths["summary"])

    if len(summary) != 1:
        raise ValueError(f"Unexpected summary rows: {name}")

    required = ["image_id", "report_file",
                "actual_impression", "generated_impression"]

    missing = [c for c in required if c not in pred.columns]

    if missing:
        raise ValueError(f"{name}: missing {missing}")

    if pred["image_id"].duplicated().any():
        raise ValueError(f"{name}: duplicate image IDs")

    predictions[name] = pred
    summaries[name] = summary.iloc[0]

    print(f"{name}: {len(pred)} predictions loaded")

# ------------------------------------------------------------
# Exact image and study alignment
# ------------------------------------------------------------

reference = predictions["R1_Baseline_LSTM"]

for name, pred in predictions.items():

    if len(pred) != 732:
        raise ValueError(
            f"{name}: expected 732 images, got {len(pred)}"
        )

    for column in ["image_id", "report_file"]:

        if not np.array_equal(
            reference[column].astype(str).to_numpy(),
            pred[column].astype(str).to_numpy()
        ):
            raise ValueError(
                f"Population/order mismatch: {name}, {column}"
            )

    print(f"{name}: exact population alignment PASS")

# ------------------------------------------------------------
# Normalize summary fields
# ------------------------------------------------------------

rows = []

for name, summary in summaries.items():

    is_transformer = (
        name == "R3_Independent_Transformer"
    )

    def get_value(*keys):
        for key in keys:
            if key in summary.index:
                return summary[key]
        return np.nan

    rows.append({
        "model": name,
        "images": int(get_value("images", "evaluated_images")),
        "studies": (
            int(get_value("evaluated_studies"))
            if pd.notna(get_value("evaluated_studies"))
            else reference["report_file"].nunique()
        ),
        "unique_captions": int(get_value("unique_captions")),
        "caption_diversity": float(get_value("caption_diversity")),
        "dominant_caption_fraction": float(
            get_value("dominant_caption_fraction")
        ),
        "mean_generated_tokens": float(
            get_value("mean_generated_tokens",
                      "mean_generated_tokens")
        ),
        "BLEU1": float(get_value("sentence_bleu1", "mean_sentence_bleu1")),
        "BLEU2": float(get_value("sentence_bleu2", "mean_sentence_bleu2")),
        "BLEU3": float(get_value("sentence_bleu3", "mean_sentence_bleu3")),
        "BLEU4": float(get_value("sentence_bleu4", "mean_sentence_bleu4")),
        "ROUGE_L": float(get_value("rouge_l", "mean_rouge_l")),
        "potential_false_normal_captions": (
            int(get_value("potential_false_normal_captions"))
            if is_transformer else np.nan
        ),
        "potential_false_normal_rate": (
            float(get_value("potential_false_normal_rate"))
            if is_transformer else np.nan
        )
    })

table = pd.DataFrame(rows)

output = COMP / "unified_R1_R2_R3_validation_comparison.csv"

table.to_csv(output, index=False)

# ------------------------------------------------------------
# Save common-population manifest
# ------------------------------------------------------------

manifest = reference[
    ["image_id", "report_file"]
].copy()

manifest.to_csv(
    COMP / "R1_R2_R3_matched_validation_population.csv",
    index=False
)

print("\n" + "=" * 85)
print("FINAL MATCHED COMPARISON")
print("=" * 85)

print(table.to_string(index=False))

print("\nMatched images:", len(reference))
print("Matched studies:", reference["report_file"].nunique())

print("\nSaved:")
print(output)

print("\nIMPORTANT:")
print("All three models evaluated on identical validation images.")
print("Test set was not accessed.")
print("Transformer potential false-normal rate is heuristic.")
print("Historical models' false-normal rates are not supplied here.")
print("TASK 24F COMPLETE")

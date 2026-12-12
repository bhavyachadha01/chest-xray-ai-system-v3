from pathlib import Path
import json
import pandas as pd

ROOT = Path("research_v4")
OUT = ROOT / "results/clinical_caption"

OUT.mkdir(parents=True, exist_ok=True)

print("=" * 80)
print("TASK 23A — CLINICAL CAPTION EVALUATION PREPARATION")
print("=" * 80)

models = [
    {
        "model_id": "R1",
        "model": "DenseNet121 + LSTM",
        "prediction_file":
            "research_v4/results/caption_comparison/"
            "baseline_lstm_val_predictions.csv",
        "status": "FULL_EVALUATION_PENDING"
    },
    {
        "model_id": "R2",
        "model": "DenseNet121 + Attention-LSTM",
        "prediction_file":
            "research_v4/results/caption_comparison/"
            "attention_lstm_val_predictions.csv",
        "status": "FULL_EVALUATION_PENDING"
    },
    {
        "model_id": "R3",
        "model": "DenseNet121 + Transformer",
        "prediction_file":
            "research_v4/results/caption_comparison/"
            "transformer_val_predictions.csv",
        "status": "TRAINING_PENDING"
    },
    {
        "model_id": "R4",
        "model": "Classifier-guided Transformer",
        "prediction_file":
            "research_v4/results/caption_comparison/"
            "guided_transformer_val_predictions.csv",
        "status": "GUIDANCE_PENDING"
    }
]

df = pd.DataFrame(models)

for index, row in df.iterrows():

    path = Path(row["prediction_file"])

    df.loc[
        index,
        "prediction_file_exists"
    ] = path.exists()

df.to_csv(
    OUT / "clinical_evaluation_manifest.csv",
    index=False
)

protocol = {
    "evaluation_population":
        "Identical matched validation images required",

    "alignment_key":
        "image_id",

    "required_columns": [
        "image_id",
        "actual_impression",
        "generated_impression"
    ],

    "methods": {
        "rule_based": {
            "status": "historical_subset_completed",
            "clinical_validation": False
        },

        "CheXbert": {
            "status": "not_installed_or_executed",
            "purpose":
                "Clinical finding agreement screening"
        },

        "RadGraph": {
            "status": "not_installed_or_executed",
            "purpose":
                "Entity/relation based clinical comparison"
        }
    },

    "important_rules": [
        "Do not treat BLEU or ROUGE as clinical correctness.",
        "Do not treat rule-based lexical screening as radiologist validation.",
        "Compare models on identical image populations.",
        "Do not use test results for model selection.",
        "Preserve uncertain and negated findings where supported."
    ],

    "radiologist_review":
        "desirable_if_available"
}

with open(
    OUT / "clinical_evaluation_protocol.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        protocol,
        f,
        indent=2
    )

print("\nMODEL READINESS")
print("-" * 80)

print(
    df[
        [
            "model_id",
            "model",
            "status",
            "prediction_file_exists"
        ]
    ].to_string(index=False)
)

print("\nCLINICAL METHODS")
print("-" * 80)

for method, info in protocol["methods"].items():

    print(
        f"{method}: {info['status']}"
    )

print("\nSaved:")
print(
    OUT / "clinical_evaluation_manifest.csv"
)
print(
    OUT / "clinical_evaluation_protocol.json"
)

print("\nTASK 23A COMPLETE")
print("No package was installed.")
print("No clinical model was executed.")
print("No caption inference was performed.")
print("No training was started.")

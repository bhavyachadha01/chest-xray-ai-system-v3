from pathlib import Path
import pandas as pd

path = Path(
    "research_v4/results/research_evidence_registry.csv"
)

df = pd.read_csv(path)

new_rows = pd.DataFrame([
    {
        "task": "24A",
        "experiment": "Historical caption artifact audit",
        "status": "COMPLETE",
        "result":
            "100 baseline predictions; 1 unique caption; complete collapse on evaluated subset",
        "limitation":
            "Evaluation covers only 100 images from historical subset"
    },
    {
        "task": "24B",
        "experiment": "Historical caption checkpoint audit",
        "status": "COMPLETE",
        "result":
            "best_model.pth = non-attention LSTM; best_attention_model.pth = Attention-LSTM",
        "limitation":
            "Checkpoint architecture identification does not itself establish clinical performance"
    },
    {
        "task": "24C",
        "experiment": "Historical caption provenance trace",
        "status": "COMPLETE",
        "result":
            "Historical test_predictions.csv traced to baseline evaluate_model.py / best_model.pth pipeline",
        "limitation":
            "Collapse conclusion remains restricted to the evaluated 100-image subset"
    },
    {
        "task": "R2-EVAL",
        "experiment": "Attention-LSTM matched evaluation",
        "status": "PENDING",
        "result": "",
        "limitation":
            "Must evaluate on identical image population before comparison"
    },
    {
        "task": "R3-TRAIN",
        "experiment": "Independent Transformer training",
        "status": "BLOCKED",
        "result":
            "Architecture/data/inference/evaluation exist; train_transformer.py missing",
        "limitation":
            "Training script must be reconstructed and verified before training"
    }
])

# Avoid duplicate task entries if script is rerun.
df = df[
    ~df["task"].astype(str).isin(
        new_rows["task"].astype(str)
    )
]

df = pd.concat(
    [df, new_rows],
    ignore_index=True
)

df.to_csv(
    path,
    index=False
)

print("=" * 90)
print("UPDATED RESEARCH EVIDENCE REGISTRY")
print("=" * 90)

print(
    df[
        [
            "task",
            "experiment",
            "status",
            "result"
        ]
    ].to_string(index=False)
)

print("\nSaved:", path)

print("\nSTATUS COUNTS")
print(
    df["status"]
    .value_counts()
    .to_string()
)

print("\nTASK 25B COMPLETE")
print("No model training was started.")
print("No checkpoint was modified.")

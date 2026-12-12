from pathlib import Path
import pandas as pd

PATH = Path(
    "research_v4/results/research_evidence_registry.csv"
)

if not PATH.exists():
    raise FileNotFoundError(PATH)

df = pd.read_csv(PATH)

updates = [
    {
        "task": "R3-CODE",
        "experiment": "Independent Transformer implementation",
        "status": "COMPLETE",
        "result":
            "Training script reconstructed; syntax and one-sample forward/loss smoke test passed",
        "limitation":
            "Transformer has not been trained; no performance result exists"
    },
    {
        "task": "21.5D",
        "experiment": "OOF prediction merger and validator",
        "status": "PREPARED",
        "result":
            "Merger validates 3257 expected images across five OOF folds",
        "limitation":
            "Five real OOF prediction files do not exist yet"
    },
    {
        "task": "21.6A-C",
        "experiment": "Guided Transformer data infrastructure",
        "status": "PREPARED",
        "result":
            "Train/val/test guidance skeletons and final guided-data builder prepared",
        "limitation":
            "Blocked until genuine classifier guidance is generated"
    },
    {
        "task": "24D",
        "experiment": "Controlled caption comparison protocol",
        "status": "COMPLETE",
        "result":
            "R1/R2/R3/R4 matched comparison framework prepared",
        "limitation":
            "Full matched model outputs still pending"
    },
    {
        "task": "R1-EVAL",
        "experiment": "Baseline LSTM matched evaluator",
        "status": "PREPARED",
        "result":
            "One-image validation smoke test passed",
        "limitation":
            "Full matched validation evaluation not yet run"
    },
    {
        "task": "R2-EVAL",
        "experiment": "Attention-LSTM matched evaluator",
        "status": "PREPARED",
        "result":
            "One-image validation smoke test passed",
        "limitation":
            "Full matched validation evaluation not yet run"
    },
    {
        "task": "22A",
        "experiment": "External validation readiness",
        "status": "PREPARED",
        "result":
            "NIH mapping available for 6/8 findings",
        "limitation":
            "External dataset absent; opacity and scarring have no direct NIH equivalents"
    },
    {
        "task": "23A",
        "experiment": "Clinical caption evaluation protocol",
        "status": "PREPARED",
        "result":
            "CheXbert/RadGraph evaluation contract and manifest prepared",
        "limitation":
            "CheXbert and RadGraph have not been installed or executed"
    }
]

update_df = pd.DataFrame(updates)

# Replace existing rows with same task ID.
df = df[
    ~df["task"]
    .astype(str)
    .isin(
        update_df["task"].astype(str)
    )
]

df = pd.concat(
    [df, update_df],
    ignore_index=True
)

df.to_csv(
    PATH,
    index=False
)

print("=" * 100)
print("MASTER RESEARCH STATUS")
print("=" * 100)

print(
    df[
        [
            "task",
            "experiment",
            "status"
        ]
    ].to_string(index=False)
)

print("\nSTATUS COUNTS")
print("-" * 40)

print(
    df["status"]
    .value_counts()
    .to_string()
)

print("\nSaved:")
print(PATH)

print("\nNo training was started in Terminal 2.")
print("No research results were invented.")
print("TASK 25C COMPLETE")

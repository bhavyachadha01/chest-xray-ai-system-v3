from pathlib import Path
import pandas as pd
from datetime import datetime

OUT = Path("research_v4/results")
OUT.mkdir(parents=True, exist_ok=True)

rows = [
    {
        "task": "21.3",
        "experiment": "Aligned annotation recovery",
        "status": "COMPLETE",
        "result": "3257 train / 411 val / 388 test annotated images",
        "limitation": "Annotations incomplete; all-zero does not prove clinical normality"
    },
    {
        "task": "21.4",
        "experiment": "Aligned classifier preparation",
        "status": "COMPLETE",
        "result": "1678 train / 216 val / 203 test studies",
        "limitation": "Patient-level independence unverified"
    },
    {
        "task": "21.5A",
        "experiment": "Study-grouped OOF folds",
        "status": "COMPLETE",
        "result": "5 folds; 3257/3257 images assigned exactly once",
        "limitation": "Fold 3 has zero held-out pneumothorax positives"
    },
    {
        "task": "21.5B",
        "experiment": "OOF leakage audit",
        "status": "COMPLETE",
        "result": "0 image overlap; 0 report_file overlap",
        "limitation": "report_file is a study identifier, not verified patient ID"
    },
    {
        "task": "21.5C",
        "experiment": "OOF classifier training/prediction",
        "status": "PENDING",
        "result": "",
        "limitation": "Do not run while Terminal 1 is training"
    },
    {
        "task": "21.6",
        "experiment": "Classifier-guided Transformer",
        "status": "PENDING",
        "result": "",
        "limitation": "Must use predicted guidance, never ground-truth labels as inference guidance"
    },
    {
        "task": "22",
        "experiment": "External validation",
        "status": "PENDING",
        "result": "",
        "limitation": "External dataset not yet evaluated"
    },
    {
        "task": "23",
        "experiment": "CheXbert / RadGraph evaluation",
        "status": "PENDING",
        "result": "",
        "limitation": "Not yet installed/executed"
    },
    {
        "task": "24",
        "experiment": "Unified caption comparison",
        "status": "PENDING",
        "result": "",
        "limitation": "Models must be compared on identical images"
    },
    {
        "task": "V4-C2",
        "experiment": "DenseNet121 focal loss",
        "status": "RUNNING",
        "result": "Terminal 1",
        "limitation": "Final performance not available; do not invent results"
    }
]

df = pd.DataFrame(rows)

path = OUT / "research_evidence_registry.csv"
df.to_csv(path, index=False)

print("=" * 90)
print("RESEARCH EVIDENCE REGISTRY")
print("=" * 90)
print(df.to_string(index=False))

print("\nSaved:")
print(path)

print("\nCompleted:", (df["status"] == "COMPLETE").sum())
print("Pending:", (df["status"] == "PENDING").sum())
print("Running:", (df["status"] == "RUNNING").sum())

print("\nIMPORTANT")
print("No training was started.")
print("No existing dataset or checkpoint was modified.")
print("No research result was invented.")
print("\nTASK 25A COMPLETE")

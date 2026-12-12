from pathlib import Path
import pandas as pd

path = Path(
    "research_v4/results/research_evidence_registry.csv"
)

df = pd.read_csv(path)

task = "V4-STAT1"

row = {
    "task": task,
    "experiment":
        "Focal vs Weighted BCE paired study-level bootstrap",
    "status": "COMPLETE",
    "result":
        "Macro AP delta +0.0276, 95% CI [0.0067, 0.0533], p=0.008; "
        "Macro AUROC delta +0.0177, 95% CI [-0.0025, 0.0328], p=0.080",
    "limitation":
        "Validation only; report_file used as resampling unit; "
        "patient-level independence unverified"
}

df = df[
    df["task"].astype(str) != task
]

df = pd.concat(
    [df, pd.DataFrame([row])],
    ignore_index=True
)

df.to_csv(
    path,
    index=False
)

print("V4-STAT1 RECORDED")
print()
print(row["result"])
print()
print("Test set was not accessed.")

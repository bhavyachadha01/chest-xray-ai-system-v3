from pathlib import Path
import pandas as pd

path = Path("research_v4/results/research_evidence_registry.csv")
df = pd.read_csv(path)

task = "V4-STAT1"

row = {
    "task": task,
    "experiment": "Focal vs Weighted BCE paired study-level bootstrap",
    "status": "COMPLETE",
    "result": (
        "FINAL: Macro AP focal=0.277294, weighted_bce=0.283208, "
        "delta=-0.006846, 95% CI [-0.025551, 0.013533], p=0.457; "
        "Macro AUROC focal=0.761264, weighted_bce=0.772988, "
        "delta=-0.013479, 95% CI [-0.032170, 0.006830], p=0.206"
    ),
    "limitation": (
        "Validation only; report_file used as study-level resampling unit; "
        "patient-level independence unverified"
    )
}

df = df[df["task"].astype(str) != task]

df = pd.concat(
    [df, pd.DataFrame([row])],
    ignore_index=True
)

df.to_csv(path, index=False)

print("FINAL V4-STAT1 RESULT RECORDED")
print(row["result"])
print("Test set was not accessed.")

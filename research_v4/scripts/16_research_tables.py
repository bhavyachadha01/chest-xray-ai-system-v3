from pathlib import Path
import pandas as pd

ROOT = Path("research_v4/results")

df = pd.read_csv(
    ROOT / "v3_per_class_confidence_intervals.csv"
)

df["result_95_CI"] = df.apply(
    lambda r: (
        f"{r['point_estimate']:.4f} "
        f"[{r['CI_95_lower']:.4f}, "
        f"{r['CI_95_upper']:.4f}]"
    ),
    axis=1
)

table = df.pivot(
    index="finding",
    columns="metric",
    values="result_95_CI"
)

table.to_csv(
    ROOT / "paper_v3_confidence_interval_table.csv"
)

overall = pd.read_csv(
    ROOT / "v3_overall_confidence_intervals.csv"
)

overall["result_95_CI"] = overall.apply(
    lambda r: (
        f"{r['point_estimate']:.4f} "
        f"[{r['CI_95_lower']:.4f}, "
        f"{r['CI_95_upper']:.4f}]"
    ),
    axis=1
)

overall.to_csv(
    ROOT / "paper_v3_overall_confidence_intervals.csv",
    index=False
)

print("\nOVERALL RESULTS WITH 95% CI")
print(
    overall[
        ["metric", "result_95_CI", "valid_fraction"]
    ].to_string(index=False)
)

print("\nPER-CLASS RESULTS WITH 95% CI")
print(table.to_string())

print("\nPARALLEL TASK 5 COMPLETE")

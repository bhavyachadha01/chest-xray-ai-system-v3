from pathlib import Path
import pandas as pd

ROOT = Path.cwd()

path = (
    ROOT / "research_v4" / "results" /
    "FINAL_RESULTS" / "classifier_validation_calibration.csv"
)

if not path.exists():
    print("ERROR: Calibration file not found.")
    raise SystemExit(1)

df = pd.read_csv(path)

r = df.iloc[0]

table = pd.DataFrame([
    {
        "Model": "Aligned ResNet50",
        "Validation Images": int(r["validation_images"]),
        "Validation Studies": int(r["validation_studies"]),
        "Brier": float(r["macro_brier"]),
        "ECE": float(r["macro_ECE"]),
        "NLL": float(r["macro_NLL"]),
    }
])

print()
print("Table 8A. Overall Classifier Calibration Performance")
print()

try:
    from tabulate import tabulate

    print(
        tabulate(
            table,
            headers="keys",
            tablefmt="grid",
            showindex=False,
            floatfmt=".4f"
        )
    )

except ImportError:
    print(
        table.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

print()
print("Evaluation: Validation set only")
print("Lower Brier, ECE and NLL indicate better calibration.")

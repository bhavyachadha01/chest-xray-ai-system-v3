from pathlib import Path
import pandas as pd

ROOT = Path.cwd()

RESULT_DIR = (
    ROOT / "research_v4" /
    "results" / "evaluation"
)

EXPERIMENTS = [
    (
        "Standard BCE",
        "Standard",
        "densenet121_bce_standard_seed42_ep5_val_summary.csv"
    ),
    (
        "Weighted BCE",
        "Standard",
        "densenet121_weighted_bce_standard_seed42_ep5_val_summary.csv"
    ),
    (
        "Focal",
        "Standard",
        "densenet121_focal_standard_seed42_ep5_val_summary.csv"
    ),
    (
        "Asymmetric",
        "Standard",
        "densenet121_asymmetric_standard_seed42_ep5_val_summary.csv"
    ),
    (
        "BCE",
        "Balanced",
        "densenet121_bce_balanced_seed42_ep5_val_summary.csv"
    ),
]

rows = []

for loss_name, sampling, filename in EXPERIMENTS:

    path = RESULT_DIR / filename

    if not path.exists():
        print(f"Missing: {filename}")
        continue

    df = pd.read_csv(path)

    if len(df) != 1:
        print(f"Unexpected rows in: {filename}")
        continue

    r = df.iloc[0]

    rows.append({
        "Loss / Strategy": loss_name,
        "Sampling": sampling,
        "Macro F1": float(r["macro_F1"]),
        "Macro AUROC": float(r["macro_AUROC"]),
        "Macro AP": float(r["macro_average_precision"]),
    })


table = pd.DataFrame(rows)

print()
print("Table 5. Loss and Class-Imbalance Strategy Comparison")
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
            formatters={
                "Macro F1": "{:.4f}".format,
                "Macro AUROC": "{:.4f}".format,
                "Macro AP": "{:.4f}".format,
            }
        )
    )

print()
print("Backbone: DenseNet121")
print("Evaluation: Validation set | Threshold = 0.50")
print("Seed: 42 | 5 configured epochs")

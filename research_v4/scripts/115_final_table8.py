from pathlib import Path
import pandas as pd

ROOT = Path.cwd()

overall_file = ROOT / "research_v4" / "results" / "FINAL_RESULTS" / "classifier_validation_calibration.csv"
perclass_file = ROOT / "research_v4" / "results" / "final_calibration" / "aligned_resnet50_validation_calibration_per_class.csv"

overall = pd.read_csv(overall_file)
pc = pd.read_csv(perclass_file)

def borderless_table(headers, rows):
    rows = [[str(x) for x in row] for row in rows]

    widths = [
        max(
            len(str(headers[i])),
            max(len(row[i]) for row in rows)
        ) + 4
        for i in range(len(headers))
    ]

    print(
        "".join(
            str(headers[i]).center(widths[i])
            for i in range(len(headers))
        )
    )

    for row in rows:
        print(
            "".join(
                row[i].center(widths[i])
                for i in range(len(headers))
            )
        )


# TABLE 8A

r = overall.iloc[0]

print()
print("Table 8A. Overall Classifier Calibration Performance")
print()

borderless_table(
    [
        "Model",
        "Validation Images",
        "Validation Studies",
        "Brier",
        "ECE",
        "NLL"
    ],
    [[
        "Aligned ResNet50",
        int(r["validation_images"]),
        int(r["validation_studies"]),
        f'{float(r["macro_brier"]):.4f}',
        f'{float(r["macro_ECE"]):.4f}',
        f'{float(r["macro_NLL"]):.4f}'
    ]]
)


# TABLE 8B

rows = []

for _, r in pc.iterrows():

    finding = str(r["finding"]).replace("_", " ").title()

    rows.append([
        finding,
        f'{float(r["brier_score"]):.4f}',
        f'{float(r["ECE"]):.4f}',
        f'{float(r["NLL"]):.4f}'
    ])

print()
print("Table 8B. Per-Class Calibration Performance")
print()

borderless_table(
    ["Finding", "Brier", "ECE", "NLL"],
    rows
)

print()
print("Evaluation: Validation set only")
print("Lower Brier, ECE and NLL indicate better calibration.")

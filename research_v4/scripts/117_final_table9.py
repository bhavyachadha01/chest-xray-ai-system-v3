from pathlib import Path
import pandas as pd

ROOT = Path.cwd()

path = (
    ROOT / "research_v4" / "results" /
    "final_statistics" /
    "final_classifier_test_bootstrap_summary.csv"
)

if not path.exists():
    print("ERROR: Bootstrap summary file not found.")
    raise SystemExit(1)

df = pd.read_csv(path)

def borderless_table(headers, rows):
    rows = [[str(x) for x in row] for row in rows]

    widths = []
    for i, header in enumerate(headers):
        width = len(str(header))
        for row in rows:
            width = max(width, len(row[i]))
        widths.append(width + 5)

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

rows = []

name_map = {
    "macro_AP": "Macro AP",
    "macro_AUROC": "Macro AUROC",
}

for _, r in df.iterrows():

    metric = name_map.get(
        str(r["metric"]),
        str(r["metric"]).replace("_", " ")
    )

    rows.append([
        metric,
        f'{float(r["point_estimate"]):.4f}',
        f'{float(r["ci_2.5"]):.4f}',
        f'{float(r["ci_97.5"]):.4f}'
    ])

print()
print("Table 9. Bootstrap Confidence Intervals for Final Classifier Performance")
print()

borderless_table(
    [
        "Metric",
        "Point Estimate",
        "95% CI Lower",
        "95% CI Upper"
    ],
    rows
)

print()
print("Bootstrap repetitions: 2,000")
print("Resampling unit: Study/report")
print("Evaluation population: Frozen internal test set")
print("Thresholds were not retuned during bootstrap evaluation.")

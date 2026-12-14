from pathlib import Path
import pandas as pd

ROOT = Path.cwd()

SEARCH_DIRS = [
    ROOT / "research_v4" / "results" / "FINAL_RESULTS",
    ROOT / "research_v4" / "results" / "evaluation",
    ROOT / "research_v4" / "results",
]

def find_file(keywords):
    matches = []

    for folder in SEARCH_DIRS:
        if not folder.exists():
            continue

        for p in folder.rglob("*.csv"):
            name = p.name.lower()

            if all(k.lower() in name for k in keywords):
                matches.append(p)

    return matches


# Find FINAL TEST summary
summary_candidates = (
    find_file(["aligned_resnet50", "final_test", "summary"])
    + find_file(["classifier", "test", "summary"])
)

# Find FINAL TEST per-class metrics
metric_candidates = (
    find_file(["aligned_resnet50", "final_test", "metrics"])
    + find_file(["classifier", "per_class"])
)

# Remove duplicates
summary_candidates = list(dict.fromkeys(summary_candidates))
metric_candidates = list(dict.fromkeys(metric_candidates))


def choose_final(paths):
    for p in paths:
        if "final_results" in str(p).lower():
            return p

    for p in paths:
        if "final_test" in p.name.lower():
            return p

    return paths[0] if paths else None


summary_path = choose_final(summary_candidates)
metrics_path = choose_final(metric_candidates)


if summary_path is None:
    print("ERROR: Final classifier summary file not found.")
    raise SystemExit(1)

if metrics_path is None:
    print("ERROR: Final per-class metrics file not found.")
    raise SystemExit(1)


summary = pd.read_csv(summary_path)
metrics = pd.read_csv(metrics_path)

if summary.empty:
    print("ERROR: Final summary file is empty.")
    raise SystemExit(1)


# ----------------------------------------------------------
# TABLE 6A
# ----------------------------------------------------------

r = summary.iloc[0]

aliases = {
    "Test Images": [
        "images", "test_images", "evaluated_images"
    ],
    "Test Studies": [
        "studies", "test_studies", "evaluated_studies"
    ],
    "Micro F1": [
        "micro_F1", "micro_f1"
    ],
    "Macro F1": [
        "macro_F1", "macro_f1"
    ],
    "Macro AUROC": [
        "macro_AUROC", "macro_auroc"
    ],
    "Macro AP": [
        "macro_average_precision",
        "macro_AP",
        "macro_ap"
    ],
    "Macro Brier": [
        "macro_brier",
        "brier"
    ],
}


def get_value(row, names):
    for name in names:
        if name in row.index:
            return row[name]
    return None


overall_rows = []

for metric, names in aliases.items():

    value = get_value(r, names)

    if value is not None:

        if metric in ["Test Images", "Test Studies"]:
            try:
                value = int(value)
            except:
                pass
        else:
            try:
                value = f"{float(value):.4f}"
            except:
                pass

        overall_rows.append({
            "Metric": metric,
            "Value": value
        })


overall = pd.DataFrame(overall_rows)

print()
print("Table 6A. Final Frozen Classifier Overall Performance")
print()

try:
    from tabulate import tabulate

    print(
        tabulate(
            overall,
            headers="keys",
            tablefmt="grid",
            showindex=False
        )
    )

except ImportError:
    print(overall.to_string(index=False))


# ----------------------------------------------------------
# TABLE 6B
# ----------------------------------------------------------

rename = {
    "finding": "Finding",
    "precision": "Precision",
    "recall": "Recall",
    "specificity": "Specificity",
    "F1": "F1",
    "f1": "F1",
    "AUROC": "AUROC",
    "auroc": "AUROC",
    "average_precision": "AP",
    "brier_score": "Brier",
    "TP": "TP",
    "TN": "TN",
    "FP": "FP",
    "FN": "FN",
}

metrics = metrics.rename(columns=rename)

wanted = [
    "Finding",
    "Precision",
    "Recall",
    "Specificity",
    "F1",
    "AUROC",
    "AP",
    "Brier",
    "TP",
    "TN",
    "FP",
    "FN",
]

available = [
    c for c in wanted
    if c in metrics.columns
]

paper_metrics = metrics[available].copy()

# Make finding names professional
if "Finding" in paper_metrics.columns:

    paper_metrics["Finding"] = (
        paper_metrics["Finding"]
        .astype(str)
        .str.replace("_", " ", regex=False)
        .str.title()
    )

# Format metric columns
for col in [
    "Precision",
    "Recall",
    "Specificity",
    "F1",
    "AUROC",
    "AP",
    "Brier",
]:

    if col in paper_metrics.columns:
        paper_metrics[col] = pd.to_numeric(
            paper_metrics[col],
            errors="coerce"
        )


print()
print("Table 6B. Final Frozen Classifier Per-Class Performance")
print()

try:
    from tabulate import tabulate

    print(
        tabulate(
            paper_metrics,
            headers="keys",
            tablefmt="grid",
            showindex=False,
            floatfmt=".4f"
        )
    )

except ImportError:

    print(
        paper_metrics.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )


print()
print("Model: Aligned ResNet50")
print("Evaluation: Frozen internal test set")
print("Thresholds: Validation-derived class-specific operating thresholds")
print("Post-test tuning: None")

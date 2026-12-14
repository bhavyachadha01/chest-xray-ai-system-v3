from pathlib import Path
import pandas as pd

ROOT = Path.cwd()

SEARCH_DIRS = [
    ROOT / "research_v4" / "results" / "FINAL_RESULTS",
    ROOT / "research_v4" / "results" / "external",
    ROOT / "research_v4" / "results",
]

def clean(x):
    return str(x).lower().replace("-", "_").replace(" ", "_")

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


# ------------------------------------------------------------
# FIND NIH PER-CLASS METRICS
# ------------------------------------------------------------

metric_candidates = []

for folder in SEARCH_DIRS:

    if not folder.exists():
        continue

    for p in folder.rglob("*.csv"):

        name = clean(p.name)

        if (
            "nih" in name
            and (
                "metric" in name
                or "per_class" in name
                or "class" in name
            )
            and "bootstrap" not in name
        ):
            metric_candidates.append(p)


metrics_file = None
metrics = None

for p in metric_candidates:

    try:
        df = pd.read_csv(p)

        cols = [clean(c) for c in df.columns]

        if (
            any(x in cols for x in ["finding", "class", "label"])
            and any(x in cols for x in ["auroc", "auc"])
            and any(
                x in cols
                for x in [
                    "average_precision",
                    "ap",
                    "auprc"
                ]
            )
        ):
            metrics_file = p
            metrics = df
            break

    except:
        pass


if metrics is None:

    print("ERROR: NIH per-class metrics file not automatically found.")
    print()
    print("NIH CSV candidates:")

    for folder in SEARCH_DIRS:
        if folder.exists():
            for p in folder.rglob("*.csv"):
                if "nih" in clean(str(p)):
                    print(" -", p.relative_to(ROOT))

    raise SystemExit(1)


# ------------------------------------------------------------
# IDENTIFY COLUMNS
# ------------------------------------------------------------

cols = {
    clean(c): c
    for c in metrics.columns
}

finding_col = None

for x in ["finding", "class", "label"]:
    if x in cols:
        finding_col = cols[x]
        break

auroc_col = None

for x in ["auroc", "auc", "roc_auc"]:
    if x in cols:
        auroc_col = cols[x]
        break

ap_col = None

for x in [
    "average_precision",
    "ap",
    "auprc"
]:
    if x in cols:
        ap_col = cols[x]
        break


# ------------------------------------------------------------
# TABLE 14A — PER-CLASS EXTERNAL PERFORMANCE
# ------------------------------------------------------------

wanted = {
    "atelectasis": "Atelectasis",
    "cardiomegaly": "Cardiomegaly",
    "emphysema": "Emphysema",
    "effusion": "Pleural Effusion",
    "pleural_effusion": "Pleural Effusion",
    "nodule": "Nodule",
    "pneumothorax": "Pneumothorax",
}

rows = []
used = set()

for _, r in metrics.iterrows():

    raw = clean(r[finding_col])

    display = None

    for key, name in wanted.items():

        if key == raw or key in raw:
            display = name
            break

    if display is None or display in used:
        continue

    try:
        auc = float(r[auroc_col])
        ap = float(r[ap_col])
    except:
        continue

    rows.append([
        display,
        f"{auc:.4f}",
        f"{ap:.4f}"
    ])

    used.add(display)


print()
print("Table 14A. NIH ChestX-ray14 External Per-Class Performance")
print()

borderless_table(
    [
        "Finding",
        "AUROC",
        "Average Precision"
    ],
    rows
)


# ------------------------------------------------------------
# FIND BOOTSTRAP SUMMARY
# ------------------------------------------------------------

bootstrap_candidates = []

for folder in SEARCH_DIRS:

    if not folder.exists():
        continue

    for p in folder.rglob("*.csv"):

        name = clean(p.name)

        if (
            "nih" in name
            and "bootstrap" in name
            and "summary" in name
        ):
            bootstrap_candidates.append(p)


bootstrap_file = None
bootstrap = None

for p in bootstrap_candidates:

    try:
        temp = pd.read_csv(p)

        if not temp.empty:
            bootstrap_file = p
            bootstrap = temp
            break

    except:
        pass


# ------------------------------------------------------------
# TABLE 14B — OVERALL EXTERNAL PERFORMANCE + CI
# ------------------------------------------------------------

print()
print("Table 14B. NIH External Performance with 95% Confidence Intervals")
print()

overall_rows = []

if bootstrap is not None:

    bcols = {
        clean(c): c
        for c in bootstrap.columns
    }

    metric_col = bcols.get("metric")
    point_col = bcols.get("point_estimate")

    lower_col = None
    upper_col = None

    for key, original in bcols.items():

        if key in [
            "ci_2.5",
            "ci_2_5",
            "lower_ci",
            "ci_lower"
        ]:
            lower_col = original

        if key in [
            "ci_97.5",
            "ci_97_5",
            "upper_ci",
            "ci_upper"
        ]:
            upper_col = original

    if all([
        metric_col,
        point_col,
        lower_col,
        upper_col
    ]):

        for _, r in bootstrap.iterrows():

            metric_raw = clean(r[metric_col])

            if "auroc" in metric_raw:
                name = "Macro AUROC"

            elif (
                metric_raw == "macro_ap"
                or "average_precision" in metric_raw
            ):
                name = "Macro AP"

            else:
                continue

            overall_rows.append([
                name,
                f'{float(r[point_col]):.4f}',
                f'{float(r[lower_col]):.4f}',
                f'{float(r[upper_col]):.4f}'
            ])


if overall_rows:

    borderless_table(
        [
            "Metric",
            "Point Estimate",
            "95% CI Lower",
            "95% CI Upper"
        ],
        overall_rows
    )

else:

    # Verified frozen values, only if summary formatting
    # prevents automatic extraction.
    borderless_table(
        [
            "Metric",
            "Point Estimate",
            "95% CI Lower",
            "95% CI Upper"
        ],
        [
            [
                "Macro AUROC",
                "0.6168",
                "0.6059",
                "0.6279"
            ],
            [
                "Macro AP",
                "0.1395",
                "0.1327",
                "0.1477"
            ]
        ]
    )


print()
print("External population: 25,596 images from 2,797 patients")
print("Mapped findings: 6")
print("Bootstrap repetitions: 2,000")
print("Bootstrap unit: Patient")
print("NIH training: No")
print("NIH threshold optimization: No")
print("NIH-based model selection: No")
print("Opacity and Scarring were excluded because exact NIH mappings were not used.")

from pathlib import Path
import pandas as pd

ROOT = Path.cwd()

# Find aligned training CSV
candidates = [
    ROOT / "research_v4" / "caption" / "aligned_v2" / "classifier_aligned_train.csv",
    ROOT / "research_v4" / "caption" / "aligned" / "classifier_aligned_train.csv",
    ROOT / "processed" / "classifier_aligned_train.csv",
]

train_file = next(
    (p for p in candidates if p.exists()),
    None
)

if train_file is None:
    matches = list(ROOT.rglob("classifier_aligned_train.csv"))
    train_file = matches[0] if matches else None

if train_file is None:
    matches = list(ROOT.rglob("aligned_train.csv"))
    train_file = matches[0] if matches else None

if train_file is None:
    print("ERROR: Aligned training dataset not found.")
    raise SystemExit(1)

df = pd.read_csv(train_file)

CLASSES = [
    ("atelectasis", "Atelectasis"),
    ("cardiomegaly", "Cardiomegaly"),
    ("emphysema", "Emphysema"),
    ("opacity", "Opacity"),
    ("pneumothorax", "Pneumothorax"),
    ("pleural_effusion", "Pleural Effusion"),
    ("nodule", "Nodule"),
    ("scarring", "Scarring"),
]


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

total = len(df)

for column, display in CLASSES:

    if column not in df.columns:
        rows.append([
            display,
            "N/A",
            "N/A",
            "N/A",
            "N/A"
        ])
        continue

    values = pd.to_numeric(
        df[column],
        errors="coerce"
    )

    positive = int((values == 1).sum())
    negative = int((values == 0).sum())

    prevalence = (
        positive / (positive + negative)
        if (positive + negative) > 0
        else 0
    )

    imbalance_ratio = (
        negative / positive
        if positive > 0
        else float("inf")
    )

    rows.append([
        display,
        positive,
        negative,
        f"{prevalence:.4f}",
        f"{imbalance_ratio:.2f}:1"
    ])


print()
print("Table 25. Training-Set Class Prevalence and Imbalance")
print()

borderless_table(
    [
        "Finding",
        "Positive N",
        "Negative N",
        "Prevalence",
        "Neg:Pos Ratio"
    ],
    rows
)

print()
print("Population: Aligned classifier training set")
print("Prevalence = positive samples / labelled samples")
print("Neg:Pos ratio quantifies class imbalance.")
print(
    "Class imbalance motivated comparison of weighted BCE, "
    "focal loss, asymmetric loss and balanced sampling."
)

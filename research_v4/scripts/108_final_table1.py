from pathlib import Path
import pandas as pd

ROOT = Path.cwd()

SEARCH = [
    ROOT / "research_v4" / "caption" / "aligned_v2",
    ROOT / "research_v4" / "caption" / "aligned",
    ROOT / "processed",
]

FILES = {
    "Training": [
        "classifier_aligned_train.csv",
        "aligned_classifier_train.csv",
        "aligned_train.csv"
    ],
    "Validation": [
        "classifier_aligned_val.csv",
        "aligned_classifier_val.csv",
        "aligned_val.csv"
    ],
    "Test": [
        "classifier_aligned_test.csv",
        "aligned_classifier_test.csv",
        "aligned_test.csv"
    ]
}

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

def find_file(names):
    for folder in SEARCH:
        if not folder.exists():
            continue

        for name in names:
            p = folder / name
            if p.exists():
                return p

    for name in names:
        matches = list(ROOT.rglob(name))
        if matches:
            return matches[0]

    return None


def find_col(df, names):
    lookup = {c.lower(): c for c in df.columns}

    for name in names:
        if name.lower() in lookup:
            return lookup[name.lower()]

    return None


def print_table(df):
    try:
        from tabulate import tabulate

        print(
            tabulate(
                df,
                headers="keys",
                tablefmt="grid",
                showindex=False
            )
        )

    except ImportError:
        print(df.to_string(index=False))


paths = {
    split: find_file(names)
    for split, names in FILES.items()
}

if any(path is None for path in paths.values()):
    print("ERROR: Final aligned dataset file missing.")
    raise SystemExit(1)

dfs = {
    split: pd.read_csv(path)
    for split, path in paths.items()
}


# TABLE 1A

split_rows = []

for split, df in dfs.items():

    image_col = find_col(
        df,
        ["image_id", "image", "filename"]
    )

    study_col = find_col(
        df,
        ["study_id", "study", "report_file", "report_id"]
    )

    images = (
        int(df[image_col].nunique())
        if image_col
        else len(df)
    )

    studies = (
        int(df[study_col].nunique())
        if study_col
        else "N/A"
    )

    split_rows.append({
        "Split": split,
        "Images": images,
        "Studies": studies
    })


print()
print("Table 1A. Dataset Split Characteristics")
print()

print_table(pd.DataFrame(split_rows))


# TABLE 1B

class_rows = []

for column, finding in CLASSES:

    row = {"Finding": finding}

    for split in ["Training", "Validation", "Test"]:

        df = dfs[split]

        if column not in df.columns:
            row[split] = "N/A"
        else:
            values = pd.to_numeric(
                df[column],
                errors="coerce"
            )

            row[split] = int(
                (values == 1).sum()
            )

    class_rows.append(row)


class_df = pd.DataFrame(class_rows).rename(
    columns={"Training": "Train"}
)

print()
print("Table 1B. Positive Finding Distribution")
print()

print_table(class_df)

print()
print("Note: Multi-label classification; an image may contain more than one positive finding.")
print("Patient-level independence could not be verified because patient identifiers were unavailable.")

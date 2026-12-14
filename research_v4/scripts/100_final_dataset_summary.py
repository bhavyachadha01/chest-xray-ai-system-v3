from pathlib import Path
import pandas as pd

ROOT = Path.cwd()

CLASS_NAMES = [
    "atelectasis",
    "cardiomegaly",
    "emphysema",
    "opacity",
    "pneumothorax",
    "pleural_effusion",
    "nodule",
    "scarring",
]

DISPLAY_NAMES = {
    "atelectasis": "Atelectasis",
    "cardiomegaly": "Cardiomegaly",
    "emphysema": "Emphysema",
    "opacity": "Opacity",
    "pneumothorax": "Pneumothorax",
    "pleural_effusion": "Pleural Effusion",
    "nodule": "Nodule",
    "scarring": "Scarring",
}

candidates = [
    ROOT / "research_v4" / "caption" / "aligned_v2",
    ROOT / "research_v4" / "caption" / "data" / "aligned_v2",
    ROOT / "research_v4" / "caption" / "aligned",
    ROOT / "processed",
]

file_options = {
    "train": [
        "classifier_aligned_train.csv",
        "aligned_classifier_train.csv",
        "aligned_train.csv",
    ],
    "val": [
        "classifier_aligned_val.csv",
        "aligned_classifier_val.csv",
        "aligned_val.csv",
    ],
    "test": [
        "classifier_aligned_test.csv",
        "aligned_classifier_test.csv",
        "aligned_test.csv",
    ],
}


def title(text):
    print("\n" + "=" * 100)
    print(text)
    print("=" * 100)


def subtitle(text):
    print("\n" + "-" * 100)
    print(text)
    print("-" * 100)


def find_file(names):
    for directory in candidates:
        if not directory.exists():
            continue

        for name in names:
            path = directory / name
            if path.exists():
                return path

    for name in names:
        matches = list(ROOT.rglob(name))
        if matches:
            return matches[0]

    return None


def detect_column(df, options):
    lower = {c.lower(): c for c in df.columns}

    for option in options:
        if option.lower() in lower:
            return lower[option.lower()]

    return None


def get_unique(df, column):
    if column is None:
        return None

    return set(
        df[column]
        .dropna()
        .astype(str)
        .str.strip()
    )


# ============================================================
# MAIN TITLE
# ============================================================

title(
    "RESEARCH PAPER EVIDENCE — TABLE 1\n"
    "DATASET CHARACTERISTICS, CLASS DISTRIBUTION AND SPLIT INTEGRITY"
)

print("\nPurpose:")
print(
    "Verify the final dataset population, class distribution, "
    "annotation availability, and split integrity used in the research."
)

print("\nProject root:")
print(ROOT)


# ============================================================
# FIND DATASETS
# ============================================================

files = {
    split: find_file(names)
    for split, names in file_options.items()
}

subtitle("SOURCE DATASETS USED FOR TABLE 1")

for split in ["train", "val", "test"]:
    print(f"{split.upper():10s}: {files[split] if files[split] else 'NOT FOUND'}")


if any(path is None for path in files.values()):

    subtitle("ERROR — FINAL ALIGNED DATASET NOT FOUND")

    print("One or more required datasets could not be located.")
    print("\nAligned CSV candidates found in project:")

    for p in ROOT.rglob("*.csv"):
        if "aligned" in p.name.lower():
            print(p)

    raise SystemExit(1)


dfs = {
    split: pd.read_csv(path)
    for split, path in files.items()
}


# ============================================================
# DETECT IDENTIFIER COLUMNS
# ============================================================

image_cols = {}
study_cols = {}

for split, df in dfs.items():

    image_cols[split] = detect_column(
        df,
        ["image_id", "image", "image_name", "filename"]
    )

    study_cols[split] = detect_column(
        df,
        ["study_id", "study", "report_file", "report_id"]
    )


# ============================================================
# TABLE 1A
# ============================================================

subtitle("TABLE 1A — FINAL DATASET SPLIT CHARACTERISTICS")

rows = []

for split in ["train", "val", "test"]:

    df = dfs[split]

    image_col = image_cols[split]
    study_col = study_cols[split]

    images = (
        df[image_col].nunique()
        if image_col
        else len(df)
    )

    studies = (
        df[study_col].nunique()
        if study_col
        else "NOT AVAILABLE"
    )

    rows.append({
        "Split": split.capitalize(),
        "Images": images,
        "Studies": studies,
    })

split_summary = pd.DataFrame(rows)

print(split_summary.to_string(index=False))


# ============================================================
# TABLE 1B
# ============================================================

subtitle("TABLE 1B — POSITIVE FINDING COUNTS BY DATASET SPLIT")

positive_rows = []

for cls in CLASS_NAMES:

    row = {
        "Finding": DISPLAY_NAMES[cls]
    }

    for split in ["train", "val", "test"]:

        df = dfs[split]

        if cls in df.columns:

            values = pd.to_numeric(
                df[cls],
                errors="coerce"
            )

            row[split.capitalize()] = int(
                (values == 1).sum()
            )

        else:
            row[split.capitalize()] = "NOT FOUND"

    positive_rows.append(row)


positive_df = pd.DataFrame(positive_rows)

print(positive_df.to_string(index=False))


# ============================================================
# TABLE 1C
# ============================================================

subtitle("TABLE 1C — POSITIVE-LABEL SUMMARY")

label_summary = []

for split in ["train", "val", "test"]:

    df = dfs[split]

    classes = [
        c for c in CLASS_NAMES
        if c in df.columns
    ]

    if not classes:
        continue

    labels = df[classes].apply(
        pd.to_numeric,
        errors="coerce"
    )

    total_positive = int(
        (labels == 1).sum().sum()
    )

    positive_images = int(
        (labels.fillna(0).sum(axis=1) > 0).sum()
    )

    zero_images = int(
        (labels.fillna(0).sum(axis=1) == 0).sum()
    )

    label_summary.append({
        "Split": split.capitalize(),
        "Positive label assignments": total_positive,
        "Images with >=1 positive": positive_images,
        "All-zero label rows": zero_images,
    })


print(
    pd.DataFrame(label_summary).to_string(index=False)
)


# ============================================================
# TABLE 1D
# ============================================================

subtitle("TABLE 1D — ANNOTATION AVAILABILITY")

annotation_rows = []

for split in ["train", "val", "test"]:

    df = dfs[split]

    annotation_col = detect_column(
        df,
        [
            "annotation_available",
            "has_annotation",
        ]
    )

    if annotation_col:

        vals = pd.to_numeric(
            df[annotation_col],
            errors="coerce"
        )

        available = int((vals == 1).sum())
        unavailable = int((vals != 1).sum())

    elif "original_annotations" in df.columns:

        mask = (
            df["original_annotations"]
            .fillna("")
            .astype(str)
            .str.strip()
            .ne("")
        )

        available = int(mask.sum())
        unavailable = int((~mask).sum())

    else:

        available = "NOT AVAILABLE"
        unavailable = "NOT AVAILABLE"

    annotation_rows.append({
        "Split": split.capitalize(),
        "Annotation available": available,
        "Annotation unavailable": unavailable,
    })


print(
    pd.DataFrame(annotation_rows).to_string(index=False)
)


# ============================================================
# TABLE 1E
# ============================================================

subtitle("TABLE 1E — IMAGE-LEVEL SPLIT LEAKAGE AUDIT")

train_images = get_unique(
    dfs["train"],
    image_cols["train"]
)

val_images = get_unique(
    dfs["val"],
    image_cols["val"]
)

test_images = get_unique(
    dfs["test"],
    image_cols["test"]
)


if all(
    x is not None
    for x in [train_images, val_images, test_images]
):

    image_leakage = pd.DataFrame([
        {
            "Comparison": "Train vs Validation",
            "Overlapping images": len(
                train_images & val_images
            ),
        },
        {
            "Comparison": "Train vs Test",
            "Overlapping images": len(
                train_images & test_images
            ),
        },
        {
            "Comparison": "Validation vs Test",
            "Overlapping images": len(
                val_images & test_images
            ),
        },
    ])

    print(image_leakage.to_string(index=False))

else:

    print(
        "Complete image-level audit unavailable because "
        "one or more image-ID columns were not found."
    )


# ============================================================
# TABLE 1F
# ============================================================

subtitle("TABLE 1F — STUDY-LEVEL SPLIT LEAKAGE AUDIT")

train_studies = get_unique(
    dfs["train"],
    study_cols["train"]
)

val_studies = get_unique(
    dfs["val"],
    study_cols["val"]
)

test_studies = get_unique(
    dfs["test"],
    study_cols["test"]
)


if all(
    x is not None
    for x in [train_studies, val_studies, test_studies]
):

    study_leakage = pd.DataFrame([
        {
            "Comparison": "Train vs Validation",
            "Overlapping studies": len(
                train_studies & val_studies
            ),
        },
        {
            "Comparison": "Train vs Test",
            "Overlapping studies": len(
                train_studies & test_studies
            ),
        },
        {
            "Comparison": "Validation vs Test",
            "Overlapping studies": len(
                val_studies & test_studies
            ),
        },
    ])

    print(study_leakage.to_string(index=False))

else:

    print(
        "Complete study-level audit unavailable because "
        "one or more study-ID columns were not found."
    )


# ============================================================
# FINAL INTERPRETATION
# ============================================================

subtitle("TABLE 1 — IMPORTANT METHODOLOGICAL NOTE")

print(
    "Patient-level independence cannot be verified unless "
    "genuine patient identifiers are available."
)

print(
    "Therefore, study/report-level separation must be reported "
    "rather than claiming verified patient-level independence."
)


title(
    "TABLE 1 DATA EXTRACTION COMPLETE\n"
    "DATASET CHARACTERISTICS, CLASS DISTRIBUTION AND SPLIT INTEGRITY"
)

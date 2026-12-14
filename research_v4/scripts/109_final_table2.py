from pathlib import Path
import pandas as pd

ROOT = Path.cwd()

SEARCH = [
    ROOT / "research_v4" / "caption" / "aligned_v2",
    ROOT / "research_v4" / "caption" / "aligned",
    ROOT / "processed",
]

FILES = {
    "Train": [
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


def find_col(df, options):
    lookup = {c.lower(): c for c in df.columns}
    for option in options:
        if option.lower() in lookup:
            return lookup[option.lower()]
    return None


def get_set(df, col):
    if col is None:
        return None

    return set(
        df[col]
        .dropna()
        .astype(str)
        .str.strip()
    )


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

if any(p is None for p in paths.values()):
    print("ERROR: Could not locate all final aligned datasets.")
    raise SystemExit(1)

dfs = {
    split: pd.read_csv(path)
    for split, path in paths.items()
}

image_sets = {}
study_sets = {}

for split, df in dfs.items():

    image_col = find_col(
        df,
        ["image_id", "image", "filename"]
    )

    study_col = find_col(
        df,
        ["study_id", "study", "report_file", "report_id"]
    )

    image_sets[split] = get_set(df, image_col)
    study_sets[split] = get_set(df, study_col)


rows = []

comparisons = [
    ("Train", "Validation"),
    ("Train", "Test"),
    ("Validation", "Test")
]

# Image overlap
for a, b in comparisons:

    if image_sets[a] is not None and image_sets[b] is not None:
        overlap = len(image_sets[a] & image_sets[b])

        rows.append({
            "Integrity Check": f"{a}-{b} image overlap",
            "Result": overlap,
            "Status": "PASS" if overlap == 0 else "REVIEW"
        })


# Study overlap
for a, b in comparisons:

    if study_sets[a] is not None and study_sets[b] is not None:
        overlap = len(study_sets[a] & study_sets[b])

        rows.append({
            "Integrity Check": f"{a}-{b} study overlap",
            "Result": overlap,
            "Status": "PASS" if overlap == 0 else "REVIEW"
        })


# Patient-level status
patient_found = False

for df in dfs.values():
    patient_col = find_col(
        df,
        ["patient_id", "patientid", "subject_id"]
    )

    if patient_col is not None:
        patient_found = True


rows.append({
    "Integrity Check": "Patient-level independence",
    "Result": "Available" if patient_found else "Not verifiable",
    "Status": "CHECK" if patient_found else "Limitation"
})


result = pd.DataFrame(rows)

print()
print("Table 2. Dataset Split Integrity and Leakage Audit")
print()

print_table(result)

print()
print(
    "Note: Patient-level independence could not be verified "
    "when genuine patient identifiers were unavailable."
)
